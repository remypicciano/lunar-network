"""Test a series of possibilities: parameter sweeps + Bayesian optimization.

Two ways to explore the design space, both reusing ``design.build_design``
(exact LOS/Fresnel/link-budget evaluation on the real GeoTIFFs — nothing is
approximated in the *evaluation*; ML only guides *which* designs to try):

``sweep`` (default)
    Read ``experiments.json``: a base parameter set plus named override sets.
    Run each at reduced fidelity (fast), score them, render the best.

``bo`` (Bayesian optimization)
    A Gaussian-process surrogate (implemented in numpy — no sklearn/scipy)
    learns the mapping design-parameters → objective from completed trials,
    and Expected Improvement picks the next most promising trial. This is
    the ML layer: it balances exploring unknown regions against exploiting
    known good ones, so a handful of expensive trials goes much further than
    grid search. Dimensions searched: towers, mast, dish, rate, frequency,
    candidate spacing, max range. Base site and terrain filter stay fixed
    per run (change them in the base JSON).

Objective (maximized)::

    score = w_cov * weighted_coverage - w_towers * towers - w_km * backbone_km

with configurable weights (defaults: coverage 1.0, towers 0.02, km 0.0002).
All trials are logged incrementally to
``data/derived/experiments/<mode>_results.jsonl`` (+ ``.csv`` summary), every
trial's full result lives under ``data/derived/design/<name>/``, and the best
design is rendered to ``figures/design_<name>_3d.html``.

Examples
--------
::

    python experiments.py --file experiments.json
    python experiments.py --bo --init 4 --iterations 4 --seed 7
    python experiments.py --bo --init 6 --iterations 12 --full   # slower, exact fidelity
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from design import (
    DEFAULT_CONFIG_PATH,
    DesignParams,
    build_design,
    load_params,
    params_to_dict,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "derived" / "experiments"
FIGURES_DIR = ROOT / "figures"

FAST_OVERRIDES = dict(
    top_blobs_per_site=3,
    samples_per_blob=15,
    step_coarse_m=600.0,
    step_fine_m=75.0,
    tier2_cap=800,
    min_spacing_km=8.0,
    max_range_km=180.0,
)
FULL_OVERRIDES: dict = {
    "top_blobs_per_site": 6,
    "samples_per_blob": 30,
    "step_coarse_m": 250.0,
    "step_fine_m": 25.0,
    "tier2_cap": 4000,
    "min_spacing_km": 3.0,
    "max_range_km": 200.0,
}
DEFAULT_OBJECTIVE_WEIGHTS = {"coverage": 1.0, "towers": 0.02, "backbone_km": 0.0002}


# ----------------------------------------------------------------------------- GP
class GaussianProcess:
    """Small RBF-kernel GP regressor with grid-selected lengthscale/noise."""

    def __init__(self):
        self.X = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.alpha = None
        self.K = None
        self.lengthscale = 0.35

    @staticmethod
    def _kernel(A: np.ndarray, B: np.ndarray, lengthscale: float) -> np.ndarray:
        A = np.asarray(A, dtype=np.float64)
        B = np.asarray(B, dtype=np.float64)
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1)
        return np.exp(-d2 / (2.0 * lengthscale**2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcess":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.X = X
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) or 1.0
        ys = (y - self.y_mean) / self.y_std
        best = None
        for lengthscale in (0.12, 0.2, 0.35, 0.6, 1.0):
            base = self._kernel(X, X, lengthscale)
            for noise in (1e-4, 1e-3, 1e-2, 4e-2):
                K = base + noise * np.eye(len(X))
                try:
                    L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    continue
                alpha = np.linalg.solve(K, ys)
                loglik = (
                    -0.5 * float(ys @ alpha)
                    - float(np.log(np.diag(L)).sum())
                    - 0.5 * len(X) * math.log(2.0 * math.pi)
                )
                if best is None or loglik > best[0]:
                    best = (loglik, lengthscale, K, alpha)
        if best is None:  # pragma: no cover - degenerate fallback
            self.lengthscale, self.K, self.alpha = 0.35, np.eye(len(X)), ys
        else:
            _ll, self.lengthscale, self.K, self.alpha = best
        return self

    def predict(self, Xnew: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Ks = self._kernel(np.asarray(Xnew, dtype=np.float64), self.X, self.lengthscale)
        mu_std = Ks @ self.alpha
        solved = np.linalg.solve(self.K, Ks.T)
        var_std = np.clip(1.0 - np.einsum("ij,ji->i", Ks, solved), 0.0, None)
        return mu_std * self.y_std + self.y_mean, np.sqrt(var_std) * self.y_std


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, best: float, xi: float = 0.01) -> np.ndarray:
    sigma = np.asarray(sigma, dtype=np.float64)
    imp = np.asarray(mu, dtype=np.float64) - best - xi
    ei = np.zeros_like(imp)
    mask = sigma > 1e-12
    if mask.any():
        z = imp[mask] / sigma[mask]
        phi = np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
        Phi = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
        ei[mask] = imp[mask] * Phi + sigma[mask] * phi
    return ei


# -------------------------------------------------------------------------- scoring
def score_metrics(metrics: dict, weights: dict) -> float:
    return float(
        weights.get("coverage", 1.0) * metrics.get("weighted_coverage", 0.0)
        - weights.get("towers", 0.0) * metrics.get("towers", 0)
        - weights.get("backbone_km", 0.0) * metrics.get("backbone_km", 0.0)
    )


def pareto_front(rows: list[dict]) -> list[dict]:
    """Non-dominated rows: maximize coverage, minimize towers and backbone."""
    ok = [r for r in rows if r.get("score") is not None and r.get("error") is None]
    front = []
    for r in ok:
        dominated = False
        for s in ok:
            if s is r:
                continue
            if (
                s["weighted_coverage"] >= r["weighted_coverage"]
                and s["towers"] <= r["towers"]
                and s["backbone_km"] <= r["backbone_km"]
                and (s["weighted_coverage"] > r["weighted_coverage"]
                     or s["towers"] < r["towers"] or s["backbone_km"] < r["backbone_km"])
            ):
                dominated = True
                break
        if not dominated:
            front.append(r)
    return front


# ---------------------------------------------------------------------------- trials
def run_trial(params: DesignParams, weights: dict, log_path: Path) -> dict:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row: dict = {"name": params.name, "started_utc": started, "params": params_to_dict(params)}
    try:
        result = build_design(params, render=False)
        metrics = {
            "towers": len(result["stations"]),
            "weighted_coverage": result["coverage"]["weighted_coverage_fraction"],
            "coverage": result["coverage"]["coverage_fraction"],
            "backbone_km": result["totals"]["total_backbone_km"],
            "relays": result["totals"]["relays"],
            "confirmed_links": result["totals"]["tier2_confirmed"],
        }
        row.update(metrics)
        row["score"] = score_metrics(metrics, weights)
        row["error"] = None
    except Exception as exc:  # noqa: BLE001 - record and continue the series
        row.update({"score": None, "error": f"{type(exc).__name__}: {exc}"})
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    status = f"score={row['score']:.4f}" if row["error"] is None else f"ERROR {row['error']}"
    print(f"[{params.name}] {status}  ({started})")
    return row


def write_summary(rows: list[dict], csv_path: Path) -> None:
    fields = ["name", "towers", "weighted_coverage", "coverage", "backbone_km",
              "relays", "confirmed_links", "score", "error"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def render_design(name: str) -> Path:
    from lunar_surface import LunarSurface
    from rendering import export_placement_html
    from sites import SiteRegistry

    placement_path = ROOT / "data" / "derived" / "design" / name / "placement.json"
    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    registry = SiteRegistry.from_directory()
    surface = LunarSurface.from_geotiff(stride=8)
    eligible = Path(placement.get("master_80m_raster") or "")
    if not eligible.is_absolute():
        eligible = ROOT / eligible
    out = export_placement_html(
        surface, registry, placement,
        FIGURES_DIR / f"design_{name}_3d.html",
        eligible_path=eligible, stride=1,
        zscale=3.0, window_size=(1600, 1100), background="black",
    )
    print(f"rendered best design: {out}")
    return out


def _finish(rows: list[dict], mode: str, weights: dict, render_best: bool) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok_rows = [r for r in rows if r.get("error") is None]
    best = max(ok_rows, key=lambda r: r["score"]) if ok_rows else None
    front = pareto_front(rows)
    summary = {
        "mode": mode,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "objective_weights": weights,
        "best": None if best is None else {"name": best["name"], "score": best["score"], "params": best["params"]},
        "pareto_front": [
            {"name": r["name"], "towers": r["towers"],
             "weighted_coverage": r["weighted_coverage"], "backbone_km": r["backbone_km"]}
            for r in front
        ],
        "trials": len(rows),
        "successful": len(ok_rows),
    }
    (OUT_DIR / f"{mode}_summary.json").write_text(json.dumps(summary, indent=2))
    write_summary(rows, OUT_DIR / f"{mode}_results.csv")
    print(f"\nwrote {OUT_DIR / f'{mode}_results.csv'} and {mode}_summary.json")
    if best is not None:
        print(f"best: {best['name']} score={best['score']:.4f} "
              f"towers={best['towers']} weighted_coverage={best['weighted_coverage']:.1%}")
    if front:
        print("pareto front:", ", ".join(r["name"] for r in front))
    if render_best and best is not None:
        render_design(best["name"])
    return summary


# ------------------------------------------------------------------------- sweep mode
def run_sweep(file_path: Path, *, full: bool, render_best: bool) -> dict:
    spec = json.loads(Path(file_path).read_text(encoding="utf-8"))
    weights = {**DEFAULT_OBJECTIVE_WEIGHTS, **spec.get("objective_weights", {})}
    base = load_params(spec.get("base", str(DEFAULT_CONFIG_PATH)))
    overrides = FULL_OVERRIDES if full else FAST_OVERRIDES
    log_path = OUT_DIR / "sweep_results.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    rows = []
    for cfg in spec["configs"]:
        values = params_to_dict(base)
        values.update(overrides)
        values.update(cfg.get("params", {}))
        values["name"] = cfg.get("name") or values.get("name", "sweep")
        for key in ("base_xy", "base_lonlat"):
            if isinstance(values.get(key), list):
                values[key] = tuple(values[key])
        rows.append(run_trial(DesignParams(**values), weights, log_path))
    return _finish(rows, "sweep", weights, render_best)


# ---------------------------------------------------------------------------- BO mode
# (name, low, high, transform) — transforms: identity, int, log10
BO_DIMS = [
    ("towers", 4.0, 16.0, "int"),
    ("mast_m", 5.0, 30.0, "lin"),
    ("dish_m", -1.0, 0.301, "log10"),          # 0.1 .. 2.0 m
    ("rate_mbps", -1.0, 2.0, "log10"),         # 0.1 .. 100 Mbps
    ("freq_ghz", math.log10(2.2), math.log10(32.0), "log10"),
    ("min_spacing_km", 2.0, 10.0, "lin"),
    ("max_range_km", 120.0, 280.0, "lin"),
]


def _denormalize(x: np.ndarray, base: DesignParams, name: str) -> DesignParams:
    values = params_to_dict(base)
    for xi, (field, lo, hi, kind) in zip(x, BO_DIMS):
        raw = lo + float(np.clip(xi, 0.0, 1.0)) * (hi - lo)
        if kind == "int":
            values[field] = int(round(raw))
        elif kind == "log10":
            values[field] = float(10.0**raw)
        else:
            values[field] = round(float(raw), 3)
    values["freq_ghz"] = values.pop("freq_ghz", None)
    values["name"] = name
    return DesignParams(**values)


def _encode(params: DesignParams) -> np.ndarray:
    out = []
    for field, lo, hi, kind in BO_DIMS:
        value = params.freq_ghz_resolved if field == "freq_ghz" else getattr(params, field)
        raw = math.log10(value) if kind == "log10" else float(value)
        out.append(float(np.clip((raw - lo) / (hi - lo), 0.0, 1.0)))
    return np.asarray(out)


def run_bo(*, init: int, iterations: int, seed: int, full: bool, render_best: bool,
           base: DesignParams, weights: dict) -> dict:
    rng = np.random.default_rng(seed)
    overrides = FULL_OVERRIDES if full else FAST_OVERRIDES
    log_path = OUT_DIR / "bo_results.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    base_fast = DesignParams(**{**params_to_dict(base), **overrides})
    rows: list[dict] = []
    X: list[np.ndarray] = []
    y: list[float] = []

    def evaluate(x: np.ndarray, tag: str) -> None:
        params = _denormalize(x, base_fast, tag)
        row = run_trial(params, weights, log_path)
        rows.append(row)
        if row["error"] is None:
            X.append(np.asarray(x, dtype=np.float64))
            y.append(float(row["score"]))

    # Initial design: the configured base point + random (Latin-hypercube-ish).
    evaluate(_encode(base_fast), "bo_init0")
    for i in range(1, init):
        evaluate(rng.random(len(BO_DIMS)), f"bo_init{i}")

    for it in range(iterations):
        gp = GaussianProcess().fit(np.array(X), np.array(y))
        candidates = [rng.random((4000, len(BO_DIMS)))]
        best_x = X[int(np.argmax(y))]
        jitter = np.clip(best_x + rng.normal(0, 0.15, size=(2000, len(BO_DIMS))), 0.0, 1.0)
        candidates.append(jitter)
        cand = np.vstack(candidates)
        mu, sigma = gp.predict(cand)
        ei = expected_improvement(mu, sigma, best=float(max(y)))
        order = np.argsort(ei)[::-1]
        chosen = None
        for idx in order:
            if min(float(np.linalg.norm(cand[idx] - x)) for x in X) > 1e-3:
                chosen = cand[idx]
                break
        if chosen is None:
            chosen = cand[order[0]]
        evaluate(chosen, f"bo_{it + 1}")

    return _finish(rows, "bo", weights, render_best)


# -------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", type=str, default=None, help="sweep spec JSON (default mode if given)")
    ap.add_argument("--bo", action="store_true", help="Bayesian optimization mode")
    ap.add_argument("--init", type=int, default=4, help="BO initial evaluations (incl. base point)")
    ap.add_argument("--iterations", type=int, default=6, help="BO iterations after init")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--base", type=str, default=str(DEFAULT_CONFIG_PATH),
                    help="base parameter JSON for BO/sweep")
    ap.add_argument("--full", action="store_true",
                    help="full-fidelity evaluations (much slower; default is fast tier)")
    ap.add_argument("--no-render-best", action="store_true")
    args = ap.parse_args(argv)

    if args.bo:
        base = load_params(args.base)
        run_bo(
            init=max(2, args.init), iterations=args.iterations, seed=args.seed,
            full=args.full, render_best=not args.no_render_best,
            base=base, weights=DEFAULT_OBJECTIVE_WEIGHTS,
        )
    else:
        run_sweep(Path(args.file or (ROOT / "experiments.json")),
                  full=args.full, render_best=not args.no_render_best)


if __name__ == "__main__":
    main()
