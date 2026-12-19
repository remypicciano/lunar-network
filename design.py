"""Parameterised lunar surface network design: enter parameters, get towers.

This is the "turn the dials" front-end over the pipeline built so far
(``areas.py`` chunks → ``place.py`` candidates/graph → ``los.py`` geometry):

1. **Eligible chunks** for the requested slope/min-area filter are built (or
   reused) as an areas store — see ``areas.py``. The 20°/0.01 km² default
   reuses ``data/derived/areas_index.json`` directly.
2. **Candidates** are sampled inside those chunks and thinned by point score.
3. **Graph** of candidate links where *both* conditions hold: geometric
   LOS + Fresnel clearance (``los.link_clearance``) **and** RF link budget
   closes for the chosen band/terminal (``los.link_budget_margin_db``).
4. **Coverage-greedy selection**: with ``N`` towers requested, repeatedly add
   the candidate covering the most still-uncovered demand (demand = candidate
   points, weighted by sqrt of host-blob area). An optional **base** (a site
   key, or x/y, or lon/lat) is anchored as tower #1 first.
5. **Backbone**: selected towers are connected by cheapest paths through the
   confirmed graph (Dijkstra); intermediate candidates on those paths are
   emitted as relay hops.
6. **Render**: stations, backbone tubes, relay dots and per-candidate
   coverage dots (green covered / red uncovered) to interactive HTML + PNG.

Parameters live in a JSON file (default: ``design_params.json`` in the project
root — edit it, then run ``python design.py``). Guided prompts
(``--interactive``) and a Python API (``build_design(DesignParams(...))`` from
your own script) are alternatives; there are no long ``--towers --band ...``
flag chains to maintain.

Example — edit ``design_params.json``::

    {
      "name": "demo",
      "towers": 8,
      "base_site": "Site04",
      "band": "X",
      "mast_m": 10,
      "dish_m": 0.5,
      "rate_mbps": 1,
      "slope_deg": 20,
      "min_area_km2": 0.01
    }

then::

    python design.py                      # uses ./design_params.json
    python design.py --config other.json  # a different parameter set

or from your own Python file::

    from design import DesignParams, build_design
    build_design(DesignParams(name="ka12", towers=12, band="Ka",
                              mast_m=15, dish_m=0.3, rate_mbps=10,
                              slope_deg=15))

Outputs per design name: ``data/derived/design/<name>/placement.json``
(stations, provenance, coverage, relays, backbone), the exact
``design_params.json`` used, ``candidates.csv``,
``placement_edges.jsonl``, and ``figures/design_<name>_3d.html`` /
``.png``. Defaults never overwrite the ``place.py`` outputs.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from areas import INDEX_PATH as DEFAULT_AREAS_INDEX
from areas import MASTER_AREAS_PATH as DEFAULT_MASTER_AREAS
from areas import build_areas, load_areas_index
from los import TerrainSampler
from place import (
    PlacementConfig,
    _adjacency,
    _norm_weights,
    build_graph,
    connected_components,
    generate_candidates,
    thin_candidates,
)
from sites import MASTER_PATH, SITE_DIR, SiteRegistry

ROOT = Path(__file__).resolve().parent
DESIGN_ROOT = ROOT / "data" / "derived" / "design"
FIGURES_DIR = ROOT / "figures"

BANDS_GHZ = {"S": 2.2, "C": 6.0, "X": 8.4, "Ku": 15.0, "Ka": 32.0}


@dataclass
class DesignParams:
    name: str = "design1"
    towers: int = 8
    base_site: str | None = None
    base_xy: tuple[float, float] | None = None
    base_lonlat: tuple[float, float] | None = None
    band: str = "X"
    freq_ghz: float | None = None  # explicit override of band preset
    mast_m: float = 10.0
    dish_m: float = 0.5
    tx_w: float = 10.0
    rate_mbps: float = 1.0
    ebno_required_db: float = 6.0
    slope_deg: float = 20.0
    min_area_km2: float = 0.01
    conservative: bool = False
    max_toterr_m: float | None = None
    rebuild_areas: bool = False
    min_spacing_km: float = 3.0
    max_range_km: float = 200.0
    seed: int = 42
    site_dir: str | None = None
    master_dem: str | None = None
    # Evaluation fidelity (full pipeline defaults; experiments.py lowers these
    # for fast Bayesian-optimization trials, then re-renders the winner full-size)
    top_blobs_per_site: int = 6
    samples_per_blob: int = 30
    step_coarse_m: float = 250.0
    step_fine_m: float = 25.0
    tier2_cap: int = 4000

    @property
    def freq_hz(self) -> float:
        ghz = self.freq_ghz if self.freq_ghz is not None else BANDS_GHZ[self.band]
        return float(ghz) * 1e9

    @property
    def freq_ghz_resolved(self) -> float:
        return self.freq_hz / 1e9


# --------------------------------------------------------------------------- areas
def ensure_areas(params: DesignParams, design_dir: Path, registry: SiteRegistry):
    """Return (index_path, master_80m_path) for the requested chunk filter.

    The default parameterisation reuses the existing store; anything else is
    built once into this design's own directory and reused on later runs
    (unless ``rebuild_areas``).
    """
    if (
        params.slope_deg == 20.0
        and params.min_area_km2 == 0.01
        and not params.conservative
        and params.max_toterr_m is None
        and params.site_dir is None
        and params.master_dem is None
    ):
        return DEFAULT_AREAS_INDEX, DEFAULT_MASTER_AREAS

    import hashlib

    key_parts = [f"slope{params.slope_deg:g}", f"min{params.min_area_km2:g}"]
    if params.conservative:
        key_parts.append("conservative")
    if params.max_toterr_m is not None:
        key_parts.append(f"toterr{params.max_toterr_m:g}")
    if params.site_dir or params.master_dem:
        digest = hashlib.md5(
            f"{params.site_dir}|{params.master_dem}".encode()
        ).hexdigest()[:8]
        key_parts.append(f"src{digest}")
    variant_dir = DESIGN_ROOT / "_areas" / "_".join(key_parts)
    index_path = variant_dir / "areas_index.json"
    master_path = variant_dir / "eligible_areas_80m.tif"
    if index_path.exists() and not params.rebuild_areas:
        print(f"reusing chunk variant {index_path}")
        return index_path, master_path
    print(
        f"building chunk variant (slope<={params.slope_deg:g} deg, "
        f"min {params.min_area_km2:g} km2) — this is the slow step ..."
    )
    build_areas(
        registry=registry,
        slope_threshold=params.slope_deg,
        min_area_km2=params.min_area_km2,
        include_slope_uncertainty=params.conservative,
        max_toterr=params.max_toterr_m,
        out_dir=variant_dir / "areas_5m",
        index_path=index_path,
        master_path=master_path,
    )
    return index_path, master_path


# ------------------------------------------------------------------------ selection
def _demand_weights(nodes, mode: str = "sqrt_area") -> np.ndarray:
    if mode == "uniform":
        return np.ones(len(nodes))
    return np.sqrt(np.array([max(n.blob_area_km2, 0.0) for n in nodes]))


def select_for_coverage(nodes, edges, n_towers: int, base_idx: int | None, *, demand_mode: str = "sqrt_area"):
    """Greedy max-coverage tower selection over the confirmed graph."""
    adj = _adjacency(nodes, edges)
    comps = connected_components(adj, len(nodes))
    if base_idx is not None:
        pool = next(c for c in comps if base_idx in c)
    else:
        pool = comps[0] if comps else []
    pool_set = set(pool)
    weights = _demand_weights(nodes, demand_mode)
    total_weight = float(weights.sum())

    def neighbourhood(idx: int) -> set[int]:
        return {idx} | {n for n, _e in adj.get(idx, [])}

    selected: list[int] = []
    provenance: list[dict] = []
    covered: set[int] = set()

    if base_idx is not None and len(selected) < n_towers:
        before = set(covered)
        selected.append(base_idx)
        covered |= neighbourhood(base_idx)
        provenance.append(
            {
                "order": 1,
                "kind": "base_anchor",
                "candidate_id": int(nodes[base_idx].cid),
                "site_key": nodes[base_idx].site_key,
                "point_score": round(float(nodes[base_idx].point_score), 4),
                "confirmed_degree": int(len(adj.get(base_idx, []))),
                "covered_before": 0,
                "covered_after": len(covered),
                "newly_covered": len(covered - before),
                "via": None,
            }
        )

    while len(selected) < n_towers:
        best_key = None
        best_idx = None
        best_gain_w = 0.0
        best_gain_n = 0
        for idx in sorted(pool_set):
            if idx in selected:
                continue
            fresh = neighbourhood(idx) - covered
            if not fresh:
                continue
            gain_w = float(weights[list(fresh)].sum()) if fresh else 0.0
            key = (gain_w, len(fresh), float(nodes[idx].point_score))
            if best_key is None or key > best_key:
                best_key, best_idx, best_gain_w, best_gain_n = key, idx, gain_w, len(fresh)
        if best_idx is None:
            break
        before_count, before_weight = len(covered), float(weights[list(covered)].sum()) if covered else 0.0
        selected.append(best_idx)
        covered |= neighbourhood(best_idx)
        after_weight = float(weights[list(covered)].sum())
        provenance.append(
            {
                "order": len(selected),
                "kind": "coverage_greedy",
                "candidate_id": int(nodes[best_idx].cid),
                "site_key": nodes[best_idx].site_key,
                "point_score": round(float(nodes[best_idx].point_score), 4),
                "confirmed_degree": int(len(adj.get(best_idx, []))),
                "covered_before": before_count,
                "covered_after": len(covered),
                "newly_covered": len(covered) - before_count,
                "demand_gain": round(best_gain_w, 2),
                "weighted_coverage_after": round(after_weight / total_weight, 4) if total_weight else 0.0,
                "via": None,
            }
        )

    coverage = {
        "covered_candidates": int(len(covered)),
        "candidate_count": int(len(nodes)),
        "coverage_fraction": round(len(covered) / max(1, len(nodes)), 4),
        "weighted_coverage_fraction": round(
            float(weights[list(covered)].sum()) / total_weight, 4
        ) if covered and total_weight else 0.0,
        "stations": len(selected),
        "pool_component_size": len(pool),
        "component_sizes": [len(c) for c in comps],
    }
    return selected, provenance, covered, coverage


def backbone_paths(nodes, edges, selected: list[int]):
    """Connect selected towers by cheapest confirmed-graph paths (Dijkstra)."""
    adj = _adjacency(nodes, edges)
    if not selected:
        return [], []
    included: set[int] = {selected[0]}
    connected: set[int] = {selected[0]}
    path_pairs: set[tuple[int, int]] = set()
    relays: set[int] = set()

    def path_cost(edge) -> float:
        return float(edge.distance_m) * (1.2 - float(np.clip(edge.score, 0.0, 1.0)))

    while not set(selected) <= connected:
        dist: dict[int, float] = {}
        prev: dict[int, tuple[int, object]] = {}
        heap: list[tuple[float, int]] = []
        for src in included:
            dist[src] = 0.0
            heapq.heappush(heap, (0.0, src))
        target = None
        while heap:
            d, node = heapq.heappop(heap)
            if d > dist.get(node, math.inf):
                continue
            if node in selected and node not in connected:
                target = node
                break
            for nxt, edge in adj.get(node, []):
                nd = d + path_cost(edge)
                if nd < dist.get(nxt, math.inf):
                    dist[nxt] = nd
                    prev[nxt] = (node, edge)
                    heapq.heappush(heap, (nd, nxt))
        if target is None:
            break
        # Reconstruct target <- ... <- included tree.
        node = target
        chain = [target]
        while node in prev:
            node, _edge = prev[node]
            chain.append(node)
            if node in included:
                break
        chain.reverse()
        for a, b in zip(chain, chain[1:]):
            path_pairs.add((min(a, b), max(a, b)))
            included.add(a)
            included.add(b)
            if a in selected:
                connected.add(a)
            if b in selected:
                connected.add(b)
            if a not in selected:
                relays.add(a)
            if b not in selected:
                relays.add(b)
        connected.add(target)

    by_pair = {(min(e.i, e.j), max(e.i, e.j)): e for e in edges}
    path_edges = [by_pair[p] for p in sorted(path_pairs) if p in by_pair]
    return path_edges, sorted(relays)


# ----------------------------------------------------------------------------- build
def _sanitize(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "design1"


def build_design(params: DesignParams, *, render: bool = True) -> dict:
    params.name = _sanitize(params.name)
    design_dir = DESIGN_ROOT / params.name
    design_dir.mkdir(parents=True, exist_ok=True)
    html_path = FIGURES_DIR / f"design_{params.name}_3d.html"
    png_path = FIGURES_DIR / f"design_{params.name}_3d.png"

    registry = SiteRegistry.from_directory(
        params.site_dir or SITE_DIR,
        params.master_dem or MASTER_PATH,
    )
    index_path, master_80_path = ensure_areas(params, design_dir, registry)
    areas_index = load_areas_index(index_path)
    sampler = TerrainSampler(registry, master_path=params.master_dem or MASTER_PATH)

    place_cfg = PlacementConfig(
        seed=params.seed,
        stations=params.towers,
        freq_ghz=params.freq_ghz_resolved,
        mast_m=params.mast_m,
        slope_threshold_deg=params.slope_deg,
        areas_index_path=str(index_path),
        site_dir=params.site_dir,
        master_dem=params.master_dem,
        min_spacing_km=params.min_spacing_km,
        max_range_km=params.max_range_km,
        top_blobs_per_site=params.top_blobs_per_site,
        samples_per_blob=params.samples_per_blob,
        step_coarse_m=params.step_coarse_m,
        step_fine_m=params.step_fine_m,
        tier2_cap=params.tier2_cap,
        link_budget=True,
        dish_m=params.dish_m,
        tx_w=params.tx_w,
        rate_mbps=params.rate_mbps,
        ebno_required_db=params.ebno_required_db,
    )

    print("sampling candidates from eligible chunks ...")
    raw = generate_candidates(registry, sampler, areas_index, place_cfg)
    nodes = thin_candidates(raw, place_cfg)
    print(f"  {len(raw):,} sampled -> {len(nodes):,} thinned")
    if len(nodes) < 2:
        raise RuntimeError("fewer than 2 candidates survived; relax slope/spacing/sampling")

    print(f"building LOS+Fresnel+link-budget graph ({params.freq_ghz_resolved:g} GHz) ...")
    edges, stats = build_graph(nodes, sampler, place_cfg)
    print(f"  pairs={stats['pairs_in_range']:,} confirmed={stats['tier2_confirmed']:,}")
    if not edges:
        raise RuntimeError("no compatible links found; relax mast/dish/rate/range")

    # Base anchor resolution.
    base_idx: int | None = None
    base_description = None
    if params.base_site:
        in_site = [i for i, n in enumerate(nodes) if n.site_key == params.base_site]
        if not in_site:
            raise RuntimeError(f"no candidates in base site {params.base_site!r}")
        base_idx = max(in_site, key=lambda i: nodes[i].point_score)
        base_description = f"best candidate in {params.base_site}"
    elif params.base_xy:
        bx, by = params.base_xy
        base_idx = min(range(len(nodes)), key=lambda i: math.hypot(nodes[i].x - bx, nodes[i].y - by))
        base_description = f"nearest candidate to ({bx:g}, {by:g})"
    elif params.base_lonlat:
        lon0, lat0 = params.base_lonlat
        base_idx = min(
            range(len(nodes)),
            key=lambda i: math.hypot(nodes[i].lon - lon0, nodes[i].lat - lat0),
        )
        base_description = f"nearest candidate to lon/lat ({lon0:g}, {lat0:g})"

    print("selecting towers to maximize coverage ...")
    selected, provenance, covered, coverage = select_for_coverage(
        nodes, edges, params.towers, base_idx
    )
    path_edges, relay_idx = backbone_paths(nodes, edges, selected)
    sel_by_cid = {int(p["candidate_id"]): p for p in provenance}

    stations = []
    for rank, idx in enumerate(selected, start=1):
        node = nodes[idx]
        links = []
        for edge in path_edges:
            if idx in (edge.i, edge.j):
                other = nodes[edge.j if edge.i == idx else edge.i]
                links.append(
                    {
                        "to_candidate": int(other.cid),
                        "to_site": other.site_key,
                        "distance_km": round(edge.distance_m / 1000.0, 2),
                        "min_clearance_m": round(edge.min_clearance_m, 1),
                        "min_fresnel_ratio": round(edge.min_fresnel_ratio, 3),
                        "link_margin_db": None if edge.link_margin_db is None else round(edge.link_margin_db, 1),
                        "edge_score": round(edge.score, 4),
                    }
                )
        degree = sum(1 for e in edges if idx in (e.i, e.j))
        stations.append(
            {
                "rank": rank,
                "role": "base" if idx == base_idx else "station",
                "candidate_id": int(node.cid),
                "site_id": int(node.site_id),
                "site_key": node.site_key,
                "blob_id": int(node.blob_id),
                "blob_area_km2": float(node.blob_area_km2),
                "x": round(node.x, 1), "y": round(node.y, 1), "z": round(node.z, 2),
                "lon": round(node.lon, 5), "lat": round(node.lat, 5),
                "slope_deg": round(node.slope_deg, 2),
                "toterr_m": None if node.toterr_m is None else round(node.toterr_m, 3),
                "point_score": round(node.point_score, 4),
                "score_parts": node.score_parts,
                "selection": sel_by_cid.get(int(node.cid)),
                "confirmed_degree": degree,
                "backbone_links": links,
            }
        )

    relays = [
        {
            "candidate_id": int(nodes[i].cid),
            "site_key": nodes[i].site_key,
            "blob_id": int(nodes[i].blob_id),
            "x": round(nodes[i].x, 1), "y": round(nodes[i].y, 1), "z": round(nodes[i].z, 2),
        }
        for i in relay_idx
    ]
    coverage_candidates = [
        {"x": round(n.x, 1), "y": round(n.y, 1), "z": round(n.z, 2), "covered": bool(i in covered)}
        for i, n in enumerate(nodes)
    ]

    totals = {
        "candidates_sampled": len(raw),
        "candidates_thinned": len(nodes),
        **stats,
        "backbone_path_links": len(path_edges),
        "relays": len(relays),
        "total_backbone_km": round(sum(e.distance_m for e in path_edges) / 1000.0, 2),
    }
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design_name": params.name,
        "params": {**asdict(params), "freq_ghz_resolved": params.freq_ghz_resolved,
                   "base_xy": list(params.base_xy) if params.base_xy else None,
                   "base_lonlat": list(params.base_lonlat) if params.base_lonlat else None,
                   "base_description": base_description,
                   "base_candidate_id": None if base_idx is None else int(nodes[base_idx].cid)},
        "config": {
            "freq_ghz": params.freq_ghz_resolved,
            "mast_m": params.mast_m,
            "dish_m": params.dish_m,
            "tx_w": params.tx_w,
            "rate_mbps": params.rate_mbps,
        },
        "areas_index": str(index_path),
        "master_80m_raster": str(master_80_path),
        "weights": {
            "point": _norm_weights(
                {"slope": place_cfg.w_slope, "uncert": place_cfg.w_uncert,
                 "elev": place_cfg.w_elev, "blob": place_cfg.w_blob}
            ),
            "edge": _norm_weights(
                {"margin": place_cfg.w_margin, "dist": place_cfg.w_dist,
                 "quality": place_cfg.w_quality}
            ),
        },
        "totals": totals,
        "coverage": coverage,
        "stations": stations,
        "selection_provenance": provenance,
        "backbone": [e.to_dict() for e in path_edges],
        "relays": relays,
        "coverage_candidates": coverage_candidates,
    }

    placement_path = design_dir / "placement.json"
    placement_path.write_text(json.dumps(result, indent=2))
    # Snapshot of exactly the parameters used, for reproducibility.
    (design_dir / "design_params.json").write_text(
        json.dumps(params_to_dict(params), indent=2)
    )
    with (design_dir / "placement_edges.jsonl").open("w", encoding="utf-8") as fh:
        for edge in sorted(edges, key=lambda e: e.score, reverse=True):
            fh.write(json.dumps(edge.to_dict()) + "\n")
    with (design_dir / "candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cid", "x", "y", "z", "lon", "lat", "site_id", "site_key",
                         "blob_id", "blob_area_km2", "slope_deg", "toterr_m", "point_score", "covered"])
        for i, node in enumerate(nodes):
            writer.writerow([node.cid, round(node.x, 1), round(node.y, 1), round(node.z, 2),
                             round(node.lon, 5), round(node.lat, 5), node.site_id, node.site_key,
                             node.blob_id, round(node.blob_area_km2, 3), round(node.slope_deg, 2),
                             "" if node.toterr_m is None else round(node.toterr_m, 3),
                             round(node.point_score, 4), int(i in covered)])

    print(f"\nwrote {placement_path}")
    print(f"stations={len(stations)} coverage={coverage['coverage_fraction']:.1%} "
          f"(weighted {coverage['weighted_coverage_fraction']:.1%}), "
          f"relays={len(relays)}, backbone={totals['total_backbone_km']:.0f} km")
    for station in stations:
        tag = " BASE" if station["role"] == "base" else ""
        print(f"  ANT-{station['rank']}{tag} {station['site_key']:<9} "
              f"({station['x']/1000:7.1f}, {station['y']/1000:7.1f}) km  "
              f"z={station['z']:7.1f} m  score={station['point_score']:.3f}")

    if render:
        from lunar_surface import LunarSurface
        from rendering import export_placement_html, render_placement_surface

        print("rendering interactive HTML ...")
        surface = LunarSurface.from_geotiff(stride=8)
        out = export_placement_html(
            surface, registry, result, html_path,
            eligible_path=master_80_path, stride=1,
            zscale=3.0, window_size=(1600, 1100), background="black",
        )
        print(f"  wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")
        print("rendering PNG ...")
        surface = LunarSurface.from_geotiff(stride=4)
        render_placement_surface(
            surface, registry, result,
            eligible_path=master_80_path,
            zscale=3.0, window_size=(1600, 1100),
            off_screen=True, show=False, background="black",
            screenshot=png_path,
        )
        print(f"  wrote {png_path}")
        print(f"\nopen {html_path}")

    return result


# ------------------------------------------------------------------------------- CLI
DEFAULT_CONFIG_PATH = ROOT / "design_params.json"


def _prompt_value(label: str, default: str, input_fn=input) -> str:
    raw = str(input_fn(f"{label} [{default}]: ")).strip()
    return raw or str(default)


def params_to_dict(params: DesignParams) -> dict:
    """JSON-serialisable parameter dict (tuples become lists)."""
    data = asdict(params)
    for key in ("base_xy", "base_lonlat"):
        if data.get(key) is not None:
            data[key] = [float(v) for v in data[key]]
    return data


def _canonical_band(band: str) -> str:
    for key in BANDS_GHZ:
        if key.upper() == str(band).upper():
            return key
    raise ValueError(f"band must be one of {sorted(BANDS_GHZ)}, got {band!r}")


def load_params(path: str | Path) -> DesignParams:
    """Load parameters from a JSON file like ``design_params.json``.

    Unknown keys are an error (typos shouldn't silently do nothing); tuples
    are restored from JSON lists; missing keys keep dataclass defaults.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a JSON object of parameters")
    allowed = set(DesignParams.__dataclass_fields__)
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(
            f"{path}: unknown parameter(s) {unknown}; allowed: {sorted(allowed)}"
        )
    for key in ("base_xy", "base_lonlat"):
        if data.get(key) is not None:
            values = data[key]
            if len(values) != 2:
                raise ValueError(f"{path}: {key} must have exactly 2 numbers")
            data[key] = (float(values[0]), float(values[1]))
    params = DesignParams(**data)
    params.band = _canonical_band(params.band)
    return params


def save_params(params: DesignParams, path: str | Path) -> None:
    Path(path).write_text(json.dumps(params_to_dict(params), indent=2) + "\n", encoding="utf-8")


def prompt_params(base: DesignParams, input_fn=input) -> DesignParams:
    """Ask for the main parameters, starting from ``base`` values."""
    values = params_to_dict(base)
    values["name"] = _prompt_value("Design name", values["name"], input_fn)
    values["towers"] = int(_prompt_value("Number of towers", str(values["towers"]), input_fn))
    values["base_site"] = _prompt_value(
        "Base site key (blank = none)", values.get("base_site") or "", input_fn
    ) or None
    values["band"] = _canonical_band(
        _prompt_value("Band S/C/X/Ku/Ka", values["band"], input_fn)
    )
    values["mast_m"] = float(_prompt_value("Mast height m", str(values["mast_m"]), input_fn))
    values["dish_m"] = float(_prompt_value("Dish diameter m", str(values["dish_m"]), input_fn))
    values["rate_mbps"] = float(_prompt_value("Data rate Mbps", str(values["rate_mbps"]), input_fn))
    values["slope_deg"] = float(_prompt_value("Chunk slope threshold deg", str(values["slope_deg"]), input_fn))
    for key in ("base_xy", "base_lonlat"):
        if values.get(key) is not None:
            values[key] = tuple(float(v) for v in values[key])
    return DesignParams(**values)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Design a lunar surface network from a JSON parameter file "
                    f"(default: {DEFAULT_CONFIG_PATH.name}). Edit the JSON, run, open the HTML."
    )
    ap.add_argument("--config", type=str, default=None,
                    help="parameter JSON file (default: ./design_params.json if present)")
    ap.add_argument("--interactive", action="store_true",
                    help="answer prompts, starting from the JSON values")
    ap.add_argument("--no-render", action="store_true", help="skip HTML/PNG rendering")
    args = ap.parse_args(argv)

    config_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    if config_path.exists():
        params = load_params(config_path)
        print(f"parameters: {config_path}")
    elif args.config:
        ap.error(f"config file not found: {config_path}")
    else:
        params = DesignParams()
        print(f"no {config_path.name} found — using built-in defaults")

    if args.interactive:
        params = prompt_params(params)
        if str(input_fn := input("Save these parameters to the JSON file? [y/N]: ")).strip().lower() in ("y", "yes"):
            save_params(params, config_path)
            print(f"wrote {config_path}")

    build_design(params, render=not args.no_render)


if __name__ == "__main__":
    main()
