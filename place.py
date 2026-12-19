"""Weighted antenna placement over the eligible 5 m areas.

Pipeline (see ``los.py`` for the geometry):

1. **Sample** candidate points inside the largest eligible blobs
   (``areas.py`` output), with point attributes read from the native 5 m
   ``surf`` / ``slp`` / ``toterr`` tiles.
2. **Point score** (0–1): low slope, low height uncertainty, high elevation
   (within-site percentile), large host blob. Weights are CLI-tunable.
3. **Thin** candidates by point score with a minimum spacing, so the graph
   stays tractable and stations do not clump.
4. **LOS screening** between nearby candidates: coarse pass on the master DEM,
   fine pass (5 m tiles) on survivors. An edge is *confirmed* when the chord
   clears terrain by ≥ 0.6 × the first Fresnel radius everywhere.
5. **Edge score** (0–1): LOS margin, link distance, endpoint quality.
6. **Select** a small connected backbone of stations with a Prim-style greedy
   walk that favours high-scoring links *and* uncovered neighbourhoods, so the
   final set spreads out instead of clustering on one rim.

Outputs in ``data/derived/``: ``placement.json`` (stations + backbone links +
coverage), ``placement_edges.jsonl`` (all confirmed links), ``candidates.csv``
(thinned candidate set with scores).

Example::

    python place.py --stations 8 --seed 42
    python place.py --w-margin 0.7 --w-dist 0.1 --stations 6   # margin-first
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio

from areas import load_areas_index
from los import TerrainSampler, link_budget_margin_db, link_clearance
from sites import SiteRegistry

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "derived"
PLACEMENT_PATH = OUT_DIR / "placement.json"
EDGES_PATH = OUT_DIR / "placement_edges.jsonl"
CANDIDATES_PATH = OUT_DIR / "candidates.csv"


@dataclass
class PlacementConfig:
    seed: int = 42
    stations: int = 8
    freq_ghz: float = 8.4
    mast_m: float = 10.0
    slope_threshold_deg: float = 20.0
    # Which eligible-chunk store to sample, and from which source dataset.
    # Defaults = areas.py defaults; point at a variant index / tile directory
    # to re-run placement on different chunks without touching stored defaults.
    areas_index_path: str = "data/derived/areas_index.json"
    site_dir: str | None = None
    master_dem: str | None = None
    top_blobs_per_site: int = 6
    samples_per_blob: int = 30
    min_spacing_km: float = 3.0
    max_candidates: int = 600
    max_range_km: float = 200.0
    step_coarse_m: float = 250.0
    step_fine_m: float = 25.0
    tier2_cap: int = 4000
    # point-score weights (slope, uncertainty, elevation, blob size)
    w_slope: float = 0.35
    w_uncert: float = 0.15
    w_elev: float = 0.30
    w_blob: float = 0.20
    # edge-score weights (margin, distance, endpoint quality)
    w_margin: float = 0.50
    w_dist: float = 0.20
    w_quality: float = 0.30
    fresnel_frac: float = 0.6
    # Optional link-budget gate (design.py enables it): an edge must close
    # with margin >= 0 dB for the chosen terminal class, on top of LOS/Fresnel.
    link_budget: bool = False
    dish_m: float = 0.5
    tx_w: float = 10.0
    rate_mbps: float = 1.0
    ebno_required_db: float = 6.0


@dataclass
class Candidate:
    cid: int
    x: float
    y: float
    z: float
    lon: float
    lat: float
    site_id: int
    site_key: str
    blob_id: int
    blob_area_km2: float
    slope_deg: float
    toterr_m: float | None
    point_score: float
    score_parts: dict = field(default_factory=dict)


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(1)


def _norm_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in weights.values())
    if total <= 0:
        raise ValueError(f"weights must sum to a positive value: {weights}")
    return {k: max(0.0, float(v)) / total for k, v in weights.items()}


# ------------------------------------------------------------------- candidates
def generate_candidates(
    registry: SiteRegistry,
    sampler: TerrainSampler,
    areas_index: dict,
    cfg: PlacementConfig,
) -> list[Candidate]:
    rng = np.random.default_rng(cfg.seed)
    point_w = _norm_weights(
        {"slope": cfg.w_slope, "uncert": cfg.w_uncert, "elev": cfg.w_elev, "blob": cfg.w_blob}
    )
    candidates: list[Candidate] = []

    for site in areas_index["sites"]:
        blobs = [b for b in site["blobs"][: cfg.top_blobs_per_site] if b["area_km2"] > 0]
        if not blobs:
            continue
        patch = registry.patch(site["key"])
        blob_ids = [int(b["blob_id"]) for b in blobs]
        blob_meta = {int(b["blob_id"]): b for b in blobs}

        labels = _read(ROOT / site["raster"])
        surf = _read(patch.products["surf"]).astype(np.float32)
        slp = _read(patch.products["slp"]).astype(np.float32)
        toterr_arr = (
            _read(patch.products["toterr"]).astype(np.float32) if "toterr" in patch.products else None
        )

        # Within-site elevation percentile reference (subsampled for speed).
        finite_surf = surf[np.isfinite(surf)]
        if finite_surf.size > 200_000:
            finite_surf = finite_surf[:: finite_surf.size // 200_000]
        elev_sorted = np.sort(finite_surf)

        transform = patch.transform
        for blob_id in blob_ids:
            rows, cols = np.nonzero(labels == blob_id)
            if rows.size == 0:
                continue
            take = min(cfg.samples_per_blob, rows.size)
            pick = rng.choice(rows.size, size=take, replace=False)
            r = rows[pick]
            c = cols[pick]
            xs = transform.c + (c + 0.5) * transform.a + (r + 0.5) * transform.b
            ys = transform.f + (c + 0.5) * transform.d + (r + 0.5) * transform.e
            zs = surf[r, c].astype(np.float64)
            slopes = slp[r, c].astype(np.float64)
            terr = toterr_arr[r, c].astype(np.float64) if toterr_arr is not None else np.full(take, np.nan)

            lon, lat = sampler.xy_to_lonlat(xs, ys)
            meta = blob_meta[blob_id]
            blob_score = float(np.clip(np.log10(max(meta["area_km2"], 1e-6)) / 2.6, 0.0, 1.0))

            for i in range(take):
                slope_score = float(np.clip(1.0 - slopes[i] / cfg.slope_threshold_deg, 0.0, 1.0))
                uncert_score = (
                    float(1.0 / (1.0 + terr[i])) if np.isfinite(terr[i]) else 0.3
                )
                elev_score = (
                    float(np.searchsorted(elev_sorted, zs[i]) / max(1, elev_sorted.size))
                    if elev_sorted.size
                    else 0.5
                )
                parts = {
                    "slope": round(slope_score, 4),
                    "uncert": round(uncert_score, 4),
                    "elev": round(elev_score, 4),
                    "blob": round(blob_score, 4),
                }
                score = (
                    point_w["slope"] * slope_score
                    + point_w["uncert"] * uncert_score
                    + point_w["elev"] * elev_score
                    + point_w["blob"] * blob_score
                )
                candidates.append(
                    Candidate(
                        cid=len(candidates),
                        x=float(xs[i]), y=float(ys[i]), z=float(zs[i]),
                        lon=float(np.asarray(lon).ravel()[i]), lat=float(np.asarray(lat).ravel()[i]),
                        site_id=int(site["site_id"]), site_key=site["key"],
                        blob_id=int(blob_id), blob_area_km2=float(meta["area_km2"]),
                        slope_deg=float(slopes[i]),
                        toterr_m=None if not np.isfinite(terr[i]) else float(terr[i]),
                        point_score=float(score), score_parts=parts,
                    )
                )
        del labels, surf, slp, toterr_arr
    return candidates


def thin_candidates(candidates: list[Candidate], cfg: PlacementConfig) -> list[Candidate]:
    """Greedy max-score subset with minimum spacing (grid-hash accelerated)."""
    spacing = cfg.min_spacing_km * 1000.0
    cell = max(spacing, 1.0)
    grid: dict[tuple[int, int], list[Candidate]] = defaultdict(list)
    accepted: list[Candidate] = []

    for cand in sorted(candidates, key=lambda c: c.point_score, reverse=True):
        if len(accepted) >= cfg.max_candidates:
            break
        gx, gy = int(cand.x // cell), int(cand.y // cell)
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in grid.get((gx + dx, gy + dy), []):
                    if math.hypot(cand.x - other.x, cand.y - other.y) < spacing:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            accepted.append(cand)
            grid[(gx, gy)].append(cand)

    for new_id, cand in enumerate(accepted):
        cand.cid = new_id
    return accepted


# ------------------------------------------------------------------------- graph
@dataclass
class Edge:
    i: int
    j: int
    distance_m: float
    min_clearance_m: float
    min_fresnel_ratio: float
    margin_score: float
    dist_score: float
    quality_score: float
    score: float
    link_margin_db: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _budget_margin(cfg: PlacementConfig, freq_hz: float, distance_m: float) -> float | None:
    if not cfg.link_budget:
        return None
    return link_budget_margin_db(
        distance_m, freq_hz,
        tx_w=cfg.tx_w, dish_m=cfg.dish_m,
        rate_bps=cfg.rate_mbps * 1e6, ebno_required_db=cfg.ebno_required_db,
    )


def candidate_pairs(nodes: list[Candidate], max_range_m: float) -> list[tuple[int, int]]:
    """All pairs within range, found with a coarse grid hash (no scipy)."""
    cell = max_range_m
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, node in enumerate(nodes):
        grid[(int(node.x // cell), int(node.y // cell))].append(idx)

    pairs: list[tuple[int, int]] = []
    for idx, node in enumerate(nodes):
        gx, gy = int(node.x // cell), int(node.y // cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for jdx in grid.get((gx + dx, gy + dy), []):
                    if jdx <= idx:
                        continue
                    other = nodes[jdx]
                    if math.hypot(node.x - other.x, node.y - other.y) <= max_range_m:
                        pairs.append((idx, jdx))
    return pairs


def edge_score(result, a: Candidate, b: Candidate, cfg: PlacementConfig, edge_w: dict[str, float]) -> Edge | None:
    if result.blocked:
        return None
    margin = 0.5 * float(np.clip(result.min_fresnel_ratio / 2.0, 0.0, 1.0)) + 0.5 * float(
        np.clip(result.min_clearance_m / 150.0, 0.0, 1.0)
    )
    dist = float(np.clip(math.sqrt(result.distance_m / (cfg.max_range_km * 1000.0)), 0.0, 1.0))
    quality = 0.5 * (a.point_score + b.point_score)
    score = edge_w["margin"] * margin + edge_w["dist"] * dist + edge_w["quality"] * quality
    return Edge(
        i=-1, j=-1, distance_m=float(result.distance_m),
        min_clearance_m=float(result.min_clearance_m),
        min_fresnel_ratio=float(result.min_fresnel_ratio),
        margin_score=margin, dist_score=dist, quality_score=quality, score=float(score),
    )


def build_graph(
    nodes: list[Candidate],
    sampler: TerrainSampler,
    cfg: PlacementConfig,
) -> tuple[list[Edge], dict]:
    edge_w = _norm_weights({"margin": cfg.w_margin, "dist": cfg.w_dist, "quality": cfg.w_quality})
    freq_hz = cfg.freq_ghz * 1e9
    pairs = candidate_pairs(nodes, cfg.max_range_km * 1000.0)
    stats = {"pairs_in_range": len(pairs), "tier1_clear": 0, "tier2_checked": 0, "tier2_confirmed": 0}

    xyz = {c.cid: (c.x, c.y, c.z) for c in nodes}
    coarse: list[tuple[float, int, int]] = []
    for pos, (i, j) in enumerate(pairs):
        a, b = nodes[i], nodes[j]
        result = link_clearance(
            xyz[a.cid], xyz[b.cid], sampler,
            mast_a_m=cfg.mast_m, mast_b_m=cfg.mast_m, freq_hz=freq_hz,
            step_m=cfg.step_coarse_m, fine=False, fresnel_frac=cfg.fresnel_frac,
        )
        edge = edge_score(result, a, b, cfg, edge_w)
        if edge is not None:
            margin_db = _budget_margin(cfg, freq_hz, result.distance_m)
            if margin_db is not None and margin_db < 0.0:
                stats["tier1_budget_rejected"] = stats.get("tier1_budget_rejected", 0) + 1
                continue
            edge.link_margin_db = margin_db
            edge.i, edge.j = i, j
            coarse.append((edge.score, i, j))
            stats["tier1_clear"] += 1
        if (pos + 1) % 5000 == 0:
            print(f"    tier1 {pos+1:,}/{len(pairs):,} pairs, {stats['tier1_clear']:,} clear")
    stats["tier1_clear"] = len(coarse)

    coarse.sort(reverse=True)
    confirmed: list[Edge] = []
    for _score, i, j in coarse[: cfg.tier2_cap]:
        a, b = nodes[i], nodes[j]
        result = link_clearance(
            xyz[a.cid], xyz[b.cid], sampler,
            mast_a_m=cfg.mast_m, mast_b_m=cfg.mast_m, freq_hz=freq_hz,
            step_m=cfg.step_fine_m, fine=True, fresnel_frac=cfg.fresnel_frac,
        )
        stats["tier2_checked"] += 1
        if result.blocked or not result.fresnel_ok:
            stats.setdefault("tier2_rejected", 0)
            stats["tier2_rejected"] += 1
            continue
        margin_db = _budget_margin(cfg, freq_hz, result.distance_m)
        if margin_db is not None and margin_db < 0.0:
            stats["tier2_budget_rejected"] = stats.get("tier2_budget_rejected", 0) + 1
            continue
        edge = edge_score(result, a, b, cfg, edge_w)
        assert edge is not None
        edge.link_margin_db = margin_db
        edge.i, edge.j = i, j
        confirmed.append(edge)
    stats["tier2_confirmed"] = len(confirmed)
    stats["tier2_rejected"] = stats.get("tier2_rejected", 0)
    return confirmed, stats


# ---------------------------------------------------------------------- selection
def _adjacency(nodes: list[Candidate], edges: list[Edge]) -> dict[int, list[tuple[int, Edge]]]:
    adj: dict[int, list[tuple[int, Edge]]] = defaultdict(list)
    for edge in edges:
        adj[edge.i].append((edge.j, edge))
        adj[edge.j].append((edge.i, edge))
    return adj


def connected_components(adj: dict, n: int) -> list[list[int]]:
    seen: set[int] = set()
    comps: list[list[int]] = []
    for start in range(n):
        if start in seen or start not in adj:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            node = stack.pop()
            comp.append(node)
            for nxt, _e in adj.get(node, []):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(comp)
    return comps.sort(key=len, reverse=True) or comps


def select_stations(
    nodes: list[Candidate], edges: list[Edge], cfg: PlacementConfig
) -> tuple[list[int], list[Edge], dict, list[dict]]:
    """Prim-style greedy backbone with a coverage-novelty bonus.

    Returns ``(selected, backbone, coverage, provenance)``. ``provenance`` has
    one record per selected station, in selection order, explaining *inside
    the program* why that candidate was chosen: segment-start hubs record
    their hub score; frontier picks record the winning edge, its adjusted
    score, the novelty fraction that discounted it, and how many candidates
    became covered by adding it.
    """
    adj = _adjacency(nodes, edges)
    comps = connected_components(adj, len(nodes))

    def hub_key(idx: int) -> float:
        degree = len(adj.get(idx, []))
        return nodes[idx].point_score * (1.0 + 0.25 * math.log1p(degree))

    selected: list[int] = []
    backbone: list[Edge] = []
    provenance: list[dict] = []
    covered: set[int] = set()
    segments = 0
    remaining_comps = [c for c in comps if c]

    while len(selected) < cfg.stations and remaining_comps:
        comp = remaining_comps[0]
        start = max(comp, key=hub_key)
        segments += 1
        covered_before = len(covered)
        selected.append(start)
        covered.add(start)
        covered.update(nxt for nxt, _e in adj.get(start, []))
        provenance.append(
            {
                "order": len(selected),
                "kind": "segment_start",
                "segment": segments,
                "candidate_id": int(nodes[start].cid),
                "site_key": nodes[start].site_key,
                "hub_score": round(float(hub_key(start)), 4),
                "point_score": round(float(nodes[start].point_score), 4),
                "confirmed_degree": int(len(adj.get(start, []))),
                "covered_before": covered_before,
                "covered_after": len(covered),
                "newly_covered": len(covered) - covered_before,
                "via": None,
            }
        )
        in_segment = {start}

        while len(selected) < cfg.stations:
            best: tuple[float, Edge, int, float, int] | None = None
            for node in in_segment:
                for nxt, edge in adj.get(node, []):
                    if nxt in in_segment:
                        continue
                    neighbours = [n for n, _e in adj.get(nxt, [])] or [nxt]
                    novelty = sum(1 for n in neighbours if n not in covered) / len(neighbours)
                    adjusted = edge.score * (0.4 + 0.6 * novelty)
                    if best is None or adjusted > best[0]:
                        best = (adjusted, edge, nxt, float(novelty), int(node))
            if best is None:
                break
            adjusted, edge, nxt, novelty, from_node = best
            covered_before = len(covered)
            selected.append(nxt)
            in_segment.add(nxt)
            backbone.append(edge)
            covered.add(nxt)
            covered.update(n for n, _e in adj.get(nxt, []))
            provenance.append(
                {
                    "order": len(selected),
                    "kind": "frontier_link",
                    "segment": segments,
                    "candidate_id": int(nodes[nxt].cid),
                    "site_key": nodes[nxt].site_key,
                    "point_score": round(float(nodes[nxt].point_score), 4),
                    "confirmed_degree": int(len(adj.get(nxt, []))),
                    "covered_before": covered_before,
                    "covered_after": len(covered),
                    "newly_covered": len(covered) - covered_before,
                    "via": {
                        "from_candidate_id": int(nodes[from_node].cid),
                        "from_site_key": nodes[from_node].site_key,
                        "edge_score": round(float(edge.score), 4),
                        "adjusted_score": round(float(adjusted), 4),
                        "novelty_fraction": round(float(novelty), 4),
                        "distance_km": round(float(edge.distance_m) / 1000.0, 2),
                        "min_clearance_m": round(float(edge.min_clearance_m), 1),
                        "min_fresnel_ratio": round(float(edge.min_fresnel_ratio), 3),
                    },
                }
            )

        remaining_comps = [
            [n for n in c if n not in covered] for c in remaining_comps[1:]
        ]
        remaining_comps = [c for c in remaining_comps if c]
        remaining_comps.sort(key=len, reverse=True)

    coverage = {
        "covered_candidates": len(covered),
        "candidate_count": len(nodes),
        "coverage_fraction": round(len(covered) / max(1, len(nodes)), 4),
        "stations": len(selected),
        "segments": segments,
        "component_sizes": [len(c) for c in comps],
        "sites_represented": sorted({nodes[i].site_key for i in selected}),
        "sites_covered": sorted({nodes[i].site_key for i in covered if i < len(nodes)}),
    }
    return selected, backbone, coverage, provenance


# --------------------------------------------------------------------------- build
def build_placement(cfg: PlacementConfig | None = None) -> dict:
    cfg = cfg or PlacementConfig()
    from sites import MASTER_PATH, SITE_DIR

    registry = SiteRegistry.from_directory(
        cfg.site_dir or SITE_DIR, cfg.master_dem or MASTER_PATH
    )
    sampler = TerrainSampler(registry, master_path=cfg.master_dem or MASTER_PATH)
    areas_index = load_areas_index(Path(cfg.areas_index_path))

    print("sampling candidates from eligible blobs ...")
    raw = generate_candidates(registry, sampler, areas_index, cfg)
    nodes = thin_candidates(raw, cfg)
    print(f"  {len(raw):,} sampled -> {len(nodes):,} thinned (spacing {cfg.min_spacing_km:g} km)")
    if len(nodes) < 2:
        raise RuntimeError("fewer than 2 candidates survived thinning; relax spacing/sampling")

    print("tier-1 LOS screening (master DEM) ...")
    edges, stats = build_graph(nodes, sampler, cfg)
    print(
        f"  pairs={stats['pairs_in_range']:,} tier1_clear={stats['tier1_clear']:,} "
        f"tier2_checked={stats['tier2_checked']:,} confirmed={stats['tier2_confirmed']:,}"
    )
    if not edges:
        raise RuntimeError("no Fresnel-confirmed links found; raise masts, lower freq, or relax range")

    print("selecting station backbone ...")
    selected, backbone, coverage, provenance = select_stations(nodes, edges, cfg)
    selection_by_cid = {int(p["candidate_id"]): p for p in provenance}

    stations = []
    for rank, idx in enumerate(selected, start=1):
        node = nodes[idx]
        links = []
        for edge in backbone:
            if idx in (edge.i, edge.j):
                other = nodes[edge.j if edge.i == idx else edge.i]
                links.append(
                    {
                        "to_station_candidate": other.cid,
                        "to_site": other.site_key,
                        "distance_km": round(edge.distance_m / 1000.0, 2),
                        "min_clearance_m": round(edge.min_clearance_m, 1),
                        "min_fresnel_ratio": round(edge.min_fresnel_ratio, 3),
                        "edge_score": round(edge.score, 4),
                    }
                )
        degree = sum(1 for e in edges if idx in (e.i, e.j))
        stations.append(
            {
                "rank": rank,
                "candidate_id": node.cid,
                "site_id": node.site_id,
                "site_key": node.site_key,
                "blob_id": node.blob_id,
                "blob_area_km2": node.blob_area_km2,
                "x": round(node.x, 1), "y": round(node.y, 1), "z": round(node.z, 2),
                "lon": round(node.lon, 5), "lat": round(node.lat, 5),
                "slope_deg": round(node.slope_deg, 2),
                "toterr_m": None if node.toterr_m is None else round(node.toterr_m, 3),
                "point_score": round(node.point_score, 4),
                "score_parts": node.score_parts,
                "selection": selection_by_cid.get(int(node.cid)),
                "confirmed_degree": degree,
                "backbone_links": links,
            }
        )

    totals = {
        "candidates_sampled": len(raw),
        "candidates_thinned": len(nodes),
        **stats,
        "backbone_links": len(backbone),
        "total_backbone_km": round(sum(e.distance_m for e in backbone) / 1000.0, 2),
    }
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "weights": {
            "point": _norm_weights(
                {"slope": cfg.w_slope, "uncert": cfg.w_uncert, "elev": cfg.w_elev, "blob": cfg.w_blob}
            ),
            "edge": _norm_weights(
                {"margin": cfg.w_margin, "dist": cfg.w_dist, "quality": cfg.w_quality}
            ),
        },
        "totals": totals,
        "coverage": coverage,
        "stations": stations,
        "selection_provenance": provenance,
        "backbone": [e.to_dict() for e in backbone],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLACEMENT_PATH.write_text(json.dumps(result, indent=2))
    with EDGES_PATH.open("w", encoding="utf-8") as fh:
        for edge in sorted(edges, key=lambda e: e.score, reverse=True):
            fh.write(json.dumps(edge.to_dict()) + "\n")
    with CANDIDATES_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["cid", "x", "y", "z", "lon", "lat", "site_id", "site_key", "blob_id",
             "blob_area_km2", "slope_deg", "toterr_m", "point_score"]
        )
        for node in nodes:
            writer.writerow(
                [node.cid, round(node.x, 1), round(node.y, 1), round(node.z, 2),
                 round(node.lon, 5), round(node.lat, 5), node.site_id, node.site_key,
                 node.blob_id, round(node.blob_area_km2, 3), round(node.slope_deg, 2),
                 "" if node.toterr_m is None else round(node.toterr_m, 3),
                 round(node.point_score, 4)]
            )

    print(f"\nwrote {PLACEMENT_PATH}\nwrote {EDGES_PATH}\nwrote {CANDIDATES_PATH}")
    print(f"stations={len(stations)} coverage={coverage['coverage_fraction']:.1%} "
          f"of {len(nodes)} candidates, segments={coverage['segments']}")
    for station in stations:
        print(f"  ANT-{station['rank']} {station['site_key']:<9} "
              f"({station['x']/1000:7.1f}, {station['y']/1000:7.1f}) km  "
              f"z={station['z']:7.1f} m  score={station['point_score']:.3f}  "
              f"links={len(station['backbone_links'])}")
    return result


def stations_markdown(placement: dict) -> str:
    """README-ready station table generated from ``placement.json``.

    This is the single source of the station table in ``README.md``: run
    ``python place.py --markdown`` and paste its output, instead of typing
    coordinates by hand.
    """
    site_names = {
        p.key: p.name for p in SiteRegistry.from_directory().patches
    }
    lines = [
        "| Station | Site | lon / lat | z (m) | Score | Confirmed links | Why picked |",
        "|---|---|---|---|---|---|---|",
    ]
    for station in placement.get("stations", []):
        sel = station.get("selection") or {}
        if sel.get("kind") == "segment_start":
            why = f"segment hub (hub score {sel.get('hub_score')})"
        elif sel.get("kind") == "frontier_link":
            via = sel.get("via") or {}
            why = (
                f"best frontier link: candidate {via.get('from_candidate_id')} "
                f"({via.get('from_site_key')}), adjusted {via.get('adjusted_score')}"
            )
        else:
            why = "—"
        name = site_names.get(station["site_key"], station["site_key"])
        lines.append(
            f"| ANT-{station['rank']} | {station['site_key']} {name} | "
            f"{station['lon']:.2f}° / {station['lat']:.2f}° | {station['z']:.0f} | "
            f"{station['point_score']:.3f} | {station['confirmed_degree']} | {why} |"
        )
    return "\n".join(lines)


def explain_placement(path: str | Path = PLACEMENT_PATH) -> None:
    """Print, from stored program output alone, how each station was chosen.

    Cross-checks every station against ``candidates.csv`` (the thinned
    candidate set the selection ran over) so the trace is verifiable without
    recomputing LOS.
    """
    placement = load_placement(path)
    candidates: dict[int, dict] = {}
    if CANDIDATES_PATH.exists():
        with CANDIDATES_PATH.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                candidates[int(row["cid"])] = row

    print("How the stations in placement.json were determined (place.py):")
    print("  areas.py blobs -> sampled candidates -> thinned candidates")
    print("  -> tier-1/tier-2 LOS+Fresnel graph -> select_stations() greedy backbone\n")

    total_candidates = placement.get("coverage", {}).get("candidate_count", "?")
    for station in placement.get("stations", []):
        sel = station.get("selection") or {}
        parts = station.get("score_parts", {})
        print(f"ANT-{station['rank']}  {station['site_key']} blob#{station['blob_id']}  "
              f"candidate {station['candidate_id']}  "
              f"({station['x']/1000:.1f}, {station['y']/1000:.1f}) km  z={station['z']:.0f} m")
        print(f"  point score {station['point_score']:.3f} "
              f"(slope {parts.get('slope')}, uncert {parts.get('uncert')}, "
              f"elev {parts.get('elev')}, blob {parts.get('blob')}); "
              f"slope {station['slope_deg']:.1f} deg, confirmed degree {station['confirmed_degree']}")
        if sel.get("kind") == "segment_start":
            print(f"  WHY: highest hub score {sel.get('hub_score')} in its graph component "
                  f"(point score x degree bonus) — seeds segment {sel.get('segment')}")
        elif sel.get("kind") == "frontier_link":
            via = sel.get("via") or {}
            print(f"  WHY: best adjusted frontier link from candidate "
                  f"{via.get('from_candidate_id')} ({via.get('from_site_key')}): "
                  f"edge {via.get('edge_score')} x novelty bonus "
                  f"(novelty {via.get('novelty_fraction')}) = {via.get('adjusted_score')}; "
                  f"{via.get('distance_km')} km, min clearance {via.get('min_clearance_m')} m, "
                  f"Fresnel ratio {via.get('min_fresnel_ratio')}")
        else:
            print("  WHY: (no selection record — regenerate with current place.py)")
        print(f"  coverage: {sel.get('covered_before')} -> {sel.get('covered_after')} "
              f"of {total_candidates} candidates (+{sel.get('newly_covered')} newly covered)")

        row = candidates.get(int(station["candidate_id"]))
        if row is not None:
            match = (
                row["site_key"] == station["site_key"]
                and abs(float(row["x"]) - station["x"]) < 0.2
                and abs(float(row["y"]) - station["y"]) < 0.2
            )
            print(f"  candidates.csv cross-check: {'MATCH' if match else 'MISMATCH'}")
        print()


def load_placement(path: str | Path = PLACEMENT_PATH) -> dict:
    return json.loads(Path(path).read_text())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stations", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freq-ghz", type=float, default=8.4)
    ap.add_argument("--mast", type=float, default=10.0)
    ap.add_argument("--top-blobs", type=int, default=6)
    ap.add_argument("--per-blob", type=int, default=30)
    ap.add_argument("--min-spacing-km", type=float, default=3.0)
    ap.add_argument("--max-candidates", type=int, default=600)
    ap.add_argument("--max-range-km", type=float, default=200.0)
    ap.add_argument("--step-coarse", type=float, default=250.0)
    ap.add_argument("--step-fine", type=float, default=25.0)
    ap.add_argument("--tier2-cap", type=int, default=4000)
    ap.add_argument("--w-slope", type=float, default=0.35)
    ap.add_argument("--w-uncert", type=float, default=0.15)
    ap.add_argument("--w-elev", type=float, default=0.30)
    ap.add_argument("--w-blob", type=float, default=0.20)
    ap.add_argument("--w-margin", type=float, default=0.50)
    ap.add_argument("--w-dist", type=float, default=0.20)
    ap.add_argument("--w-quality", type=float, default=0.30)
    ap.add_argument("--link-budget", action="store_true",
                    help="also require the RF link budget to close (dish/tx/rate below)")
    ap.add_argument("--dish-m", type=float, default=0.5)
    ap.add_argument("--tx-w", type=float, default=10.0)
    ap.add_argument("--rate-mbps", type=float, default=1.0)
    ap.add_argument("--areas-index", type=str, default="data/derived/areas_index.json",
                    help="eligible-chunk index to sample (areas.py --index output)")
    ap.add_argument("--site-dir", type=str, default=None,
                    help="alternative 5 m tile directory (default: data/lola_5mpp)")
    ap.add_argument("--master-dem", type=str, default=None,
                    help="alternative master DEM GeoTIFF (default: project master)")
    ap.add_argument("--explain", action="store_true",
                    help="print how each station in placement.json was chosen (no recompute)")
    ap.add_argument("--markdown", action="store_true",
                    help="print the README station table generated from placement.json")
    args = ap.parse_args(argv)

    if args.explain:
        explain_placement()
        return
    if args.markdown:
        print(stations_markdown(load_placement()))
        return

    cfg = PlacementConfig(
        seed=args.seed, stations=args.stations, freq_ghz=args.freq_ghz, mast_m=args.mast,
        areas_index_path=args.areas_index, site_dir=args.site_dir, master_dem=args.master_dem,
        top_blobs_per_site=args.top_blobs, samples_per_blob=args.per_blob,
        min_spacing_km=args.min_spacing_km, max_candidates=args.max_candidates,
        max_range_km=args.max_range_km, step_coarse_m=args.step_coarse,
        step_fine_m=args.step_fine, tier2_cap=args.tier2_cap,
        w_slope=args.w_slope, w_uncert=args.w_uncert, w_elev=args.w_elev, w_blob=args.w_blob,
        w_margin=args.w_margin, w_dist=args.w_dist, w_quality=args.w_quality,
        link_budget=args.link_budget, dish_m=args.dish_m, tx_w=args.tx_w,
        rate_mbps=args.rate_mbps,
    )
    build_placement(cfg)


if __name__ == "__main__":
    main()
