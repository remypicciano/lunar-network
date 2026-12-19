"""High-resolution eligibility restricted to NASA's identified 5 m regions.

NASA's 5 m tiles are already the places judged worth landing on, so they are the
sensible search space for a surface network. This module turns them into a
dataset of candidate antenna sites on the native 5 m grid, using the published
``*_slp.tif`` (slope, degrees), ``*_surf.tif`` (height) and ``*_toterr.tif``
(height uncertainty) products.

Use :func:`build_candidate_dataset` to export a combined point set that later
LOS/link analysis can sample directly, instead of scanning the whole pole.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer

from sites import MASTER_PATH, SITE_DIR, SitePatch, SiteRegistry

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "derived"
CANDIDATES_PATH = OUT_DIR / "eligible_sites.npz"
META_PATH = OUT_DIR / "eligible_sites_meta.json"

GEODETIC = CRS.from_proj4("+proj=longlat +R=1737400 +no_defs +type=crs")


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(1).astype(np.float32)


def site_pixel_coords(patch: SitePatch, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Projected x, y at native pixel centres for integer row/col arrays."""
    tr = patch.transform
    c = cols.astype(np.float64) + 0.5
    r = rows.astype(np.float64) + 0.5
    x = tr.c + c * tr.a + r * tr.b
    y = tr.f + c * tr.d + r * tr.e
    return x, y


def site_eligible(
    patch: SitePatch,
    slope_threshold: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean eligibility mask at native 5 m resolution + slope array."""
    surf = _read(patch.products["surf"])
    slope = _read(patch.products["slp"])
    valid = np.isfinite(surf) & np.isfinite(slope)
    eligible = valid & (slope <= slope_threshold)
    return eligible, slope


def site_candidates(
    patch: SitePatch,
    *,
    slope_threshold: float = 20.0,
    spacing_m: float = 50.0,
    eligible_only: bool = True,
) -> dict[str, np.ndarray]:
    """Extract candidate points from one 5 m tile.

    ``spacing_m`` is the sampling stride on the ground (5 m = every pixel).
    """
    surf = _read(patch.products["surf"])
    slope = _read(patch.products["slp"])
    valid = np.isfinite(surf) & np.isfinite(slope)
    mask = valid & (slope <= slope_threshold) if eligible_only else valid

    if "toterr" in patch.products:
        toterr = _read(patch.products["toterr"])
    else:
        toterr = np.full(surf.shape, np.nan, dtype=np.float32)

    stride = max(1, int(round(spacing_m / patch.res[0])))
    rows, cols = np.nonzero(mask[::stride, ::stride])
    rows = rows * stride
    cols = cols * stride
    if rows.size == 0:
        empty = np.empty(0)
        return {"x": empty, "y": empty, "z": empty, "lon": empty, "lat": empty,
                "slope": empty, "toterr": empty, "site_id": np.empty(0, dtype=np.uint8)}

    x, y = site_pixel_coords(patch, rows, cols)
    z = surf[rows, cols].astype(np.float64)

    to_geo = Transformer.from_crs(patch.crs, GEODETIC, always_xy=True)
    lon, lat = to_geo.transform(x, y)

    return {
        "x": np.asarray(x, dtype=np.float64),
        "y": np.asarray(y, dtype=np.float64),
        "z": z,
        "lon": np.asarray(lon, dtype=np.float32),
        "lat": np.asarray(lat, dtype=np.float32),
        "slope": slope[rows, cols].astype(np.float32),
        "toterr": np.asarray(toterr[rows, cols], dtype=np.float32),
        "site_id": np.full(rows.size, patch.site_id, dtype=np.uint8),
    }


def build_candidate_dataset(
    *,
    registry: SiteRegistry | None = None,
    spacing_m: float = 50.0,
    slope_threshold: float = 20.0,
    eligible_only: bool = True,
    out_path: str | Path = CANDIDATES_PATH,
) -> dict:
    registry = registry or SiteRegistry.from_directory()
    keys = ("x", "y", "z", "lon", "lat", "slope", "toterr", "site_id")
    parts: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    per_site: dict[str, int] = {}

    for patch in registry.patches:
        c = site_candidates(
            patch,
            slope_threshold=slope_threshold,
            spacing_m=spacing_m,
            eligible_only=eligible_only,
        )
        for k in keys:
            parts[k].append(c[k])
        per_site[patch.key] = int(c["x"].size)
        print(f"  {patch.key:<9} {c['x'].size:>8,} candidates")

    combined = {k: np.concatenate(v) if v else np.empty(0) for k, v in parts.items()}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **combined)

    meta = {
        "points": int(combined["x"].size),
        "spacing_m": spacing_m,
        "slope_threshold_deg": slope_threshold,
        "eligible_only": eligible_only,
        "per_site": per_site,
        "dataset": str(out_path),
        "master_dem": str(MASTER_PATH),
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {out_path}  ({combined['x'].size:,} points)")
    print(f"wrote {META_PATH}")
    return meta


def load_candidates(path: str | Path = CANDIDATES_PATH) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spacing", type=float, default=50.0, help="ground spacing in metres (5 = every 5 m pixel)")
    ap.add_argument("--slope", type=float, default=20.0, help="max slope in degrees")
    ap.add_argument("--all", action="store_true", help="keep ineligible points too")
    ap.add_argument("--out", type=Path, default=CANDIDATES_PATH)
    args = ap.parse_args(argv)
    build_candidate_dataset(
        spacing_m=args.spacing,
        slope_threshold=args.slope,
        eligible_only=not args.all,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
