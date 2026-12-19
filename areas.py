"""Eligible 5 m areas inside NASA's vetted south-pole regions.

NASA's ``*_slp.tif`` product already carries the slope that the PGDA site
selection used, so the eligibility pass starts from that published slope rather
than recomputing it. A pixel is eligible when its surface and slope are valid
and its slope is at or below the threshold (20 degrees by default).

The result is stored as **areas**, not points:

``data/derived/areas_5m/<Site>_blobs.tif``
    ``uint32`` raster on the native 5 m tile grid. ``0`` means "not part of an
    eligible area"; a positive value is a blob id, with ``1`` the largest blob
    in that site. Isolated specks below ``--min-area-km2`` are removed.

``data/derived/areas_index.json``
    Per-site and per-blob metadata (area, centroid, bounding box, mean slope,
    mean height uncertainty and mean elevation).

``data/derived/eligible_areas_80m.tif``
    ``uint8`` site-id raster on the master 80 m grid for display. A master pixel
    is marked when its centre falls inside an eligible 5 m blob. This is a
    rendering summary only; the 5 m rasters remain authoritative.

Changing parameters or dataset
------------------------------
The stored files above are the *default* parameterisation (slope ≤ 20°,
min blob 0.01 km²). Any other parameterisation is a separate, side-by-side
variant — point ``--out-dir/--index/--master-out`` elsewhere and the default
files are untouched::

    python areas.py --slope 10 --min-area-km2 0.05 \
        --out-dir data/derived/areas_slope10 \
        --index data/derived/areas_slope10_index.json \
        --master-out data/derived/eligible_slope10_80m.tif

Programmatic access (e.g. in a notebook or a new test script)::

    from areas import list_blobs, blob_mask, sample_in_blob, load_areas_index

    blobs = list_blobs()                                  # all chunks, largest first
    blobs = list_blobs(min_area_km2=10.0)                 # filtered, any index:
    blobs = list_blobs(load_areas_index("..._index.json"), site_key="Site23")
    mask = blob_mask("Site23", 1)                         # bool raster for one chunk
    pts = sample_in_blob("Site23", 1, n=100, seed=42)     # x/y/z/lon/lat/slope/toterr

Downstream consumers accept the same index: ``python place.py
--areas-index <index.json>`` and ``python rendering.py --areas
--areas-index <index.json>``. A different *source* dataset works through
``SiteRegistry.from_directory(directory, master_path)`` +
``build_areas(registry=...)`` and ``place.py --site-dir ... --master-dem ...``.

Run ``python areas.py`` to rebuild every site, or ``python pipeline.py`` to
rebuild the whole derived-data chain in order.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.features import rasterize, shapes
from rasterio.windows import transform as window_transform

from overlay import master_window
from sites import MASTER_PATH, SitePatch, SiteRegistry

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "derived"
AREAS_DIR = OUT_DIR / "areas_5m"
INDEX_PATH = OUT_DIR / "areas_index.json"
MASTER_AREAS_PATH = OUT_DIR / "eligible_areas_80m.tif"

DEFAULT_SLOPE_DEG = 20.0
DEFAULT_MIN_AREA_KM2 = 0.01


# --------------------------------------------------------------------- helpers
def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(1).astype(np.float32)


def _ring_stats(ring: list[list[float]]) -> tuple[float, float, float]:
    """Unsigned ring area (m²) and centroid (x, y) using the shoelace formula."""
    pts = np.asarray(ring, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    signed_area = 0.5 * float(cross.sum())
    if signed_area == 0.0:
        return 0.0, float(x.mean()), float(y.mean())
    cx = float(((x + x_next) * cross).sum() / (6.0 * signed_area))
    cy = float(((y + y_next) * cross).sum() / (6.0 * signed_area))
    return abs(signed_area), cx, cy


def _label_sums(labels: np.ndarray, values: np.ndarray, n_labels: int) -> np.ndarray:
    """Sum ``values`` per label in row chunks to bound temporary memory."""
    out = np.zeros(n_labels + 1, dtype=np.float64)
    rows = labels.shape[0]
    step = max(1, 4_000_000 // max(1, labels.shape[1]))
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        out += np.bincount(
            labels[r0:r1].ravel(),
            weights=values[r0:r1].ravel(),
            minlength=n_labels + 1,
        )
    return out


def _remap_labels(labels: np.ndarray, remap: np.ndarray) -> None:
    """Apply a lookup table in place, in row chunks."""
    for r0 in range(0, labels.shape[0], 512):
        r1 = min(r0 + 512, labels.shape[0])
        labels[r0:r1] = remap[labels[r0:r1]]


# ----------------------------------------------------------------------- build
def analyze_site(
    patch: SitePatch,
    *,
    slope_threshold: float = DEFAULT_SLOPE_DEG,
    min_area_km2: float = DEFAULT_MIN_AREA_KM2,
    include_slope_uncertainty: bool = False,
    max_toterr: float | None = None,
    write_raster: bool = True,
    out_dir: Path = AREAS_DIR,
) -> tuple[dict, list[dict]]:
    """Filter one 5 m tile into eligible blobs.

    Returns ``(site_metadata, kept_geometries)``. The geometries are returned so
    the caller can rasterise the same areas onto the master 80 m grid.
    """
    surf = _read(patch.products["surf"])
    slope = _read(patch.products["slp"])
    valid = np.isfinite(surf) & np.isfinite(slope)
    mask = valid & (slope <= slope_threshold)

    if include_slope_uncertainty:
        if "slperr" not in patch.products:
            raise FileNotFoundError(f"{patch.key}: missing *_slperr.tif required by --conservative")
        slope_err = _read(patch.products["slperr"])
        mask &= np.isfinite(slope_err) & ((slope + slope_err) <= slope_threshold)
        del slope_err

    if max_toterr is not None:
        if "toterr" not in patch.products:
            raise FileNotFoundError(f"{patch.key}: *_toterr.tif is required by --max-toterr")
        toterr_filter = _read(patch.products["toterr"])
        mask &= np.isfinite(toterr_filter) & (toterr_filter <= max_toterr)
        del toterr_filter

    pixel_area_m2 = float(patch.res[0] * patch.res[1])
    valid_area_km2 = float(valid.sum()) * pixel_area_m2 / 1e6
    raw_eligible_area_km2 = float(mask.sum()) * pixel_area_m2 / 1e6

    # Polygonise the eligible mask. Only components whose outer ring is at
    # least half the minimum area are carried forward, which keeps memory bounded
    # while still letting the exact pixel count make the final cut.
    min_area_m2 = max(0.0, float(min_area_km2)) * 1e6
    candidates: list[dict] = []
    for geom, _value in shapes(
        mask.astype(np.uint8),
        mask=mask,
        connectivity=8,
        transform=patch.transform,
    ):
        rings = geom["coordinates"]
        if not rings:
            continue
        area_m2, cx, cy = _ring_stats(rings[0])
        if area_m2 < 0.5 * min_area_m2:
            continue
        xs = [pt[0] for pt in rings[0]]
        ys = [pt[1] for pt in rings[0]]
        candidates.append(
            {
                "geometry": geom,
                "ring_area_m2": area_m2,
                "centroid_x": cx,
                "centroid_y": cy,
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
            }
        )

    if not candidates:
        site_meta = _site_meta(
            patch,
            valid_area_km2=valid_area_km2,
            raw_eligible_area_km2=raw_eligible_area_km2,
            eligible_area_km2=0.0,
            blob_count=0,
            blobs=[],
            raster=None,
        )
        return site_meta, []

    # Rasterise every candidate so the exact pixel-count filter can run.
    labels = rasterize(
        [(c["geometry"], i) for i, c in enumerate(candidates, start=1)],
        out_shape=(patch.height, patch.width),
        transform=patch.transform,
        fill=0,
        dtype=np.uint32,
        all_touched=False,
    )
    counts = np.bincount(labels.ravel(), minlength=len(candidates) + 1)
    keep_ids = [
        i
        for i in range(1, len(candidates) + 1)
        if counts[i] * pixel_area_m2 >= min_area_m2
    ]
    # Largest first, so blob 1 is always the dominant area in the site.
    keep_ids.sort(key=lambda i: int(counts[i]), reverse=True)

    remap = np.zeros(len(candidates) + 1, dtype=np.uint32)
    for new_id, old_id in enumerate(keep_ids, start=1):
        remap[old_id] = new_id
    _remap_labels(labels, remap)

    n_blobs = len(keep_ids)
    kept_geoms = [candidates[old_id - 1]["geometry"] for old_id in keep_ids]
    blob_counts = np.bincount(labels.ravel(), minlength=n_blobs + 1)
    kept_area_m2 = blob_counts[1:]
    slope_sum = _label_sums(labels, slope, n_blobs)
    elev_sum = _label_sums(labels, surf, n_blobs)

    mean_toterr = np.full(n_blobs + 1, np.nan)
    if "toterr" in patch.products:
        toterr = _read(patch.products["toterr"])
        toterr_sum = _label_sums(labels, toterr, n_blobs)
        mean_toterr[1:] = toterr_sum[1:] / np.maximum(1, blob_counts[1:])
        del toterr

    slope_counts = np.maximum(1, blob_counts)
    blobs = []
    for new_id, old_id in enumerate(keep_ids, start=1):
        cand = candidates[old_id - 1]
        blobs.append(
            {
                "blob_id": new_id,
                "area_km2": round(float(kept_area_m2[new_id - 1]) * pixel_area_m2 / 1e6, 6),
                "centroid_x": round(cand["centroid_x"], 2),
                "centroid_y": round(cand["centroid_y"], 2),
                "bbox": [round(float(v), 2) for v in cand["bbox"]],
                "mean_slope_deg": round(float(slope_sum[new_id] / slope_counts[new_id]), 4),
                "mean_toterr_m": (
                    None
                    if not np.isfinite(mean_toterr[new_id])
                    else round(float(mean_toterr[new_id]), 4)
                ),
                "mean_elev_m": round(float(elev_sum[new_id] / slope_counts[new_id]), 3),
            }
        )

    raster_path: Path | None = None
    if write_raster:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        raster_path = out_dir / f"{patch.key}_blobs.tif"
        profile = {
            "driver": "GTiff",
            "height": patch.height,
            "width": patch.width,
            "count": 1,
            "dtype": "uint32",
            "crs": patch.crs,
            "transform": patch.transform,
            "nodata": 0,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "compress": "deflate",
            "predictor": 2,
            "bigtiff": "IF_SAFER",
        }
        with rasterio.open(raster_path, "w", **profile) as dst:
            dst.write(labels, 1)
            dst.set_band_description(1, "eligible blob id (0=not eligible)")
            dst.update_tags(
                source=str(patch.products["slp"]),
                slope_threshold_deg=str(slope_threshold),
                min_area_km2=str(min_area_km2),
                include_slope_uncertainty=str(include_slope_uncertainty),
                max_toterr_m=str(max_toterr),
                blob_count=str(n_blobs),
                eligible_area_km2=str(round(float(kept_area_m2.sum()) * pixel_area_m2 / 1e6, 6)),
            )

    site_meta = _site_meta(
        patch,
        valid_area_km2=valid_area_km2,
        raw_eligible_area_km2=raw_eligible_area_km2,
        eligible_area_km2=float(kept_area_m2.sum()) * pixel_area_m2 / 1e6,
        blob_count=n_blobs,
        blobs=blobs,
        raster=raster_path,
    )
    return site_meta, kept_geoms


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _site_meta(
    patch: SitePatch,
    *,
    valid_area_km2: float,
    raw_eligible_area_km2: float,
    eligible_area_km2: float,
    blob_count: int,
    blobs: list[dict],
    raster: Path | None,
) -> dict:
    return {
        "site_id": int(patch.site_id),
        "key": patch.key,
        "name": patch.name,
        "raster": None if raster is None else _relative(raster),
        "width": int(patch.width),
        "height": int(patch.height),
        "res_m": [float(patch.res[0]), float(patch.res[1])],
        "bounds": [float(v) for v in patch.bounds],
        "valid_area_km2": round(valid_area_km2, 6),
        "raw_eligible_area_km2": round(raw_eligible_area_km2, 6),
        "eligible_area_km2": round(eligible_area_km2, 6),
        "eligible_fraction": round(
            0.0 if valid_area_km2 <= 0 else eligible_area_km2 / valid_area_km2, 6
        ),
        "blob_count": int(blob_count),
        "blobs": blobs,
    }


def build_areas(
    *,
    registry: SiteRegistry | None = None,
    slope_threshold: float = DEFAULT_SLOPE_DEG,
    min_area_km2: float = DEFAULT_MIN_AREA_KM2,
    include_slope_uncertainty: bool = False,
    max_toterr: float | None = None,
    out_dir: str | Path = AREAS_DIR,
    index_path: str | Path = INDEX_PATH,
    master_path: str | Path = MASTER_AREAS_PATH,
    master_dem: str | Path = MASTER_PATH,
) -> dict:
    registry = registry or SiteRegistry.from_directory()
    out_dir = Path(out_dir)
    index_path = Path(index_path)
    master_path = Path(master_path)

    if registry.master_transform is None or registry.master_shape is None:
        raise ValueError("registry has no master grid metadata")

    master_transform = registry.master_transform
    master_shape = registry.master_shape
    master_crs = registry.master_crs
    eligible_80m = np.zeros(master_shape, dtype=np.uint8)

    sites: list[dict] = []
    for patch in registry.patches:
        print(f"  filtering {patch.key:<9} {patch.name}")
        meta, kept = analyze_site(
            patch,
            slope_threshold=slope_threshold,
            min_area_km2=min_area_km2,
            include_slope_uncertainty=include_slope_uncertainty,
            max_toterr=max_toterr,
            out_dir=out_dir,
        )
        sites.append(meta)
        print(
            f"    {meta['blob_count']:>4} blobs  "
            f"{meta['eligible_area_km2']:>8.2f} km² eligible  "
            f"({100 * meta['eligible_fraction']:.1f}% of valid)"
        )

        if not kept:
            continue
        win = master_window(patch.bounds, master_transform, master_shape)
        if win.width <= 0 or win.height <= 0:
            continue
        block = rasterize(
            [(geom, int(patch.site_id)) for geom in kept],
            out_shape=(int(win.height), int(win.width)),
            transform=window_transform(win, master_transform),
            fill=0,
            dtype=np.uint8,
            all_touched=False,
        )
        r0, c0 = int(win.row_off), int(win.col_off)
        r1, c1 = r0 + int(win.height), c0 + int(win.width)
        target = eligible_80m[r0:r1, c0:c1]
        target[block > 0] = int(patch.site_id)
        eligible_80m[r0:r1, c0:c1] = target

    master_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": master_shape[0],
        "width": master_shape[1],
        "count": 1,
        "dtype": "uint8",
        "crs": master_crs,
        "transform": master_transform,
        "nodata": 0,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
        "predictor": 2,
    }
    with rasterio.open(master_path, "w", **profile) as dst:
        dst.write(eligible_80m, 1)
        dst.set_band_description(1, "eligible area site_id (0=none)")
        dst.update_tags(
            source="areas.py from NASA PGDA LOLA_5mpp slope",
            slope_threshold_deg=str(slope_threshold),
            min_area_km2=str(min_area_km2),
            note="80 m rendering summary; 5 m blob rasters are authoritative",
        )

    totals = {
        "site_count": len(sites),
        "blob_count": int(sum(s["blob_count"] for s in sites)),
        "valid_area_km2": round(sum(s["valid_area_km2"] for s in sites), 6),
        "raw_eligible_area_km2": round(sum(s["raw_eligible_area_km2"] for s in sites), 6),
        "eligible_area_km2": round(sum(s["eligible_area_km2"] for s in sites), 6),
    }
    totals["removed_by_min_area_km2"] = round(
        totals["raw_eligible_area_km2"] - totals["eligible_area_km2"], 6
    )
    totals["eligible_fraction"] = round(
        0.0
        if totals["valid_area_km2"] <= 0
        else totals["eligible_area_km2"] / totals["valid_area_km2"],
        6,
    )

    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "NASA PGDA LOLA_5mpp *_slp.tif (published slope) + *_surf.tif",
        "slope_threshold_deg": float(slope_threshold),
        "include_slope_uncertainty": bool(include_slope_uncertainty),
        "max_toterr_m": None if max_toterr is None else float(max_toterr),
        "min_area_km2": float(min_area_km2),
        "pixel_area_m2": 25.0,
        "master_dem": str(master_dem),
        "master_raster": str(master_path),
        "index": str(index_path),
        "totals": totals,
        "sites": sites,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(meta, indent=2))

    print(
        f"\nwrote {master_path}\n"
        f"wrote {index_path}\n"
        f"{totals['blob_count']} blobs  {totals['eligible_area_km2']:.2f} km² eligible"
    )
    return meta


def load_areas_index(path: str | Path = INDEX_PATH) -> dict:
    return json.loads(Path(path).read_text())


def load_blob_raster(site: str | SitePatch, index: dict | None = None) -> np.ndarray:
    """Read one site's native 5 m blob-id raster."""
    index = index or load_areas_index()
    if isinstance(site, SitePatch):
        key = site.key
    else:
        key = str(site)
    for entry in index["sites"]:
        if entry["key"] == key:
            if not entry["raster"]:
                return np.zeros((entry["height"], entry["width"]), dtype=np.uint32)
            path = Path(entry["raster"])
            with rasterio.open(path if path.is_absolute() else ROOT / path) as ds:
                return ds.read(1)
    raise KeyError(site)


def _site_entry(index: dict, site_key: str) -> dict:
    for entry in index["sites"]:
        if entry["key"] == site_key:
            return entry
    raise KeyError(site_key)


def list_blobs(
    index: dict | None = None,
    *,
    site_key: str | None = None,
    min_area_km2: float | None = None,
) -> list[dict]:
    """All eligible chunks in an areas index, largest first.

    Each row merges the site entry (key, name, raster path) with one blob
    record (``blob_id``, ``area_km2``, centroid, bbox, mean slope/elevation).
    Pass a custom ``index`` (see :func:`load_areas_index`) to list the chunks
    of a non-default parameterisation.
    """
    index = index or load_areas_index()
    rows: list[dict] = []
    for site in index["sites"]:
        if site_key is not None and site["key"] != site_key:
            continue
        for blob in site["blobs"]:
            if min_area_km2 is not None and blob["area_km2"] < min_area_km2:
                continue
            rows.append(
                {
                    "site_key": site["key"],
                    "site_id": site["site_id"],
                    "site_name": site["name"],
                    "raster": site["raster"],
                    **blob,
                }
            )
    rows.sort(key=lambda r: r["area_km2"], reverse=True)
    return rows


def blob_mask(site_key: str, blob_id: int, *, index: dict | None = None) -> np.ndarray:
    """Boolean native-resolution mask of one eligible chunk."""
    index = index or load_areas_index()
    _site_entry(index, site_key)  # fail early on an unknown site
    return load_blob_raster(site_key, index=index) == int(blob_id)


def sample_in_blob(
    site_key: str,
    blob_id: int,
    n: int = 100,
    *,
    seed: int = 42,
    index: dict | None = None,
    registry: SiteRegistry | None = None,
) -> dict[str, np.ndarray]:
    """Random native pixels inside one eligible chunk, with attributes.

    Returns ``x, y`` (projected m), ``z`` (m), ``lon, lat`` (deg), ``slope``
    (deg, published 5 m product), ``toterr`` (m) and integer ``rows, cols``.
    This is the fastest way to take a stored chunk and test points in it —
    e.g. feed the arrays straight into ``los.link_clearance``.
    """
    from pyproj import Transformer

    index = index or load_areas_index()
    registry = registry or SiteRegistry.from_directory()
    patch = registry.patch(site_key)

    mask = blob_mask(site_key, blob_id, index=index)
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError(f"{site_key} blob {blob_id} has no pixels in this index")
    rng = np.random.default_rng(seed)
    pick = rng.choice(rows.size, size=min(int(n), rows.size), replace=False)
    r, c = rows[pick], cols[pick]

    surf = _read(patch.products["surf"])
    slope = _read(patch.products["slp"])
    toterr = _read(patch.products["toterr"]) if "toterr" in patch.products else np.full(surf.shape, np.nan, dtype=np.float32)

    tr = patch.transform
    xs = tr.c + (c + 0.5) * tr.a + (r + 0.5) * tr.b
    ys = tr.f + (c + 0.5) * tr.d + (r + 0.5) * tr.e
    geodetic = CRS.from_proj4("+proj=longlat +R=1737400 +no_defs +type=crs")
    lon, lat = Transformer.from_crs(patch.crs, geodetic, always_xy=True).transform(xs, ys)

    return {
        "x": np.asarray(xs, dtype=np.float64),
        "y": np.asarray(ys, dtype=np.float64),
        "z": surf[r, c].astype(np.float64),
        "lon": np.asarray(lon, dtype=np.float64),
        "lat": np.asarray(lat, dtype=np.float64),
        "slope": slope[r, c].astype(np.float64),
        "toterr": toterr[r, c].astype(np.float64),
        "rows": r,
        "cols": c,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slope", type=float, default=DEFAULT_SLOPE_DEG, help="max slope in degrees")
    ap.add_argument(
        "--min-area-km2",
        type=float,
        default=DEFAULT_MIN_AREA_KM2,
        help="discard eligible blobs smaller than this (default 0.01 km²)",
    )
    ap.add_argument(
        "--conservative",
        action="store_true",
        help="also require slope + slope uncertainty <= threshold",
    )
    ap.add_argument(
        "--max-toterr",
        type=float,
        default=None,
        help="optional maximum height uncertainty in metres",
    )
    ap.add_argument("--out-dir", type=Path, default=AREAS_DIR)
    ap.add_argument("--index", type=Path, default=INDEX_PATH)
    ap.add_argument("--master-out", type=Path, default=MASTER_AREAS_PATH)
    args = ap.parse_args(argv)

    build_areas(
        slope_threshold=args.slope,
        min_area_km2=args.min_area_km2,
        include_slope_uncertainty=args.conservative,
        max_toterr=args.max_toterr,
        out_dir=args.out_dir,
        index_path=args.index,
        master_path=args.master_out,
    )


if __name__ == "__main__":
    main()
