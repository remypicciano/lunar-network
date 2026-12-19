"""Build a labelled overlay on the master 80 m south-pole grid.

The overlay is *metadata only*: it does not change the master elevation. It
rasterises the 27 NASA 5 m regions, their ROI shapefiles, slope classes and
uncertainty classes onto the same grid/transform as
``data/topography/LDEM_80S_80MPP_ADJ.tiff`` so they can be drawn, queried and
rendered as a single labelled map.

Bands (uint8):
  1  site_id        0 = outside all sites, 1..27 = site index
  2  roi            0 = outside ROI, 1 = inside a named ROI polygon
  3  slope_master   0 = no data, 1 = eligible (<= threshold), 2 = too steep
  4  slope_site     0 = outside/no data, 1 = eligible, 2 = too steep  (5 m data)
  5  uncertainty    0 = outside/no data, 1..4 = toterr quartile (5 m data)
"""

from __future__ import annotations

import json
import struct
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds, transform as window_transform

from sites import MASTER_PATH, SiteRegistry

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "derived"
OVERLAY_PATH = OUT_DIR / "lola_south_pole_labels_80m.tif"
INDEX_PATH = OUT_DIR / "site_index.json"
FIGURE_PATH = ROOT / "figures" / "south_pole_labels_80m.png"

SLOPE_THRESHOLD_DEG = 20.0

BAND_DESCRIPTIONS = (
    "site_id (0=none)",
    "roi (0=outside,1=inside)",
    "slope_master (0=nodata,1=eligible,2=too_steep)",
    "slope_site_5m (0=outside,1=eligible,2=too_steep)",
    "uncertainty_toterr_quartile (0=outside,1..4)",
)


# --------------------------------------------------------------------------- shp
def read_shapefile_polygons(shp_path: str | Path) -> list[dict]:
    """Minimal ESRI polygon reader -> list of GeoJSON Polygon dicts.

    Only the geometry is needed (no attribute table), so this avoids a
    shapefile/GDAL Python dependency. Handles shape types 5/15/25.
    """
    data = Path(shp_path).read_bytes()
    polygons: list[dict] = []
    pos = 100
    while pos + 8 <= len(data):
        _recno, content_len = struct.unpack(">ii", data[pos : pos + 8])
        pos += 8
        body = data[pos : pos + content_len * 2]
        pos += content_len * 2
        if len(body) < 4:
            continue
        shape_type = struct.unpack("<i", body[:4])[0]
        if shape_type not in (5, 15, 25):
            continue
        num_parts, num_points = struct.unpack("<ii", body[36:44])
        parts = struct.unpack(f"<{num_parts}i", body[44 : 44 + 4 * num_parts])
        pts_off = 44 + 4 * num_parts
        coords = struct.unpack(f"<{num_points * 2}d", body[pts_off : pts_off + 16 * num_points])
        rings: list[list[list[float]]] = []
        for i, start in enumerate(parts):
            end = parts[i + 1] if i + 1 < num_parts else num_points
            ring = [[coords[2 * j], coords[2 * j + 1]] for j in range(start, end)]
            if ring and ring[0] != ring[-1]:
                ring.append(ring[0])
            if len(ring) >= 4:
                rings.append(ring)
        if not rings:
            continue
        polygons.append({"type": "Polygon", "coordinates": [rings[0], *rings[1:]]})
    return polygons


def extract_roi_polygons(tgz_path: str | Path) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tgz_path) as tar:
            tar.extractall(tmp)
        shp = next(Path(tmp).glob("*.shp"), None)
        return read_shapefile_polygons(shp) if shp else []


# ----------------------------------------------------------------------- helpers
def master_window(bounds, transform: rasterio.Affine, shape) -> Window:
    h, w = shape
    win = from_bounds(*bounds, transform=transform)
    c0 = max(int(np.floor(win.col_off)), 0)
    r0 = max(int(np.floor(win.row_off)), 0)
    c1 = min(int(np.ceil(win.col_off + win.width)), w)
    r1 = min(int(np.ceil(win.row_off + win.height)), h)
    return Window(c0, r0, c1 - c0, r1 - r0)


def window_coords(win: Window, transform: rasterio.Affine):
    cols = win.col_off + 0.5 + np.arange(int(win.width))
    rows = win.row_off + 0.5 + np.arange(int(win.height))
    x = transform.c + cols[None, :] * transform.a + rows[:, None] * transform.b
    y = transform.f + cols[None, :] * transform.d + rows[:, None] * transform.e
    return x, y


# ------------------------------------------------------------------------- build
def build_overlay(
    registry: SiteRegistry | None = None,
    master_path: str | Path = MASTER_PATH,
    out_path: str | Path = OVERLAY_PATH,
    slope_threshold: float = SLOPE_THRESHOLD_DEG,
) -> dict:
    registry = registry or SiteRegistry.from_directory()
    master_path = Path(master_path)

    with rasterio.open(master_path) as master:
        master_transform = master.transform
        master_crs = master.crs
        master_shape = (master.height, master.width)
        elevation = master.read(1).astype(np.float32)

    rows, cols = master_shape
    site_id = np.zeros(master_shape, dtype=np.uint8)
    roi = np.zeros(master_shape, dtype=np.uint8)
    slope_site = np.zeros(master_shape, dtype=np.uint8)
    unc_raw = np.full(master_shape, np.nan, dtype=np.float32)

    for patch in registry.patches:
        win = master_window(patch.bounds, master_transform, master_shape)
        if win.width <= 0 or win.height <= 0:
            continue
        x, y = window_coords(win, master_transform)
        xs, ys = x.ravel(), y.ravel()

        surf = patch.sample("surf", xs, ys)
        valid = np.isfinite(surf).reshape(int(win.height), int(win.width))
        r0, c0 = int(win.row_off), int(win.col_off)
        r1, c1 = r0 + int(win.height), c0 + int(win.width)

        site_id[r0:r1, c0:c1][valid] = patch.site_id

        if "slp" in patch.products:
            slp = patch.sample("slp", xs, ys).reshape(valid.shape)
            cls = np.zeros(valid.shape, dtype=np.uint8)
            cls[valid] = np.where(slp[valid] <= slope_threshold, 1, 2).astype(np.uint8)
            slope_site[r0:r1, c0:c1][valid] = cls[valid]

        if "toterr" in patch.products:
            terr = patch.sample("toterr", xs, ys).reshape(valid.shape)
            block = unc_raw[r0:r1, c0:c1]
            block[valid] = terr[valid]
            unc_raw[r0:r1, c0:c1] = block

        if "roi" in patch.products:
            try:
                geoms = extract_roi_polygons(patch.products["roi"])
            except Exception as exc:  # noqa: BLE001 - ROI optional
                print(f"  ! {patch.key}: ROI unreadable ({exc})")
                geoms = []
            if geoms:
                wt = window_transform(win, master_transform)
                mask = rasterize(
                    [(g, 1) for g in geoms],
                    out_shape=(int(win.height), int(win.width)),
                    transform=wt,
                    fill=0,
                    dtype=np.uint8,
                    all_touched=True,
                )
                roi[r0:r1, c0:c1][mask.astype(bool)] = 1

        print(f"  labelled {patch.key:<9} {patch.name}")

    # Master 80 m slope class (already computed for the whole pole).
    slope_master = np.zeros(master_shape, dtype=np.uint8)
    npz = ROOT / "data" / "derived" / "gradient_data.npz"
    if npz.exists():
        with np.load(npz) as d:
            eligible = d["slope_eligible"]
        valid_m = np.isfinite(elevation)
        slope_master[valid_m] = np.where(eligible[valid_m], 1, 2).astype(np.uint8)

    # Uncertainty quartiles over all site pixels.
    finite_unc = np.isfinite(unc_raw)
    if finite_unc.any():
        edges = np.quantile(unc_raw[finite_unc], [0.25, 0.5, 0.75]).astype(float)
        uncertainty = np.zeros(master_shape, dtype=np.uint8)
        # 1..4 increasing with error
        uncertainty[finite_unc] = (np.digitize(unc_raw[finite_unc], edges) + 1).astype(np.uint8)
    else:
        edges = []
        uncertainty = np.zeros(master_shape, dtype=np.uint8)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": rows,
        "width": cols,
        "count": 5,
        "dtype": "uint8",
        "crs": master_crs,
        "transform": master_transform,
        "nodata": 0,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
        "predictor": 2,
        "interleave": "band",
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        for i, (arr, desc) in enumerate(
            zip((site_id, roi, slope_master, slope_site, uncertainty), BAND_DESCRIPTIONS), start=1
        ):
            dst.write(arr, i)
            dst.set_band_description(i, desc)
        dst.update_tags(
            source="NASA PGDA LOLA_5mpp + master LDEM_80S_80MPP_ADJ",
            slope_threshold_deg=str(slope_threshold),
            uncertainty_edges_m=json.dumps([float(e) for e in edges]),
        )

    meta = {
        "overlay": str(out_path),
        "shape": list(master_shape),
        "transform": list(master_transform)[:6],
        "bands": list(BAND_DESCRIPTIONS),
        "slope_threshold_deg": slope_threshold,
        "uncertainty_edges_m": [float(e) for e in edges],
        "sites": registry.index()["sites"],
    }
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(registry.index(), indent=2))
    (OUT_DIR / "overlay_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote {out_path}")
    print(f"wrote {INDEX_PATH}")
    return meta


# ----------------------------------------------------------------------- read
def load_labels(path: str | Path = OVERLAY_PATH) -> dict:
    """Load the overlay bands + georeferencing for rendering/analysis."""
    with rasterio.open(path) as ds:
        arrays = ds.read()
        transform = ds.transform
        crs = ds.crs
    return {
        "site_id": arrays[0],
        "roi": arrays[1],
        "slope_master": arrays[2],
        "slope_site": arrays[3],
        "uncertainty": arrays[4],
        "transform": transform,
        "crs": crs,
        "shape": arrays.shape[1:],
        "names": site_name_map(),
    }


def site_name_map(registry: SiteRegistry | None = None) -> dict[int, str]:
    registry = registry or SiteRegistry.from_directory()
    return {p.site_id: f"{p.key}\n{p.name}" for p in registry.patches}


# -------------------------------------------------------------------- preview
def render_preview(overlay_path: str | Path = OVERLAY_PATH, out_path: str | Path = FIGURE_PATH) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    registry = SiteRegistry.from_directory()
    names = site_name_map(registry)

    with rasterio.open(overlay_path) as ds:
        site_id = ds.read(1)
        roi = ds.read(2)
        slope_site = ds.read(4)
        t = ds.transform
    with rasterio.open(MASTER_PATH) as m:
        elev = m.read(1, out_shape=(site_id.shape[0] // 4, site_id.shape[1] // 4)).astype(np.float32)

    s = 4
    site_s = site_id[::s, ::s]
    roi_s = roi[::s, ::s]
    slope_s = slope_site[::s, ::s]

    valid = np.isfinite(elev)
    vmin, vmax = np.nanpercentile(elev[valid], [2, 98])

    n_sites = int(site_id.max())
    base = plt.get_cmap("tab20")(np.linspace(0, 1, 20))
    extra = plt.get_cmap("tab20b")(np.linspace(0, 1, 20))
    colors = np.vstack([base, extra])[: n_sites + 1]
    colors[0] = (0, 0, 0, 0)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, n_sites + 1.5, 1), cmap.N)

    fig, ax = plt.subplots(figsize=(16, 16))
    ax.imshow(elev, cmap="bone", vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
    masked = np.ma.masked_where(site_s == 0, site_s)
    ax.imshow(masked, cmap=cmap, norm=norm, alpha=0.55, origin="upper", interpolation="nearest")
    roi_mask = np.ma.masked_where(roi_s == 0, roi_s)
    ax.imshow(roi_mask, cmap=ListedColormap(["#ffe600"]), alpha=0.9, origin="upper", interpolation="nearest")
    steep = np.ma.masked_where(slope_s != 2, slope_s)
    ax.imshow(steep, cmap=ListedColormap(["#ff2020"]), alpha=0.25, origin="upper", interpolation="nearest")

    # Site labels at their centroids.
    for sid in range(1, n_sites + 1):
        rr, cc = np.where(site_id == sid)
        if rr.size == 0:
            continue
        r, c = int(np.median(rr) / s), int(np.median(cc) / s)
        ax.text(c, r, f"{sid}\n{registry.patch(sid).key}", color="white", fontsize=7,
                ha="center", va="center",
                bbox=dict(facecolor="black", alpha=0.55, pad=1.5, linewidth=0))

    ax.set_title("Lunar South Pole — NASA 5 m site labels on the 80 m master DEM", fontsize=17, pad=14)
    ax.set_xlabel("DEM column (80 m pixels)")
    ax.set_ylabel("DEM row (80 m pixels)")
    ax.set_aspect("equal")
    ax.legend(handles=[
        Patch(facecolor="#888888", alpha=0.55, label="NASA 5 m site region"),
        Patch(facecolor="#ffe600", label="ROI shapefile"),
        Patch(facecolor="#ff2020", alpha=0.35, label="Too steep (>20°) in 5 m data"),
    ], loc="upper right", fontsize=10, framealpha=0.9)
    ax.text(0.01, 0.01, "\n".join(f"{k}: {v.replace(chr(10), ' — ')}" for k, v in names.items()),
            transform=ax.transAxes, fontsize=5.2, va="bottom", ha="left", color="white",
            bbox=dict(facecolor="black", alpha=0.5, pad=5, linewidth=0))
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")
    return out_path


def main():
    registry = SiteRegistry.from_directory()
    build_overlay(registry)
    render_preview()


if __name__ == "__main__":
    main()
