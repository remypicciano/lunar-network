
import html
import warnings

import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
import rasterio

from matplotlib import colormaps
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pathlib import Path

from lunar_surface import LunarSurface, _construct_faces


OVERLAY_PATH = Path(__file__).resolve().parent / "data" / "derived" / "lola_south_pole_labels_80m.tif"
ELIGIBLE_AREAS_PATH = (
    Path(__file__).resolve().parent / "data" / "derived" / "eligible_areas_80m.tif"
)
AREAS_INDEX_PATH = Path(__file__).resolve().parent / "data" / "derived" / "areas_index.json"


# ==================================================
# CONFIGURATION
# ==================================================

DATA_PATH = Path(__file__).resolve().parent / "data" / "derived" / "gradient_data.npz"

OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "figures"
    / "lunar_slope_eligibility_2d.png"
)

# Original elevation color palette.
TERRAIN_CMAP = "bone"

# Red overlay settings.
INELIGIBLE_COLOR = "#ff2020"
OVERLAY_OPACITY = 0.75

# Percentile clipping improves visual contrast.
COLOR_PERCENTILES = (2, 98)

# Figure dimensions.
FIGURE_SIZE = (14, 12)
OUTPUT_DPI = 300


# ==================================================
# CREATE 2D TERRAIN IMAGE
# ==================================================

def create_terrain_image(surface, slope_eligible):

    elevation = surface.elevation

    # --------------------------------------------------
    # VALIDATE DIMENSIONS
    # --------------------------------------------------

    if slope_eligible.shape != elevation.shape:

        raise ValueError(
            "Slope eligibility dimensions do not match DEM."
        )

    # --------------------------------------------------
    # IDENTIFY VALID PIXELS
    # --------------------------------------------------

    valid = np.isfinite(elevation)

    if not np.any(valid):
        raise ValueError("No valid DEM pixels found.")

    # --------------------------------------------------
    # IDENTIFY INELIGIBLE PIXELS
    # --------------------------------------------------

    # A pixel is highlighted only if:
    # 1. It has valid elevation data.
    # 2. It fails the slope eligibility test.

    ineligible = valid & ~slope_eligible

    # --------------------------------------------------
    # DETERMINE ELEVATION COLOR RANGE
    # --------------------------------------------------

    # Sample the raster to estimate color limits without
    # requiring another full-size copy of the DEM.

    elevation_sample = elevation[::10, ::10]

    elevation_sample = elevation_sample[
        np.isfinite(elevation_sample)
    ]

    elevation_min, elevation_max = np.percentile(
        elevation_sample,
        COLOR_PERCENTILES
    )

    # --------------------------------------------------
    # CREATE FIGURE
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    # --------------------------------------------------
    # LAYER 1: ORIGINAL LUNAR ELEVATION IMAGE
    # --------------------------------------------------

    terrain = ax.imshow(
        elevation,

        cmap=TERRAIN_CMAP,

        vmin=elevation_min,
        vmax=elevation_max,

        interpolation="nearest",

        origin="upper"
    )

    # --------------------------------------------------
    # LAYER 2: INELIGIBLE PIXEL OVERLAY
    # --------------------------------------------------

    # Mask every pixel that should not be highlighted.
    # The remaining pixels are displayed in red.

    overlay = np.ma.masked_where(
        ~ineligible,
        ineligible
    )

    red_cmap = ListedColormap([
        INELIGIBLE_COLOR
    ])

    ax.imshow(
        overlay,

        cmap=red_cmap,

        vmin=0,
        vmax=1,

        alpha=OVERLAY_OPACITY,

        interpolation="nearest",

        origin="upper"
    )

    # --------------------------------------------------
    # COLOR BAR
    # --------------------------------------------------

    colorbar = fig.colorbar(
        terrain,
        ax=ax,
        fraction=0.035,
        pad=0.025
    )

    colorbar.set_label(
        "Elevation (m)",
        fontsize=12
    )

    # --------------------------------------------------
    # LEGEND
    # --------------------------------------------------

    legend_elements = [
        Patch(
            facecolor=INELIGIBLE_COLOR,
            alpha=OVERLAY_OPACITY,
            label="Ineligible terrain"
        )
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper right",
        framealpha=0.9,
        fontsize=11
    )

    # --------------------------------------------------
    # TITLES AND LABELS
    # --------------------------------------------------

    ax.set_title(
        "LUNAR TERRAIN | SLOPE ELIGIBILITY",
        fontsize=16,
        pad=15
    )

    ax.set_xlabel("DEM Column (pixels)")
    ax.set_ylabel("DEM Row (pixels)")

    ax.set_aspect("equal")

    # --------------------------------------------------
    # STATISTICS
    # --------------------------------------------------

    total_valid = np.count_nonzero(valid)

    total_eligible = np.count_nonzero(
        valid & slope_eligible
    )

    total_ineligible = np.count_nonzero(ineligible)

    percentage_ineligible = (
        100 * total_ineligible / total_valid
        if total_valid > 0 else 0
    )

    statistics = (
        f"Valid pixels: {total_valid:,}\n"
        f"Eligible: {total_eligible:,}\n"
        f"Ineligible: {total_ineligible:,}\n"
        f"Ineligible: {percentage_ineligible:.2f}%"
    )

    ax.text(
        0.02,
        0.02,
        statistics,

        transform=ax.transAxes,

        color="white",

        fontsize=10,

        verticalalignment="bottom",

        bbox={
            "facecolor": "black",
            "alpha": 0.7,
            "pad": 8
        }
    )

    plt.tight_layout()

    return fig


# ==================================================
# 3D RENDERING
# ==================================================

# 7600 x 7600 vertices is ~58 M points / ~115 M triangles. Rendering a
# decimated grid keeps the mesh light while preserving the terrain shape.
DEFAULT_3D_STRIDE = 4
DEFAULT_3D_ZSCALE = 3.0


def _site_color_table(n_sites: int) -> np.ndarray:
    """Stable, distinguishable RGB per site id (1-based, index 0 unused)."""
    base = plt.get_cmap("tab20")(np.linspace(0, 1, 20))[:, :3]
    extra = plt.get_cmap("tab20b")(np.linspace(0, 1, 20))[:, :3]
    colors = np.vstack([base, extra])[: n_sites + 1]
    colors[0] = (0.5, 0.5, 0.5)
    return (colors * 255).astype(np.uint8)


def _elevation_colors(elevation: np.ndarray, cmap: str = TERRAIN_CMAP) -> np.ndarray:
    """RGB for each elevation sample (percentile-clipped, NaN safe)."""
    finite = elevation[np.isfinite(elevation)]
    if finite.size > 400_000:
        finite = finite[:: max(1, finite.size // 400_000)]
    vmin, vmax = np.percentile(finite, COLOR_PERCENTILES)
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm = np.clip((elevation - vmin) / (vmax - vmin), 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.0)
    rgba = colormaps[cmap](norm)
    return (rgba[..., :3] * 255).astype(np.uint8)


def _build_terrain_grid(surface: LunarSurface, stride: int, zscale: float):
    """Decimated planar grid `(rows, cols, 3)` with exaggerated relief."""
    stride = max(1, int(stride))
    rows = surface.elevation[::stride, ::stride]
    grid = np.empty((*rows.shape, 3), dtype=np.float64)
    grid[:, :, 0] = surface.x[::stride, ::stride]
    grid[:, :, 1] = surface.y[::stride, ::stride]
    grid[:, :, 2] = np.nan_to_num(rows, nan=0.0) * zscale
    return grid, rows


def _mesh_from_grid(grid: np.ndarray) -> pv.PolyData:
    vertices = grid.reshape(-1, 3).astype(np.float32)
    faces = _construct_faces(grid)
    return pv.make_tri_mesh(vertices, faces)


def _load_label_bands(shape: tuple[int, int], path: Path = OVERLAY_PATH):
    """Decimate overlay bands (site id, slope) to the rendered grid shape."""
    with rasterio.open(path) as ds:
        site_id = ds.read(1, out_shape=shape).astype(np.uint8)
        slope_site = ds.read(4, out_shape=shape).astype(np.uint8)
    return site_id, slope_site


def _apply_scene(plotter, window_size, background):
    plotter.set_background(background)
    plotter.view_isometric()
    plotter.camera.zoom(1.15)


# 3D callout tuning, as fractions of the scene span (metres).
LABEL_KEY_HEIGHT_FRAC = 0.0105
LABEL_NAME_HEIGHT_FRAC = 0.0060
LABEL_PAD_FRAC = 0.0038
LABEL_GAP_FRAC = 0.0024
LABEL_DEPTH_FRAC = 0.0015
LEADER_BASE_FRAC = 0.045
LEADER_STAGGER_FRAC = 0.010
LEADER_LEVELS = 5
LEADER_RADIUS_FRAC = 0.0007
LABEL_BOX_RGB = (9, 13, 22)
LABEL_KEY_RGB = (246, 249, 255)
LABEL_NAME_RGB = (176, 188, 206)


def _paint(mesh: pv.PolyData, rgb) -> pv.PolyData:
    """Give a mesh a single flat RGB colour for direct-scalar export."""
    mesh.clear_point_data()
    mesh.point_data["Colors"] = np.tile(
        np.asarray(rgb, dtype=np.uint8), (mesh.n_points, 1)
    )
    return mesh


def _site_callout_mesh(
    key: str,
    name: str,
    terrain_point: np.ndarray,
    span: float,
    normal: np.ndarray,
    up: np.ndarray,
    leader_height: float,
    line_rgb,
    detail: str | None = None,
) -> tuple[pv.PolyData, pv.PolyData]:
    """Build one leader line + sign as exported 3D geometry.

    The sign stacks ``key``, ``name`` and an optional ``detail`` line. Returns
    ``(label_mesh, line_mesh)`` in world coordinates. The sign plane faces the
    default isometric camera and stands upright in world +Z.
    """
    h_key = span * LABEL_KEY_HEIGHT_FRAC
    h_name = span * LABEL_NAME_HEIGHT_FRAC
    gap = span * LABEL_GAP_FRAC
    pad = span * LABEL_PAD_FRAC
    depth = span * LABEL_DEPTH_FRAC

    lines = [(key, h_key, LABEL_KEY_RGB), (name, h_name, LABEL_NAME_RGB)]
    if detail:
        lines.append((detail, h_name, LABEL_NAME_RGB))

    total = sum(height for _text, height, _rgb in lines) + gap * (len(lines) - 1)
    y = total / 2.0
    pieces: list[pv.PolyData] = []
    for text_value, height, rgb in lines:
        mesh = pv.Text3D(text_value, height=height, depth=0.0).triangulate()
        mesh.translate((0.0, y - height / 2.0, 0.0), inplace=True)
        _paint(mesh, rgb)
        pieces.append(mesh)
        y -= height + gap

    text = pv.merge(pieces, merge_points=False)
    bounds = text.bounds
    text.translate(
        (-0.5 * (bounds[0] + bounds[1]), -0.5 * (bounds[2] + bounds[3]), 0.0),
        inplace=True,
    )
    bounds = text.bounds
    panel = pv.Plane(
        center=(0.0, 0.0, -depth / 2.0),
        direction=(0.0, 0.0, 1.0),
        i_size=(bounds[1] - bounds[0]) + 2.0 * pad,
        j_size=(bounds[3] - bounds[2]) + 2.0 * pad,
        i_resolution=1,
        j_resolution=1,
    ).triangulate()
    _paint(panel, LABEL_BOX_RGB)
    label = panel.merge(text, merge_points=False)

    # Place the sign so its bottom edge sits on top of the leader line.
    anchor = np.asarray(terrain_point, dtype=float) + up * leader_height
    world_origin = anchor - up * label.bounds[2]
    right = np.cross(up, normal)
    matrix = np.eye(4)
    matrix[:3, 0] = right
    matrix[:3, 1] = up
    matrix[:3, 2] = normal
    matrix[:3, 3] = world_origin
    label.transform(matrix, inplace=True)

    line = pv.Line(np.asarray(terrain_point, dtype=float), anchor).tube(
        radius=span * LEADER_RADIUS_FRAC, n_sides=8
    )
    _paint(line, line_rgb)
    return label, line


def render_lunar_surface(
    surface: LunarSurface,
    *,
    zscale: float = DEFAULT_3D_ZSCALE,
    window_size: tuple[int, int] = (1600, 1100),
    off_screen: bool = False,
    show: bool = True,
    background: str = "black",
    stride: int = DEFAULT_3D_STRIDE,
    cmap: str = TERRAIN_CMAP,
    screenshot: str | Path | None = None,
    show_edges: bool = False,
    **kwargs,
) -> pv.Plotter:
    """Render the DEM as a 3D terrain mesh coloured by elevation."""
    grid, elevation = _build_terrain_grid(surface, stride, zscale)
    mesh = _mesh_from_grid(grid)
    mesh["Colors"] = _elevation_colors(elevation, cmap).reshape(-1, 3)

    plotter = pv.Plotter(window_size=window_size, off_screen=off_screen)
    plotter.set_background(background)
    plotter.add_mesh(
        mesh,
        scalars="Colors",
        rgb=True,
        show_edges=show_edges,
        lighting=True,
        smooth_shading=False,
        **kwargs,
    )
    _apply_scene(plotter, window_size, background)
    plotter.add_axes()
    if screenshot is not None:
        plotter.show(screenshot=str(screenshot))
    elif show:
        plotter.show()
    return plotter


def render_labeled_surface(
    surface: LunarSurface,
    registry,
    *,
    overlay_path: str | Path = OVERLAY_PATH,
    zscale: float = DEFAULT_3D_ZSCALE,
    window_size: tuple[int, int] = (1600, 1100),
    off_screen: bool = False,
    show: bool = True,
    background: str = "black",
    stride: int = DEFAULT_3D_STRIDE,
    cmap: str = TERRAIN_CMAP,
    screenshot: str | Path | None = None,
    blend: float = 0.65,
    label_sites: bool = True,
) -> pv.Plotter:
    """Render the DEM in 3D with the 27 NASA 5 m regions tinted and labelled.

    Elevation drives the base shading; pixels inside a site are blended toward
    that site's colour and the site name is drawn at its centroid. This is a
    visual product — it does not alter the master elevation.
    """
    grid, elevation = _build_terrain_grid(surface, stride, zscale)
    mesh = _mesh_from_grid(grid)

    rgb = _elevation_colors(elevation, cmap).reshape(-1, 3).astype(np.float32)
    site_id, slope_site = _load_label_bands(elevation.shape, Path(overlay_path))

    n_sites = max(int(site_id.max()), len(getattr(registry, "patches", [])))
    site_colors = _site_color_table(n_sites).astype(np.float32)

    flat_ids = site_id.ravel()
    mask = flat_ids > 0
    if mask.any():
        tint = site_colors[np.clip(flat_ids, 0, n_sites)]
        rgb[mask] = (1.0 - blend) * rgb[mask] + blend * tint[mask]

    mesh["Colors"] = rgb.astype(np.uint8)
    mesh["site_id"] = flat_ids

    plotter = pv.Plotter(window_size=window_size, off_screen=off_screen)
    plotter.set_background(background)
    plotter.add_mesh(
        mesh,
        scalars="Colors",
        rgb=True,
        lighting=True,
        smooth_shading=False,
    )

    if label_sites:
        span = float(max(np.ptp(grid[:, :, 0]), np.ptp(grid[:, :, 1])))
        normal = np.array([1.0, 1.0, 0.0])
        normal /= np.linalg.norm(normal)
        up = np.array([0.0, 0.0, 1.0])

        patches = getattr(registry, "patches", [])
        color_table = _site_color_table(
            max(int(site_id.max()), len(patches))
        ).astype(float)

        callouts: list[pv.PolyData] = []
        for patch in patches:
            sid = int(patch.site_id)
            rows, cols = np.nonzero(site_id == sid)
            if rows.size == 0:
                continue
            r = int(np.median(rows))
            c = int(np.median(cols))
            level = (sid - 1) % LEADER_LEVELS
            leader_height = span * (LEADER_BASE_FRAC + level * LEADER_STAGGER_FRAC)

            base_color = color_table[sid]
            line_rgb = (0.55 * base_color + 0.45 * 255.0).astype(np.uint8)
            label, line = _site_callout_mesh(
                patch.key,
                patch.name,
                grid[r, c],
                span,
                normal,
                up,
                leader_height,
                line_rgb,
            )
            callouts.extend((label, line))

        if callouts:
            plotter.add_mesh(
                pv.merge(callouts, merge_points=False),
                scalars="Colors",
                rgb=True,
                lighting=False,
            )

    plotter.add_axes()
    plotter.add_text(
        "Lunar South Pole — NASA 5 m site regions on the 80 m DEM",
        position="upper_left",
        font_size=11,
        color="white",
    )
    _apply_scene(plotter, window_size, background)
    if screenshot is not None:
        plotter.show(screenshot=str(screenshot))
    elif show:
        plotter.show()
    return plotter


def _legend_css(element_id: str, width: int = 244, row_columns: str = "12px 62px 1fr") -> str:
    return f"""
<style>
  #{element_id} {{
    position: fixed; top: 14px; right: 14px; z-index: 99999;
    width: {width}px; max-height: 80vh; overflow-y: auto;
    padding: 12px 13px; box-sizing: border-box;
    background: rgba(9, 12, 20, 0.84); color: #eceff4;
    border: 1px solid rgba(255,255,255,0.14); border-radius: 10px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 11px; line-height: 1.35;
    backdrop-filter: blur(8px); box-shadow: 0 8px 30px rgba(0,0,0,0.45);
  }}
  #{element_id} .ln-head {{ font-size: 13px; font-weight: 650; letter-spacing: .2px; }}
  #{element_id} .ln-sub {{ color: #9aa4b2; margin: 2px 0 9px; }}
  #{element_id} .ln-list {{ display: flex; flex-direction: column; gap: 4px; }}
  #{element_id} .ln-row {{ display: grid; grid-template-columns: {row_columns}; align-items: center; gap: 6px; }}
  #{element_id} .ln-swatch {{ width: 11px; height: 11px; border-radius: 3px; box-shadow: 0 0 0 1px rgba(255,255,255,.18); }}
  #{element_id} .ln-key {{ font-weight: 600; color: #ffffff; }}
  #{element_id} .ln-name {{ color: #aeb8c6; }}
  #{element_id} .ln-num {{ color: #d8dee9; text-align: right; font-variant-numeric: tabular-nums; }}
  #{element_id} .ln-foot {{ margin-top: 9px; padding-top: 8px; border-top: 1px solid rgba(255,255,255,.1); color: #8b95a3; font-size: 10px; }}
  #{element_id} .ln-chip {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }}
</style>
"""


def _legend_html(registry, present_ids: set[int], colors: np.ndarray) -> str:
    """Self-contained HTML panel listing the site colours in the 3D scene."""
    rows = []
    for patch in getattr(registry, "patches", []):
        sid = int(patch.site_id)
        if sid not in present_ids:
            continue
        r, g, b = (int(v) for v in colors[sid])
        rows.append(
            "<div class='ln-row'>"
            f"<span class='ln-swatch' style='background:#{r:02x}{g:02x}{b:02x}'></span>"
            f"<span class='ln-key'>{html.escape(patch.key)}</span>"
            f"<span class='ln-name'>{html.escape(patch.name)}</span>"
            "</div>"
        )
    hidden = [p for p in getattr(registry, "patches", []) if p.site_id not in present_ids]
    foot = ""
    if hidden:
        covered = ", ".join(html.escape(f"{p.key} ({p.name})") for p in hidden)
        foot = f"<div class='ln-foot'>Covered / not visible: {covered}</div>"

    return _legend_css("site-legend") + f"""
<div id="site-legend">
  <div class="ln-head">NASA 5 m site regions</div>
  <div class="ln-sub">{len(rows)} regions · 5 m detail on the 80 m south-pole DEM</div>
  <div class="ln-list">{''.join(rows)}</div>
  <div class="ln-foot">Drag rotate · scroll zoom · right-drag pan</div>
  {foot}
</div>
"""


def export_labeled_html(
    surface: LunarSurface,
    registry,
    out_path: str | Path = Path(__file__).resolve().parent / "figures" / "lunar_sites_3d.html",
    *,
    stride: int = 1,
    **kwargs,
) -> Path:
    """Write a self-contained interactive HTML scene with 3D callouts.

    The exported file embeds vtk.js and the meshes, so it opens offline in any
    modern browser. Site names are real 3D text meshes on leader lines (which
    survive the export), and an HTML legend is injected as a colour key.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    step = max(1, int(stride))
    shape = surface.elevation[::step, ::step].shape
    site_id, _ = _load_label_bands(shape)
    present_ids = set(int(v) for v in np.unique(site_id) if v != 0)

    plotter = render_labeled_surface(
        surface,
        registry,
        stride=stride,
        off_screen=True,
        show=False,
        label_sites=True,
        **kwargs,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plotter.export_html(str(out_path))
    plotter.close()

    colors = _site_color_table(max(int(site_id.max()), len(getattr(registry, "patches", []))))
    panel = _legend_html(registry, present_ids, colors)

    text = out_path.read_text(encoding="utf-8", errors="replace")
    text = text.replace(
        "<title>VTK.js | Example - OfflineLocalView</title>",
        "<title>Lunar South Pole — NASA 5 m Site Regions</title>",
    )
    text = text.replace("</body>", f"{panel}\n</body>")
    out_path.write_text(text, encoding="utf-8")
    return out_path


# ==================================================
# ELIGIBLE 5 m AREAS
# ==================================================

ELIGIBLE_3D_PATH = (
    Path(__file__).resolve().parent
    / "figures"
    / "eligible_areas_3d.png"
)

ELIGIBLE_HTML_PATH = (
    Path(__file__).resolve().parent
    / "figures"
    / "eligible_areas_3d.html"
)

ELIGIBLE_REMOVED_RGB = np.array([232, 64, 64], dtype=np.float32)
ELIGIBLE_BASE_DIM = 0.60


def _load_eligible_band(shape: tuple[int, int], path: Path = ELIGIBLE_AREAS_PATH) -> np.ndarray:
    """Decimate the 80 m eligible-area site-id raster to the rendered grid."""
    with rasterio.open(path) as ds:
        return ds.read(1, out_shape=shape).astype(np.uint8)


def render_eligible_surface(
    surface: LunarSurface,
    registry,
    areas_index: dict,
    *,
    eligible_path: str | Path = ELIGIBLE_AREAS_PATH,
    zscale: float = DEFAULT_3D_ZSCALE,
    window_size: tuple[int, int] = (1600, 1100),
    off_screen: bool = False,
    show: bool = True,
    background: str = "black",
    stride: int = DEFAULT_3D_STRIDE,
    cmap: str = TERRAIN_CMAP,
    screenshot: str | Path | None = None,
    label_sites: bool = True,
) -> pv.Plotter:
    """Render the filtered 5 m eligible areas on the south-pole terrain.

    Tinted pixels are the surviving 5 m areas (per-site colour). Red pixels are
    inside a NASA region but were removed by the slope filter; the remaining
    terrain is dimmed elevation shading.
    """
    grid, elevation = _build_terrain_grid(surface, stride, zscale)
    mesh = _mesh_from_grid(grid)

    base = _elevation_colors(elevation, cmap).reshape(-1, 3).astype(np.float32)
    rgb = base * ELIGIBLE_BASE_DIM

    site_id, slope_site = _load_label_bands(elevation.shape)
    eligible_site = _load_eligible_band(elevation.shape, Path(eligible_path))

    flat_site = site_id.ravel()
    flat_slope = slope_site.ravel()
    flat_eligible = eligible_site.ravel()
    is_eligible = flat_eligible > 0
    is_removed = (flat_site > 0) & (flat_slope == 2) & ~is_eligible

    n_sites = max(int(eligible_site.max()), len(getattr(registry, "patches", [])))
    site_colors = _site_color_table(n_sites).astype(np.float32)

    if is_eligible.any():
        tint = site_colors[np.clip(flat_eligible[is_eligible], 0, n_sites)]
        rgb[is_eligible] = 0.18 * base[is_eligible] + 0.82 * tint
    if is_removed.any():
        rgb[is_removed] = (
            0.28 * base[is_removed] + 0.72 * ELIGIBLE_REMOVED_RGB
        )

    mesh["Colors"] = rgb.astype(np.uint8)
    mesh["site_id"] = flat_site

    plotter = pv.Plotter(window_size=window_size, off_screen=off_screen)
    plotter.set_background(background)
    plotter.add_mesh(
        mesh,
        scalars="Colors",
        rgb=True,
        lighting=True,
        smooth_shading=False,
    )

    if label_sites:
        span = float(max(np.ptp(grid[:, :, 0]), np.ptp(grid[:, :, 1])))
        normal = np.array([1.0, 1.0, 0.0])
        normal /= np.linalg.norm(normal)
        up = np.array([0.0, 0.0, 1.0])
        by_key = {entry["key"]: entry for entry in areas_index.get("sites", [])}

        callouts: list[pv.PolyData] = []
        for patch in getattr(registry, "patches", []):
            sid = int(patch.site_id)
            rows, cols = np.nonzero(eligible_site == sid)
            if rows.size == 0:
                continue
            entry = by_key.get(patch.key)
            if entry is None or entry["eligible_area_km2"] <= 0:
                continue

            r = int(np.median(rows))
            c = int(np.median(cols))
            level = (sid - 1) % LEADER_LEVELS
            leader_height = span * (LEADER_BASE_FRAC + level * LEADER_STAGGER_FRAC)

            base_color = site_colors[sid]
            line_rgb = (0.55 * base_color + 0.45 * 255.0).astype(np.uint8)
            n_blobs = int(entry["blob_count"])
            detail = (
                f"{entry['eligible_area_km2']:.1f} km2 - "
                f"{n_blobs} area{'s' if n_blobs != 1 else ''}"
            )
            label, line = _site_callout_mesh(
                patch.key,
                patch.name,
                grid[r, c],
                span,
                normal,
                up,
                leader_height,
                line_rgb,
                detail=detail,
            )
            callouts.extend((label, line))

        if callouts:
            plotter.add_mesh(
                pv.merge(callouts, merge_points=False),
                scalars="Colors",
                rgb=True,
                lighting=False,
            )

    plotter.add_axes()
    plotter.add_text(
        "Lunar South Pole — eligible 5 m areas (slope ≤ 20°)",
        position="upper_left",
        font_size=11,
        color="white",
    )
    _apply_scene(plotter, window_size, background)
    if screenshot is not None:
        plotter.show(screenshot=str(screenshot))
    elif show:
        plotter.show()
    return plotter


def _areas_legend_html(
    registry,
    present_ids: set[int],
    colors: np.ndarray,
    areas_index: dict,
) -> str:
    """HTML colour key + per-site eligible area totals."""
    by_key = {entry["key"]: entry for entry in areas_index.get("sites", [])}
    rows = []
    for patch in getattr(registry, "patches", []):
        sid = int(patch.site_id)
        if sid not in present_ids:
            continue
        entry = by_key.get(patch.key)
        if entry is None:
            continue
        r, g, b = (int(v) for v in colors[sid])
        rows.append(
            "<div class='ln-row'>"
            f"<span class='ln-swatch' style='background:#{r:02x}{g:02x}{b:02x}'></span>"
            f"<span class='ln-key'>{html.escape(patch.key)}</span>"
            f"<span class='ln-name'>{html.escape(patch.name)}</span>"
            f"<span class='ln-num'>{entry['eligible_area_km2']:.1f}</span>"
            "</div>"
        )

    hidden = [p for p in getattr(registry, "patches", []) if p.site_id not in present_ids]
    foot = ""
    if hidden:
        covered = ", ".join(html.escape(f"{p.key} ({p.name})") for p in hidden)
        foot = f"<div class='ln-foot'>Covered / no eligible area: {covered}</div>"

    totals = areas_index.get("totals", {})
    total_area = float(totals.get("eligible_area_km2", 0.0))
    total_blobs = int(totals.get("blob_count", 0))
    threshold = float(areas_index.get("slope_threshold_deg", 20.0))

    return _legend_css("area-legend", width=286, row_columns="12px 58px 1fr 48px") + f"""
<div id="area-legend">
  <div class="ln-head">Eligible 5 m areas</div>
  <div class="ln-sub">{total_blobs:,} areas · {total_area:,.0f} km² · slope ≤ {threshold:g}°<br>
  numbers are km² per region</div>
  <div class="ln-list">{''.join(rows)}</div>
  <div class="ln-foot">
    <span class="ln-chip" style="background:#3ddc84"></span>tinted = eligible area<br>
    <span class="ln-chip" style="background:#e84040"></span>red = removed by slope filter<br>
    grey = base 80 m terrain<br><br>
    Drag rotate · scroll zoom · right-drag pan
  </div>
  {foot}
</div>
"""


def export_eligible_html(
    surface: LunarSurface,
    registry,
    areas_index: dict,
    out_path: str | Path = ELIGIBLE_HTML_PATH,
    *,
    eligible_path: str | Path = ELIGIBLE_AREAS_PATH,
    stride: int = 1,
    **kwargs,
) -> Path:
    """Write the interactive eligible-area scene as self-contained HTML."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    step = max(1, int(stride))
    shape = surface.elevation[::step, ::step].shape
    eligible = _load_eligible_band(shape, Path(eligible_path))
    present_ids = set(int(v) for v in np.unique(eligible) if v != 0)

    plotter = render_eligible_surface(
        surface,
        registry,
        areas_index,
        eligible_path=eligible_path,
        stride=stride,
        off_screen=True,
        show=False,
        label_sites=True,
        **kwargs,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plotter.export_html(str(out_path))
    plotter.close()

    colors = _site_color_table(max(int(eligible.max()), len(getattr(registry, "patches", []))))
    panel = _areas_legend_html(registry, present_ids, colors, areas_index)

    text = out_path.read_text(encoding="utf-8", errors="replace")
    text = text.replace(
        "<title>VTK.js | Example - OfflineLocalView</title>",
        "<title>Lunar South Pole — Eligible 5 m Areas</title>",
    )
    text = text.replace("</body>", f"{panel}\n</body>")
    out_path.write_text(text, encoding="utf-8")
    return out_path


def main_areas(
    screenshot: str | Path | None = ELIGIBLE_3D_PATH,
    html_path: str | Path | None = ELIGIBLE_HTML_PATH,
    areas_index_path: str | Path = AREAS_INDEX_PATH,
) -> None:
    """Render the filtered eligible areas to PNG + interactive HTML.

    ``areas_index_path`` selects which stored chunk parameterisation to draw
    (default: ``data/derived/areas_index.json``); its ``master_raster`` entry
    locates the matching 80 m display summary.
    """
    from areas import load_areas_index
    from sites import SiteRegistry

    root = Path(__file__).resolve().parent
    registry = SiteRegistry.from_directory()
    areas_index = load_areas_index(areas_index_path)
    eligible_path = Path(areas_index.get("master_raster") or ELIGIBLE_AREAS_PATH)
    if not eligible_path.is_absolute():
        eligible_path = root / eligible_path

    if html_path is not None:
        print("Loading lunar DEM for eligible-area HTML...")
        surface = LunarSurface.from_geotiff(stride=HTML_3D_STRIDE)
        print("Exporting eligible-area HTML...")
        out = export_eligible_html(
            surface,
            registry,
            areas_index,
            html_path,
            eligible_path=eligible_path,
            stride=1,
            zscale=DEFAULT_3D_ZSCALE,
            window_size=(1600, 1100),
            background="black",
        )
        print(f"  wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")

    if screenshot is not None:
        print("Loading lunar DEM for eligible-area screenshot...")
        surface = LunarSurface.from_geotiff(stride=DEFAULT_3D_STRIDE)
        print("Rendering eligible-area 3D terrain...")
        render_eligible_surface(
            surface,
            registry,
            areas_index,
            eligible_path=eligible_path,
            zscale=DEFAULT_3D_ZSCALE,
            window_size=(1600, 1100),
            off_screen=True,
            show=False,
            background="black",
            screenshot=screenshot,
        )


# ==================================================
# PLACEMENT (stations + confirmed links)
# ==================================================

PLACEMENT_3D_PATH = (
    Path(__file__).resolve().parent
    / "figures"
    / "placement_3d.png"
)

PLACEMENT_HTML_PATH = (
    Path(__file__).resolve().parent
    / "figures"
    / "placement_3d.html"
)

PLACEMENT_PATH = (
    Path(__file__).resolve().parent / "data" / "derived" / "placement.json"
)

MAST_RGB = (120, 235, 255)
STATION_RGB = (255, 255, 255)


def _margin_color(score: float) -> tuple[int, int, int]:
    """Red → amber → green for a 0–1 edge/margin score."""
    s = float(np.clip(score, 0.0, 1.0))
    if s < 0.5:
        t = s / 0.5
        rgb = (232 + t * (255 - 232), 64 + t * (196 - 64), 64 + t * (0 - 64))
    else:
        t = (s - 0.5) / 0.5
        rgb = (255 + t * (61 - 255), 196 + t * (220 - 196), 0 + t * (132 - 0))
    return tuple(int(round(v)) for v in rgb)


def render_placement_surface(
    surface: LunarSurface,
    registry,
    placement: dict,
    *,
    eligible_path: str | Path = ELIGIBLE_AREAS_PATH,
    zscale: float = DEFAULT_3D_ZSCALE,
    window_size: tuple[int, int] = (1600, 1100),
    off_screen: bool = False,
    show: bool = True,
    background: str = "black",
    stride: int = DEFAULT_3D_STRIDE,
    cmap: str = TERRAIN_CMAP,
    screenshot: str | Path | None = None,
    label_stations: bool = True,
) -> pv.Plotter:
    """Render selected stations and their confirmed backbone links in 3D.

    Eligible areas are faintly tinted underneath; each station is a mast with a
    beacon sphere, and each backbone link is a tube coloured by its composite
    edge score (red = marginal, green = strong). Signs name each station.
    """
    grid, elevation = _build_terrain_grid(surface, stride, zscale)
    mesh = _mesh_from_grid(grid)

    base = _elevation_colors(elevation, cmap).reshape(-1, 3).astype(np.float32)
    rgb = base * 0.55
    eligible_site = _load_eligible_band(elevation.shape, Path(eligible_path))
    flat_eligible = eligible_site.ravel()
    is_eligible = flat_eligible > 0
    n_sites = max(int(eligible_site.max()), len(getattr(registry, "patches", [])))
    if is_eligible.any():
        site_colors = _site_color_table(n_sites).astype(np.float32)
        tint = site_colors[np.clip(flat_eligible[is_eligible], 0, n_sites)]
        rgb[is_eligible] = 0.45 * base[is_eligible] + 0.55 * tint

    mesh["Colors"] = rgb.astype(np.uint8)
    mesh["site_id"] = flat_eligible

    plotter = pv.Plotter(window_size=window_size, off_screen=off_screen)
    plotter.set_background(background)
    plotter.add_mesh(mesh, scalars="Colors", rgb=True, lighting=True, smooth_shading=False)

    span = float(max(np.ptp(grid[:, :, 0]), np.ptp(grid[:, :, 1])))
    stations = placement.get("stations", [])
    relays = placement.get("relays", [])
    by_candidate = {int(s["candidate_id"]): s for s in stations}
    for relay in relays:  # intermediate path nodes (design.py backbone paths)
        by_candidate[int(relay["candidate_id"])] = relay
    mast_m = float(placement.get("config", {}).get("mast_m", 10.0))

    def station_xyz(station: dict) -> np.ndarray:
        # Terrain mesh z is exaggerated by zscale; station z is true metres.
        return np.array([station["x"], station["y"], station["z"] * zscale], dtype=np.float64)

    def elevated_xyz(point: dict) -> np.ndarray:
        return station_xyz(point) + np.array([0.0, 0.0, mast_m * zscale])

    # Backbone link tubes (slightly arched follow the chord between beacon tops).
    link_meshes: list[pv.PolyData] = []
    for link in placement.get("backbone", []):
        a = by_candidate.get(int(link["i"]))
        b = by_candidate.get(int(link["j"]))
        if a is None or b is None:
            continue
        pa = elevated_xyz(a)
        pb = elevated_xyz(b)
        mid = 0.5 * (pa + pb)
        path = pv.Spline([pa, mid, pb])
        tube = path.tube(radius=span * 0.0009, n_sides=8)
        _paint(tube, _margin_color(float(link.get("score", 0.5))))
        link_meshes.append(tube)
    if link_meshes:
        plotter.add_mesh(
            pv.merge(link_meshes, merge_points=False),
            scalars="Colors", rgb=True, lighting=False,
        )

    # Masts + beacons + signs.
    ornaments: list[pv.PolyData] = []
    for station in stations:
        base_pt = station_xyz(station)
        top_pt = base_pt + np.array([0.0, 0.0, mast_m * zscale + span * 0.004])
        mast = pv.Line(base_pt, top_pt).tube(radius=span * 0.0006, n_sides=8)
        _paint(mast, MAST_RGB)
        beacon = pv.Sphere(radius=span * 0.0038, center=top_pt, theta_resolution=16, phi_resolution=12)
        _paint(beacon, STATION_RGB)
        ornaments.extend((mast, beacon))
    if ornaments:
        plotter.add_mesh(
            pv.merge(ornaments, merge_points=False),
            scalars="Colors", rgb=True, lighting=False,
        )

    # Relay hops on backbone paths: small amber markers, no mast/sign.
    if relays:
        relay_meshes: list[pv.PolyData] = []
        for relay in relays:
            dot = pv.Sphere(
                radius=span * 0.0022,
                center=elevated_xyz(relay),
                theta_resolution=10,
                phi_resolution=8,
            )
            _paint(dot, (255, 176, 0))
            relay_meshes.append(dot)
        plotter.add_mesh(
            pv.merge(relay_meshes, merge_points=False),
            scalars="Colors", rgb=True, lighting=False,
        )

    # Coverage dots (design.py): green = candidate within one confirmed hop
    # of a station, red = not yet covered demand.
    coverage_points = placement.get("coverage_candidates") or []
    if coverage_points:
        dot_meshes: list[pv.PolyData] = []
        for point in coverage_points:
            rgb_dot = (61, 220, 132) if point.get("covered") else (232, 64, 64)
            dot = pv.Sphere(
                radius=span * 0.0014,
                center=station_xyz(point),
                theta_resolution=6,
                phi_resolution=5,
            )
            _paint(dot, rgb_dot)
            dot_meshes.append(dot)
        plotter.add_mesh(
            pv.merge(dot_meshes, merge_points=False),
            scalars="Colors", rgb=True, lighting=False,
        )

    if label_stations and stations:
        normal = np.array([1.0, 1.0, 0.0])
        normal /= np.linalg.norm(normal)
        up = np.array([0.0, 0.0, 1.0])
        callouts: list[pv.PolyData] = []
        for station in stations:
            rank = int(station["rank"])
            level = (rank - 1) % LEADER_LEVELS
            leader_height = span * (LEADER_BASE_FRAC + level * LEADER_STAGGER_FRAC)
            terrain_pt = station_xyz(station) + np.array([0.0, 0.0, mast_m * zscale])
            detail = (
                f"score {station['point_score']:.2f} - "
                f"{len(station.get('backbone_links', []))} link(s)"
            )
            if station.get("role") == "base":
                detail = f"BASE - {detail}"
            label, line = _site_callout_mesh(
                f"ANT-{rank}",
                station["site_key"],
                terrain_pt,
                span,
                normal,
                up,
                leader_height,
                MAST_RGB,
                detail=detail,
            )
            callouts.extend((label, line))
        if callouts:
            plotter.add_mesh(
                pv.merge(callouts, merge_points=False),
                scalars="Colors", rgb=True, lighting=False,
            )

    plotter.add_axes()
    cfg = placement.get("config", {})
    plotter.add_text(
        f"Lunar South Pole — proposed antenna stations "
        f"({cfg.get('freq_ghz', '?')} GHz, {cfg.get('mast_m', '?')} m masts)",
        position="upper_left",
        font_size=11,
        color="white",
    )
    _apply_scene(plotter, window_size, background)
    if screenshot is not None:
        plotter.show(screenshot=str(screenshot))
    elif show:
        plotter.show()
    return plotter


def _placement_legend_html(placement: dict) -> str:
    """HTML key for stations and link colours."""
    rows = []
    for station in placement.get("stations", []):
        rows.append(
            "<div class='ln-row'>"
            f"<span class='ln-swatch' style='background:#78ebff'></span>"
            f"<span class='ln-key'>ANT-{int(station['rank'])}</span>"
            f"<span class='ln-name'>{html.escape(station['site_key'])} · "
            f"{station['x']/1000:.0f},{station['y']/1000:.0f} km</span>"
            f"<span class='ln-num'>{float(station['point_score']):.2f}</span>"
            "</div>"
        )
    cov = placement.get("coverage", {})
    cfg = placement.get("config", {})
    totals = placement.get("totals", {})
    return _legend_css("placement-legend", width=286, row_columns="12px 52px 1fr 40px") + f"""
<div id="placement-legend">
  <div class="ln-head">Proposed stations</div>
  <div class="ln-sub">{len(rows)} stations · coverage {float(cov.get('coverage_fraction', 0)):.0%} of candidates · {float(totals.get('total_backbone_km', 0)):.0f} km backbone<br>{cfg.get('freq_ghz', '?')} GHz · {cfg.get('mast_m', '?')} m masts · score at right</div>
  <div class="ln-list">{''.join(rows)}</div>
  <div class="ln-foot">
    <span class="ln-chip" style="background:#3ddc84"></span>green link = strong margin<br>
    <span class="ln-chip" style="background:#ffc400"></span>amber = moderate<br>
    <span class="ln-chip" style="background:#e84040"></span>red = marginal<br>
    faint tint = eligible 5 m areas<br><br>
    Drag rotate · scroll zoom · right-drag pan
  </div>
</div>
"""


def export_placement_html(
    surface: LunarSurface,
    registry,
    placement: dict,
    out_path: str | Path = PLACEMENT_HTML_PATH,
    *,
    stride: int = 1,
    **kwargs,
) -> Path:
    """Write the interactive placement scene as self-contained HTML."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plotter = render_placement_surface(
        surface,
        registry,
        placement,
        stride=stride,
        off_screen=True,
        show=False,
        label_stations=True,
        **kwargs,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plotter.export_html(str(out_path))
    plotter.close()

    panel = _placement_legend_html(placement)
    text = out_path.read_text(encoding="utf-8", errors="replace")
    text = text.replace(
        "<title>VTK.js | Example - OfflineLocalView</title>",
        "<title>Lunar South Pole — Proposed Antenna Stations</title>",
    )
    text = text.replace("</body>", f"{panel}\n</body>")
    out_path.write_text(text, encoding="utf-8")
    return out_path


def main_placement(
    screenshot: str | Path | None = PLACEMENT_3D_PATH,
    html_path: str | Path | None = PLACEMENT_HTML_PATH,
) -> None:
    """Render the placement result (requires data/derived/placement.json)."""
    import json as _json

    from sites import SiteRegistry

    if not PLACEMENT_PATH.exists():
        print(f"no placement found at {PLACEMENT_PATH}; run: python place.py")
        return
    placement = _json.loads(PLACEMENT_PATH.read_text(encoding="utf-8"))
    registry = SiteRegistry.from_directory()

    if html_path is not None:
        print("Loading lunar DEM for placement HTML...")
        surface = LunarSurface.from_geotiff(stride=HTML_3D_STRIDE)
        print("Exporting placement HTML...")
        out = export_placement_html(
            surface,
            registry,
            placement,
            html_path,
            stride=1,
            zscale=DEFAULT_3D_ZSCALE,
            window_size=(1600, 1100),
            background="black",
        )
        print(f"  wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")

    if screenshot is not None:
        print("Loading lunar DEM for placement screenshot...")
        surface = LunarSurface.from_geotiff(stride=DEFAULT_3D_STRIDE)
        print("Rendering placement 3D terrain...")
        render_placement_surface(
            surface,
            registry,
            placement,
            zscale=DEFAULT_3D_ZSCALE,
            window_size=(1600, 1100),
            off_screen=True,
            show=False,
            background="black",
            screenshot=screenshot,
        )


# ==================================================
# 3D SITE-LABEL PREVIEW
# ==================================================

LABEL_3D_PATH = (
    Path(__file__).resolve().parent
    / "figures"
    / "lunar_sites_3d.png"
)

HTML_3D_PATH = (
    Path(__file__).resolve().parent
    / "figures"
    / "lunar_sites_3d.html"
)

# vtk.js HTML scales with point count: stride 8 -> ~950^2 points, ~26 MB.
HTML_3D_STRIDE = 8


def main_3d(
    screenshot: str | Path | None = LABEL_3D_PATH,
    html_path: str | Path | None = HTML_3D_PATH,
) -> None:
    from sites import SiteRegistry

    registry = SiteRegistry.from_directory()

    if html_path is not None:
        print("Loading lunar DEM for interactive HTML...")
        surface = LunarSurface.from_geotiff(stride=HTML_3D_STRIDE)
        surface.attach_sites(registry)
        print("Exporting interactive 3D HTML...")
        out = export_labeled_html(
            surface,
            registry,
            html_path,
            stride=1,
            zscale=DEFAULT_3D_ZSCALE,
            window_size=(1600, 1100),
            background="black",
        )
        size_mb = out.stat().st_size / 1e6
        print(f"  wrote {out}  ({size_mb:.1f} MB)")

    if screenshot is not None:
        print("Loading lunar DEM for 3D screenshot...")
        surface = LunarSurface.from_geotiff(stride=DEFAULT_3D_STRIDE)
        surface.attach_sites(registry)
        print("Rendering labelled 3D terrain...")
        render_labeled_surface(
            surface,
            registry,
            zscale=DEFAULT_3D_ZSCALE,
            window_size=(1600, 1100),
            off_screen=True,
            show=False,
            background="black",
            screenshot=screenshot,
        )


# ==================================================
# MAIN
# ==================================================

def main():

    # --------------------------------------------------
    # LOAD LUNAR SURFACE
    # --------------------------------------------------

    print("Loading lunar DEM...")

    surface = LunarSurface.from_geotiff()

    # --------------------------------------------------
    # LOAD SLOPE DATA
    # --------------------------------------------------

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Could not find gradient data: {DATA_PATH}"
        )

    print("Loading slope eligibility data...")

    with np.load(DATA_PATH) as data:

        slope_eligible = data["slope_eligible"]

    # --------------------------------------------------
    # VALIDATE
    # --------------------------------------------------

    if slope_eligible.shape != surface.shape:

        raise ValueError(
            "Slope data and DEM dimensions do not match."
        )

    # --------------------------------------------------
    # PRINT STATISTICS
    # --------------------------------------------------

    valid = np.isfinite(surface.elevation)

    total_valid = np.count_nonzero(valid)

    total_eligible = np.count_nonzero(
        slope_eligible & valid
    )

    total_ineligible = np.count_nonzero(
        ~slope_eligible & valid
    )

    print("\n--- SLOPE ELIGIBILITY ---")

    print(f"Valid DEM pixels: {total_valid:,}")
    print(f"Eligible pixels: {total_eligible:,}")
    print(f"Ineligible pixels: {total_ineligible:,}")

    print(
        f"Eligible terrain: "
        f"{100 * total_eligible / total_valid:.2f}%"
    )

    print(
        f"Ineligible terrain: "
        f"{100 * total_ineligible / total_valid:.2f}%"
    )

    # --------------------------------------------------
    # GENERATE IMAGE
    # --------------------------------------------------

    print("\nGenerating 2D lunar terrain image...")

    fig = create_terrain_image(
        surface,
        slope_eligible
    )

    # --------------------------------------------------
    # SAVE IMAGE
    # --------------------------------------------------

    fig.savefig(
        OUTPUT_PATH,
        dpi=OUTPUT_DPI,
        bbox_inches="tight"
    )

    print(f"\nImage saved to:\n{OUTPUT_PATH}")

    # --------------------------------------------------
    # DISPLAY IMAGE
    # --------------------------------------------------

    plt.show()


if __name__ == "__main__":

    import sys

    def _flag_value(name, default):
        if name in sys.argv:
            i = sys.argv.index(name)
            if i + 1 < len(sys.argv):
                return sys.argv[i + 1]
        return default

    if "--3d" in sys.argv:
        main_3d()
    elif "--areas" in sys.argv:
        main_areas(areas_index_path=_flag_value("--areas-index", AREAS_INDEX_PATH))
    elif "--placement" in sys.argv:
        main_placement()
    elif "--all-3d" in sys.argv:
        main_3d()
        main_areas(areas_index_path=_flag_value("--areas-index", AREAS_INDEX_PATH))
        main_placement()
    else:
        main()
