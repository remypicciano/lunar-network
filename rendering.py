"""Render a `LunarSurface` as the current flat PyVista surface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

from lunar_surface import LunarSurface

PROJECT_ROOT = Path(__file__).resolve().parent
DEM_PATH = PROJECT_ROOT / "topography" / "LDEM_80S_80MPP_ADJ.tiff"
ZSCALE = 3.0
WINDOW_SIZE = (1600, 1100)
BACKGROUND = "black"
OFF_SCREEN = False


def geotiff_texture_image(arr) -> np.ndarray:
    """Convert GeoTIFF bands `(bands,H,W)` to uint8 image; percentile 1/99 scaling."""
    if arr.shape[0] >= 3:
        img = np.moveaxis(arr[:3], 0, -1).astype(np.float32)
        out = np.empty_like(img)
        for k in range(3):
            ch = img[:, :, k]
            finite = np.isfinite(ch)
            lo = np.percentile(ch[finite], 1)
            hi = np.percentile(ch[finite], 99)
            out[:, :, k] = np.clip((ch - lo) / max(hi - lo, 1e-9) * 255, 0, 255)
        return np.nan_to_num(out, nan=0.0).astype(np.uint8)

    band = arr[0].astype(np.float32)
    finite = np.isfinite(band)
    lo = float(np.percentile(band[finite], 1))
    hi = float(np.percentile(band[finite], 99))
    gray = np.clip((band - lo) / max(hi - lo, 1e-9) * 255, 0, 255)
    gray = np.nan_to_num(gray, nan=0.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def render_lunar_surface(
    surface: LunarSurface,
    *,
    zscale: float = 3.0,
    window_size: tuple[int, int] = (1600, 1100),
    off_screen: bool = False,
    show: bool = True,
    background: str = "black",
) -> pv.Plotter:
    """Render current flat `LunarSurface`; no infrastructure, LOS, slope, spherical render, or output export."""
    mesh = surface.to_pyvista_mesh()
    mesh = mesh.texture_map_to_plane(use_bounds=True, inplace=False)
    mesh.compute_normals(cell_normals=False, point_normals=True, split_vertices=False, inplace=True)

    texture_array = surface.source_bands if surface.source_bands is not None else surface.elevation[None, :, :]
    texture = pv.Texture(geotiff_texture_image(texture_array))

    plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
    plotter.set_background(background)

    plotter.add_mesh(
        mesh,
        texture=texture,
        scalars=None,
        show_edges=False,
        smooth_shading=True,
        split_sharp_edges=True,
        feature_angle=30,
        lighting=True,
        ambient=0.2,
        diffuse=1.0,
        specular=0.1,
        render=False,
    )

    plotter.set_scale(xscale=1, yscale=1, zscale=zscale, reset_camera=False, render=False)
    plotter.add_axes()
    plotter.show_grid(
        xtitle="X (meters)",
        ytitle="Y (meters)",
        ztitle=f"Elevation (meters; z x{zscale} rendering)",
    )

    plotter.camera_position = "iso"
    plotter.reset_camera()
    plotter.reset_camera_clipping_range()
    plotter.render()

    if show:
        plotter.show(auto_close=False)

    return plotter


def main() -> pv.Plotter:
    pv.OFF_SCREEN = OFF_SCREEN
    pv.set_jupyter_backend(None)

    surface = LunarSurface.from_geotiff(DEM_PATH)
    return render_lunar_surface(
        surface,
        zscale=ZSCALE,
        window_size=WINDOW_SIZE,
        off_screen=OFF_SCREEN,
        show=True,
        background=BACKGROUND,
    )


if __name__ == "__main__":
    main()