"""Render the lunar south-polar DEM as a flat 3D mesh."""

from __future__ import annotations

from pathlib import Path

import pyvista as pv

from lunar_surface import LunarSurface
from rendering import render_lunar_surface

PROJECT_ROOT = Path(__file__).resolve().parent
DEM_PATH = PROJECT_ROOT / "data" / "topography" / "LDEM_80S_80MPP_ADJ.tiff"

ZSCALE = 3.0
STRIDE = 4
WINDOW_SIZE = (1600, 1100)
BACKGROUND = "black"
OFF_SCREEN = False


def main() -> pv.Plotter:
    pv.OFF_SCREEN = OFF_SCREEN
    pv.set_jupyter_backend(None)

    # Decimate on read so the preview doesn't need the full 58 M-point surface.
    surface = LunarSurface.from_geotiff(DEM_PATH, stride=STRIDE)
    return render_lunar_surface(
        surface,
        zscale=ZSCALE,
        stride=1,
        window_size=WINDOW_SIZE,
        off_screen=OFF_SCREEN,
        show=True,
        background=BACKGROUND,
    )


if __name__ == "__main__":
    main()
