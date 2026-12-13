
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pathlib import Path

from lunar_surface import LunarSurface


# ==================================================
# CONFIGURATION
# ==================================================

DATA_PATH = Path(__file__).resolve().parent / "gradient_data.npz"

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
    main()
