
from pathlib import Path

import numpy as np
from lunar_surface import LunarSurface

OUT_PATH = Path(__file__).resolve().parent / "data" / "derived" / "gradient_data.npz"


def calculate_slope(surface, max_slope_deg=15.0):

    # Retrieve spherical XYZ coordinates.
    points = surface.spherical.vertices.reshape(
        *surface.shape, 3
    )
    #central difference quotient: f′(x) = lim (h→0) [f(x+h) − f(x)] / h
    drow = np.gradient(points, axis=0) # take the adj cells, subtract P_left - P_right and divide by 2.
    dcol = np.gradient(points, axis=1) # take the cells above and below

    # Cross product gives a perpendicular vector inward to the surface (in this case)
    normals = np.cross(dcol, drow)

    # Find mag = x^2 + y^2 + z^2 for each vertex. Since normals is a 3D set of points (X, Y, Z) we use axis = -1. 
    magnitudes = np.linalg.norm(normals, axis=-1, keepdims=True)

    # divide the cross product (above) by the magnitude, making a normal vector. magnitudes > 1e-12 excludes values that are basically 0.
    normals = np.divide(normals, magnitudes, out=np.zeros_like(normals),where=magnitudes > 1e-12)

    # Radial normals AKA moon normals. Bc surface holds every point on the moon, 
    radial = surface.spherical.up

    # Orient terrain normals outward.
    orientation = np.sum(normals * radial, axis=-1)
    # if dot product is negative, vectors point roughly opposite, and in the 'up' orientation, the perpendicular vector will point down. Make positive to point outward
    normals *= np.where(orientation < 0, -1.0, 1.0)[..., None]

    # Calculate angle between terrain and radial normals.
    cosine = np.sum(normals * radial, axis=-1)
    cosine = np.clip(cosine, -1.0, 1.0)

    slope_angle = np.degrees(np.arccos(cosine))

    # Validate neighborhoods.
    valid = np.isfinite(surface.elevation)

    neighborhood_valid = np.zeros(
        surface.shape, dtype=bool
    )

    neighborhood_valid[1:-1, 1:-1] = (
        valid[1:-1, 1:-1]
        & valid[:-2, 1:-1]
        & valid[2:, 1:-1]
        & valid[1:-1, :-2]
        & valid[1:-1, 2:]
    )

    neighborhood_valid &= magnitudes[..., 0] > 1e-12

    # generate boolean eligibility dataset.
    slope_eligible = (neighborhood_valid& (slope_angle <= max_slope_deg))

    slope_angle[~neighborhood_valid] = np.nan

    return slope_angle, slope_eligible


def main():

    # Load lunar surface.
    surface = LunarSurface.from_geotiff()

    # Calculate slope.
    angles, eligible = calculate_slope(
        surface,
        max_slope_deg=20.0
    )

    # Save results to an NPZ file.
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        slope_angles=angles,
        slope_eligible=eligible
    )

    print("Gradient data successfully saved.")
    print("Eligible locations:", np.count_nonzero(eligible))


if __name__ == "__main__":
    main()