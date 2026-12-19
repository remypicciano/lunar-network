"""Lunar DEM loading, terrain grids, and planar/spherical surface data."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pyvista as pv
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds

from sites import sample_points

if TYPE_CHECKING:
    from sites import SiteRegistry

MOON_RADIUS_M = 1_737_400.0
PIXEL_CENTER_OFFSET = 0.5 # This is to find the perfect center of a pixel.


def _construct_faces(vertices_grid) -> np.ndarray:
    """Triangle faces `(M, 3)`, corrected `+z` winding on a raster grid."""
    rows, cols, _ = vertices_grid.shape
    indices = np.arange(rows * cols).reshape(rows, cols)

    a = indices[:-1, :-1].ravel()
    b = indices[:-1, 1:].ravel()
    c = indices[1:, :-1].ravel()
    d = indices[1:, 1:].ravel()

    triangle_1 = np.column_stack((a, c, b))
    triangle_2 = np.column_stack((b, c, d))
    return np.vstack((triangle_1, triangle_2))


@dataclass
class SphericalSurface:
    """Round-lunar view of the same DEM samples, for calculations rather than rendering."""

    lon: np.ndarray                    # geographic longitude, degrees, `(rows, cols)`
    lat: np.ndarray                    # geographic latitude, degrees, `(rows, cols)`
    elevation: np.ndarray              # elevation above `body_radius`, meters
    h: np.ndarray                      # elevation above `body_radius`, meters; alias of elevation
    radius: np.ndarray                 # `body_radius + elevation`, meters
    x: np.ndarray                      # geocentric X, meters
    y: np.ndarray                      # geocentric Y, meters
    z: np.ndarray                      # geocentric Z, meters
    vertices: np.ndarray               # `(rows*cols, 3)` geocentric XYZ
    faces: np.ndarray                  # `(M, 3)` triangles over original grid topology
    up: np.ndarray                     # local radial unit vector, `(rows, cols, 3)`
    east: np.ndarray                   # local east unit vector, `(rows, cols, 3)`
    north: np.ndarray                  # local north unit vector, `(rows, cols, 3)`
    row_indices: np.ndarray
    col_indices: np.ndarray
    body_radius: float = MOON_RADIUS_M
    source_vertices_planar: np.ndarray | None = None

    @property
    def points(self) -> np.ndarray:
        return self.vertices

    @property
    def spherical_vertices(self) -> np.ndarray:
        return self.vertices

    @property
    def X(self) -> np.ndarray:  # noqa: N802 - match common geocentric notation
        return self.x

    @property
    def Y(self) -> np.ndarray:  # noqa: N802 - match common geocentric notation
        return self.y

    @property
    def Z(self) -> np.ndarray:  # noqa: N802 - match common geocentric notation
        return self.z

    def to_pyvista_mesh(self) -> pv.PolyData:
        mesh = pv.make_tri_mesh(self.vertices.astype(np.float32), self.faces)
        mesh["Elevation"] = self.elevation.ravel().astype(np.float32)
        return mesh


@dataclass
class LunarSurface:
    """Full DEM + projected pixel-center grid + spherical data; rendering uses `vertices`."""

    elevation: np.ndarray              # `(rows, cols)`, meters above `body_radius`; NaN marks NoData
    x: np.ndarray                      # projected pixel-center X, meters, `(rows, cols)`
    y: np.ndarray                      # projected pixel-center Y, meters, `(rows, cols)`
    z: np.ndarray                      # true elevation, meters, `(rows, cols)`
    lon: np.ndarray                    # geographic longitude, degrees, `(rows, cols)`
    lat: np.ndarray                    # geographic latitude, degrees, `(rows, cols)`
    vertices: np.ndarray               # `(rows*cols, 3)` rendered planar XYZ
    faces: np.ndarray                  # `(M, 3)` triangles
    spherical: SphericalSurface
    transform: Affine
    crs: CRS
    path: Path
    nodata: float | None = None
    units: tuple[str | None, ...] = field(default_factory=tuple)
    tags: dict = field(default_factory=dict)
    source_bands: np.ndarray | None = None       # `(bands,H,W)`, raw source bands
    body_radius: float = MOON_RADIUS_M
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    resolution: tuple[float, float] = (80.0, 80.0)
    width: int = 0
    height: int = 0
    row_indices: np.ndarray = field(default_factory=lambda: np.array([]))
    col_indices: np.ndarray = field(default_factory=lambda: np.array([]))
    # Optional 5 m site registry; when present, height queries use the finest
    # raster covering the point and fall back to this master DEM elsewhere.
    sites: "SiteRegistry | None" = None
    projected_to_geographic: Transformer | None = None
    geographic_to_projected: Transformer | None = None

    DEFAULT_PATH: ClassVar[Path] = (
        Path(__file__).resolve().parent
        / "data"
        / "topography"
        / "LDEM_80S_80MPP_ADJ.tiff"
    )

    @classmethod
    def from_geotiff(
        cls,
        path: str | Path | None = None,
        body_radius: float = MOON_RADIUS_M,
        *,
        stride: int = 1,
    ) -> "LunarSurface":
        """Read DEM + build planar render vertices/faces + spherical XYZ + local tangent vectors.

        ``stride`` decimates the raster on read (e.g. ``stride=4`` keeps every
        4th sample) to bound memory for 3D previews. The georeferencing is
        scaled to match, so heights/coordinates stay correct.
        """
        raster_path = Path(path).expanduser().resolve() if path is not None else cls.DEFAULT_PATH
        stride = max(1, int(stride))

        with rasterio.open(raster_path) as dem:
            if stride > 1:
                out_height = (dem.height + stride - 1) // stride
                out_width = (dem.width + stride - 1) // stride
                elevation = dem.read(
                    1,
                    out_shape=(out_height, out_width),
                    resampling=Resampling.bilinear,
                ).astype(np.float32)
                source_bands = dem.read(
                    out_shape=(dem.count, out_height, out_width),
                    resampling=Resampling.bilinear,
                ).astype(np.float32)
                transform = dem.transform * Affine.scale(stride, stride)
                width, height = out_width, out_height
                resolution = (abs(transform.a), abs(transform.e))
                bounds = array_bounds(height, width, transform)
            else:
                elevation = dem.read(1).astype(np.float32)
                source_bands = dem.read().astype(np.float32)
                transform = dem.transform
                width, height = dem.width, dem.height
                resolution = dem.res
                bounds = tuple(dem.bounds)
            crs = dem.crs
            nodata = dem.nodata
            units = dem.units
            tags = dem.tags()
            src_crs = CRS.from_wkt(crs.to_wkt())

        rows, cols = elevation.shape
        row_indices = np.arange(rows, dtype=np.float64)
        col_indices = np.arange(cols, dtype=np.float64)

        row_grid = row_indices[:, None]
        col_grid = col_indices[None, :]
        row_center = row_grid + PIXEL_CENTER_OFFSET
        col_center = col_grid + PIXEL_CENTER_OFFSET

        # Full affine rasterio pixel-center coordinates, broadcast over `(rows,cols)`.
        x = transform.c + col_center * transform.a + row_center * transform.b
        y = transform.f + col_center * transform.d + row_center * transform.e
        x = np.broadcast_to(x, (rows, cols)).astype(np.float64)
        y = np.broadcast_to(y, (rows, cols)).astype(np.float64)

        # rasterio's `xy` semantic for scalar/simple grids is pixel-center; verify against transform.
        # `x/y` above implements full affine `(row+0.5,col+0.5)`.
        z = elevation.astype(np.float64)
        planar_grid = np.empty((rows, cols, 3), dtype=np.float32)
        planar_grid[:, :, 0] = x
        planar_grid[:, :, 1] = y
        planar_grid[:, :, 2] = elevation

        render_vertices = planar_grid.reshape(-1, 3)
        faces = _construct_faces(planar_grid)

        geo_crs = src_crs.geodetic_crs
        projected_to_geographic = Transformer.from_crs(src_crs, geo_crs, always_xy=True)
        geographic_to_projected = Transformer.from_crs(geo_crs, src_crs, always_xy=True)
        lon_flat, lat_flat = projected_to_geographic.transform(x.ravel(), y.ravel())
        lon = np.asarray(lon_flat, dtype=np.float64).reshape(rows, cols)
        lat = np.asarray(lat_flat, dtype=np.float64).reshape(rows, cols)

        safe_elevation = np.where(np.isfinite(z), z, 0.0)
        geocentric_crs = CRS.from_proj4(
            f"+proj=geocent +a={body_radius} +b={body_radius} +units=m +no_defs"
        )
        to_xyz = Transformer.from_crs(geo_crs, geocentric_crs, always_xy=True)
        X_flat, Y_flat, Z_flat = to_xyz.transform(lon.ravel(), lat.ravel(), safe_elevation.ravel())

        X = np.asarray(X_flat, dtype=np.float64).reshape(rows, cols)
        Y = np.asarray(Y_flat, dtype=np.float64).reshape(rows, cols)
        Z = np.asarray(Z_flat, dtype=np.float64).reshape(rows, cols)

        radius = body_radius + safe_elevation
        XYZ = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
        norms = np.linalg.norm(XYZ, axis=1, keepdims=True)
        unit_radial = np.divide(XYZ, norms, out=np.zeros_like(XYZ), where=norms > 0)
        up = unit_radial.reshape(rows, cols, 3)

        phi = np.deg2rad(lat)
        lam = np.deg2rad(lon)
        east = np.stack((-np.sin(lam), np.cos(lam), np.zeros_like(lam)), axis=-1)
        north = np.stack(
            (-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)),
            axis=-1,
        )

        spherical = SphericalSurface(
            lon=lon,
            lat=lat,
            elevation=z,
            h=z,
            radius=radius,
            x=X,
            y=Y,
            z=Z,
            vertices=XYZ,
            faces=faces,
            up=up,
            east=east,
            north=north,
            row_indices=row_indices,
            col_indices=col_indices,
            body_radius=body_radius,
            source_vertices_planar=render_vertices.astype(np.float64),
        )

        return cls(
            elevation=elevation,
            x=x.astype(np.float64),
            y=y.astype(np.float64),
            z=z.astype(np.float64),
            lon=lon,
            lat=lat,
            vertices=render_vertices,
            faces=faces,
            spherical=spherical,
            transform=transform,
            crs=crs,
            path=raster_path,
            nodata=nodata,
            units=units,
            tags=tags,
            source_bands=source_bands,
            body_radius=body_radius,
            bounds=bounds,
            resolution=resolution,
            width=width,
            height=height,
            row_indices=row_indices,
            col_indices=col_indices,
            projected_to_geographic=projected_to_geographic,
            geographic_to_projected=geographic_to_projected,
        )

    # ------------------------------------------------------------------ 5 m site
    def attach_sites(self, registry: "SiteRegistry") -> "LunarSurface":
        """Attach the 5 m site registry so queries use the finest coverage."""
        self.sites = registry
        return self

    def height_at_xy(self, x, y, *, bilinear: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Terrain height (m) and site id at projected ``x, y``.

        Uses a 5 m site tile where one covers the point, otherwise this master
        DEM. Returned arrays match the input shape.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        out = np.full(x.shape, np.nan, dtype=np.float32)
        ids = np.zeros(x.shape, dtype=np.uint8)

        if self.sites is not None:
            fine, ids = self.sites.sample_height(x, y, bilinear=bilinear)
            out = np.asarray(fine, dtype=np.float32).copy()

        missing = ~np.isfinite(out)
        if missing.any():
            out[missing] = sample_points(
                self.path, x[missing], y[missing], self.transform, bilinear=bilinear
            )
            ids[missing] = 0
        return out, ids

    def height_at_lonlat(self, lon, lat, *, bilinear: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Terrain height (m) and site id at geographic longitude/latitude."""
        if self.geographic_to_projected is None:
            raise RuntimeError("This surface has no geographic transformer")
        x, y = self.geographic_to_projected.transform(lon, lat)
        return self.height_at_xy(np.asarray(x), np.asarray(y), bilinear=bilinear)

    def site_at_xy(self, x, y) -> np.ndarray:
        """Site id at projected coordinates (0 = outside the 5 m regions)."""
        if self.sites is None:
            return np.zeros(np.asarray(x).shape, dtype=np.uint8)
        return self.sites.site_at(x, y)

    @property
    def shape(self) -> tuple[int, int]:
        return self.elevation.shape

    @property
    def rows(self) -> int:
        return self.elevation.shape[0]

    @property
    def cols(self) -> int:
        return self.elevation.shape[1]

    @property
    def projected_x(self) -> np.ndarray:
        return self.x

    @property
    def projected_y(self) -> np.ndarray:
        return self.y

    @property
    def elevation_vertices(self) -> np.ndarray:
        return self.z

    @property
    def rendered_vertices(self) -> np.ndarray:
        return self.vertices

    @property
    def spherical_surface(self) -> SphericalSurface:
        return self.spherical

    @property
    def lon_deg(self) -> np.ndarray:
        return self.lon

    @property
    def lat_deg(self) -> np.ndarray:
        return self.lat

    def to_spherical_surface(self) -> SphericalSurface:
        return self.spherical

    def spherical_surface_copy(self) -> SphericalSurface:
        return self.spherical

    def pixel_center(self, row: int, col: int) -> np.ndarray:
        """Projected `(x, y, elevation)` for one pixel, matching rendered grid pixel-center convention."""
        x_value = self.x[row, col]
        y_value = self.y[row, col]
        z_value = self.elevation[row, col]
        return np.array([x_value, y_value, float(z_value)])

    def lon_lat_point(self, row: int, col: int, elevation: float | None = None) -> np.ndarray:
        h = float(self.elevation[row, col]) if elevation is None else elevation
        return np.array([self.lon[row, col], self.lat[row, col], h])

    def to_pyvista_mesh(self) -> pv.PolyData:
        mesh = pv.make_tri_mesh(self.vertices.astype(np.float32), self.faces)
        mesh["Elevation"] = self.vertices[:, 2].astype(np.float32)
        return mesh

    def rendered_mesh(self) -> pv.PolyData:
        return self.to_pyvista_mesh()

    def to_spherical_pyvista_mesh(self) -> pv.PolyData:
        return self.spherical.to_pyvista_mesh()
