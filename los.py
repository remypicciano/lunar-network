"""Line-of-sight between two surface points, with lunar curvature + Fresnel.

Geometry is done on a sphere of radius ``R`` (1,737,400 m), so curvature is
real rather than approximated: endpoints become unit vectors ``u_a``, ``u_b``
with central angle ``Omega``; the straight chord between the antenna tops is
sampled by angle ``theta`` along the great circle; at each sample the ground
bearing is converted back to projected coordinates and the terrain height is
read from the **finest covering raster** (5 m inside a NASA site, master
80 m DEM elsewhere) via :class:`TerrainSampler`.

Outputs per link:

- ``min_clearance_m`` — smallest (chord radius − terrain radius) along path
- ``min_fresnel_ratio`` — smallest clearance / first-Fresnel-radius
- ``blocked`` — terrain rises above the chord somewhere
- ``fresnel_ok`` — clearance ≥ ``fresnel_frac`` × Fresnel radius everywhere
  (0.6 is the usual engineering rule)

Terrain sampling is two-tier by design: a coarse pass (large ``step_m``, master
DEM only) screens thousands of candidate links cheaply, then survivors are
rechecked at fine step with the 5 m tiles (``fine=True``).

CLI example (projected metres, south polar stereographic plane)::

    python los.py --a 0,120000 --b 50000,90000 --freq-ghz 8.4 --mast 10
    python los.py --demo        # test links between largest eligible areas
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import Affine

from sites import MASTER_PATH, SiteRegistry

ROOT = Path(__file__).resolve().parent
MOON_RADIUS_M = 1_737_400.0
SPEED_OF_LIGHT_M_S = 299_792_458.0
GEODETIC = CRS.from_proj4("+proj=longlat +R=1737400 +no_defs +type=crs")


# --------------------------------------------------------------------------- grid
class _Grid:
    """One raster held in memory with nearest-neighbour projection sampling."""

    __slots__ = ("arr", "transform", "inverse", "width", "height")

    def __init__(self, arr: np.ndarray, transform: Affine):
        self.arr = arr
        self.transform = transform
        self.inverse = ~transform
        self.height, self.width = arr.shape

    @classmethod
    def from_path(cls, path, *, stride: int = 1) -> "_Grid":
        with rasterio.open(path) as ds:
            if stride > 1:
                shape = ((ds.height + stride - 1) // stride, (ds.width + stride - 1) // stride)
                arr = ds.read(1, out_shape=shape).astype(np.float32)
                transform = ds.transform * Affine.scale(stride, stride)
            else:
                arr = ds.read(1).astype(np.float32)
                transform = ds.transform
            nodata = ds.nodata
        if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
            arr = arr.copy()
            arr[arr == nodata] = np.nan
        return cls(arr, transform)

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        cols, rows = self.inverse * (np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        ci = np.floor(np.asarray(cols)).astype(np.int64)
        ri = np.floor(np.asarray(rows)).astype(np.int64)
        inside = (ci >= 0) & (ci < self.width) & (ri >= 0) & (ri < self.height)
        out = np.full(ci.shape, np.nan, dtype=np.float32)
        if inside.any():
            out[inside] = self.arr[ri[inside], ci[inside]]
        return out


class TerrainSampler:
    """Finest-covering terrain height at projected (x, y), with cached tiles.

    The master DEM is held in memory once. 5 m patch surfaces are loaded on
    demand and kept in a small LRU cache (each is tens of MB), so long links
    that cross several patches stay cheap after the first pass.
    """

    def __init__(
        self,
        registry: SiteRegistry | None = None,
        *,
        master_path=MASTER_PATH,
        patch_cache_size: int = 6,
    ):
        self.registry = registry or SiteRegistry.from_directory()
        self.master = _Grid.from_path(master_path)
        self._patch_cache: "OrderedDict[int, _Grid]" = OrderedDict()
        self.patch_cache_size = int(patch_cache_size)

        crs = self.registry.master_crs or GEODETIC
        self.to_geographic = Transformer.from_crs(crs, GEODETIC, always_xy=True)
        self.to_projected = Transformer.from_crs(GEODETIC, crs, always_xy=True)

    # -- patch cache ---------------------------------------------------------
    def _patch_grid(self, patch) -> _Grid:
        key = int(patch.site_id)
        grid = self._patch_cache.get(key)
        if grid is not None:
            self._patch_cache.move_to_end(key)
            return grid
        grid = _Grid.from_path(patch.products["surf"])
        self._patch_cache[key] = grid
        while len(self._patch_cache) > self.patch_cache_size:
            self._patch_cache.popitem(last=False)
        return grid

    # -- sampling ------------------------------------------------------------
    def sample_height(self, x, y, *, fine: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Height (m) and site id (0 = master only) at projected points."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        height = self.master.sample(x, y)
        ids = np.zeros(x.shape, dtype=np.uint8)
        if not fine:
            return height, ids
        for patch in self.registry.patches:  # coarse -> fine override order
            mask = patch.contains(x, y)
            if not mask.any():
                continue
            values = self._patch_grid(patch).sample(x[mask], y[mask])
            finite = np.isfinite(values)
            if not finite.any():
                continue
            h = height[mask]
            h[finite] = values[finite]
            height[mask] = h
            sids = ids[mask]
            sids[finite] = np.uint8(patch.site_id)
            ids[mask] = sids
        return height, ids

    def height_xyz(self, x: float, y: float, *, fine: bool = True) -> np.ndarray:
        h, _ = self.sample_height(np.array([x]), np.array([y]), fine=fine)
        return np.array([x, y, float(h[0])], dtype=np.float64)

    # -- coordinates -----------------------------------------------------------
    def xy_to_lonlat(self, x, y):
        return self.to_geographic.transform(x, y)

    def lonlat_to_xy(self, lon, lat):
        return self.to_projected.transform(lon, lat)


# ------------------------------------------------------------------------- sphere
def lonlat_to_unit(lon_deg, lat_deg) -> np.ndarray:
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    return np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1
    )


def unit_to_lonlat(u: np.ndarray):
    u = np.asarray(u, dtype=np.float64)
    norm = np.linalg.norm(u, axis=-1, keepdims=True)
    u = u / np.where(norm == 0, 1.0, norm)
    lat = np.degrees(np.arcsin(np.clip(u[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(u[..., 1], u[..., 0])) % 360.0
    return lon, lat


# --------------------------------------------------------------------------- link
@dataclass
class LinkResult:
    distance_m: float
    central_angle_rad: float
    min_clearance_m: float
    min_fresnel_ratio: float
    theta_at_min_clearance_rad: float
    theta_at_min_fresnel_rad: float
    worst_x: float
    worst_y: float
    blocked: bool
    fresnel_ok: bool
    n_samples: int
    freq_hz: float
    mast_a_m: float
    mast_b_m: float

    @property
    def ok(self) -> bool:
        return not self.blocked and self.fresnel_ok

    def to_dict(self) -> dict:
        return asdict(self)


def chord_radius(theta, r_a: float, r_b: float, omega: float) -> np.ndarray:
    """Radius of the straight chord AB at bearing ``theta`` from ``u_a``."""
    theta = np.asarray(theta, dtype=np.float64)
    sin_omega = np.sin(omega)
    if abs(sin_omega) < 1e-12:
        return np.full(theta.shape, 0.5 * (r_a + r_b))
    denom = np.cos(theta) - np.sin(theta) * (r_b * np.cos(omega) - r_a) / (r_b * sin_omega)
    return r_a / denom


def fresnel_radius(theta, omega: float, wavelength_m: float, body_radius: float) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float64)
    total = body_radius * omega
    d1 = body_radius * theta
    d2 = body_radius * (omega - theta)
    return np.sqrt(np.maximum(0.0, wavelength_m * np.clip(d1 * d2 / np.maximum(total, 1e-9), 0.0, None)))


def link_budget_margin_db(
    distance_m: float,
    freq_hz: float,
    *,
    tx_w: float = 10.0,
    dish_m: float = 0.5,
    dish_efficiency: float = 0.55,
    other_gain_dbi: float = 0.0,
    misc_loss_db: float = 3.0,
    system_temp_k: float = 300.0,
    rate_bps: float = 1.0e6,
    ebno_required_db: float = 6.0,
) -> float:
    """Link margin (dB) for a surface-surface hop. Positive = closes.

    ``Pr = Pt + 2*G - FSPL - losses`` with dish gain
    ``G = eff * (pi*D/lambda)^2`` at *both* ends (relay-class terminals);
    noise is ``k*T*B`` with ``B`` taken as the data rate (matched filter).
    ``margin = SNR - Eb/N0_required``. Geometric Fresnel clearance (above)
    and this power budget are independent conditions — a link must pass both.
    """
    wavelength = SPEED_OF_LIGHT_M_S / float(freq_hz)
    gain_db = 10.0 * np.log10(max(dish_efficiency * (np.pi * dish_m / wavelength) ** 2, 1e-12))
    fspl_db = 20.0 * np.log10(max(4.0 * np.pi * float(distance_m) / wavelength, 1.0))
    tx_dbw = 10.0 * np.log10(max(float(tx_w), 1e-12))
    pr_dbw = tx_dbw + 2.0 * gain_db + float(other_gain_dbi) - fspl_db - float(misc_loss_db)
    noise_dbw = 10.0 * np.log10(1.380649e-23 * float(system_temp_k) * float(rate_bps))
    return float(pr_dbw - noise_dbw - float(ebno_required_db))


def link_clearance(
    a_xyz: Sequence[float],
    b_xyz: Sequence[float],
    sampler: TerrainSampler,
    *,
    mast_a_m: float = 10.0,
    mast_b_m: float = 10.0,
    freq_hz: float = 8.4e9,
    step_m: float = 50.0,
    fresnel_frac: float = 0.6,
    fine: bool = True,
    body_radius: float = MOON_RADIUS_M,
    return_profile: bool = False,
):
    """Curvature-correct clearance of link A→B. Optionally returns the profile.

    ``a_xyz`` / ``b_xyz`` are projected ``(x, y, z)`` with ``z`` the terrain
    height above the reference sphere (metres). Masts raise the antenna tops.
    """
    a = np.asarray(a_xyz, dtype=np.float64)
    b = np.asarray(b_xyz, dtype=np.float64)
    lon_a, lat_a = sampler.xy_to_lonlat(a[0], a[1])
    lon_b, lat_b = sampler.xy_to_lonlat(b[0], b[1])
    u_a = lonlat_to_unit(lon_a, lat_a)
    u_b = lonlat_to_unit(lon_b, lat_b)

    cos_omega = float(np.clip(np.dot(u_a, u_b), -1.0, 1.0))
    omega = float(np.arccos(cos_omega))
    r_a = body_radius + float(a[2]) + float(mast_a_m)
    r_b = body_radius + float(b[2]) + float(mast_b_m)
    distance_m = body_radius * omega

    if omega < 1e-9:
        result = LinkResult(
            distance_m=0.0, central_angle_rad=0.0, min_clearance_m=float("inf"),
            min_fresnel_ratio=float("inf"), theta_at_min_clearance_rad=0.0,
            theta_at_min_fresnel_rad=0.0, worst_x=float(a[0]), worst_y=float(a[1]),
            blocked=False, fresnel_ok=True, n_samples=0, freq_hz=float(freq_hz),
            mast_a_m=float(mast_a_m), mast_b_m=float(mast_b_m),
        )
        return (result, None) if return_profile else result

    n = int(np.clip(np.ceil(distance_m / max(step_m, 1.0)) + 1, 3, 200_001))
    theta = np.linspace(0.0, omega, n)

    # Slerp ground bearings, then to projected coordinates for terrain lookup.
    sin_omega = np.sin(omega)
    w_a = np.sin(omega - theta) / sin_omega
    w_b = np.sin(theta) / sin_omega
    units = w_a[:, None] * u_a[None, :] + w_b[:, None] * u_b[None, :]
    lon, lat = unit_to_lonlat(units)
    proj_x, proj_y = sampler.lonlat_to_xy(lon, lat)
    proj_x = np.asarray(proj_x, dtype=np.float64)
    proj_y = np.asarray(proj_y, dtype=np.float64)
    terrain_h, _ids = sampler.sample_height(proj_x, proj_y, fine=fine)
    terrain_h = np.where(np.isfinite(terrain_h), terrain_h, -np.inf).astype(np.float64)

    r_chord = chord_radius(theta, r_a, r_b, omega)
    clearance = r_chord - (body_radius + terrain_h)

    wavelength = SPEED_OF_LIGHT_M_S / float(freq_hz)
    r1 = fresnel_radius(theta, omega, wavelength, body_radius)
    interior = np.zeros(n, dtype=bool)
    interior[1:-1] = True
    ratio = np.where(interior & (r1 > 0), clearance / np.where(r1 > 0, r1, 1.0), np.inf)

    i_clear = int(np.argmin(np.where(interior, clearance, np.inf)))
    i_fres = int(np.argmin(ratio))
    min_clearance = float(clearance[i_clear])
    min_ratio = float(ratio[i_fres]) if np.isfinite(ratio[i_fres]) else float("inf")

    result = LinkResult(
        distance_m=float(distance_m),
        central_angle_rad=omega,
        min_clearance_m=min_clearance,
        min_fresnel_ratio=min_ratio,
        theta_at_min_clearance_rad=float(theta[i_clear]),
        theta_at_min_fresnel_rad=float(theta[i_fres]),
        worst_x=float(proj_x[i_clear]),
        worst_y=float(proj_y[i_clear]),
        blocked=bool(min_clearance < 0.0),
        fresnel_ok=bool(min_ratio >= float(fresnel_frac)),
        n_samples=int(n),
        freq_hz=float(freq_hz),
        mast_a_m=float(mast_a_m),
        mast_b_m=float(mast_b_m),
    )
    if return_profile:
        profile = {
            "theta_rad": theta,
            "clearance_m": clearance,
            "fresnel_radius_m": r1,
            "terrain_h_m": terrain_h,
            "x": proj_x,
            "y": proj_y,
        }
        return result, profile
    return result


# ------------------------------------------------------------------------------ CLI
def _parse_xy(text: str) -> tuple[float, float]:
    x, y = text.split(",")
    return float(x), float(y)


def _demo() -> None:
    import json

    index_path = ROOT / "data" / "derived" / "areas_index.json"
    index = json.loads(index_path.read_text())
    by_key = {s["key"]: s for s in index["sites"]}
    sampler = TerrainSampler()

    def centroid_xyz(key: str) -> np.ndarray:
        blob = by_key[key]["blobs"][0]
        return sampler.height_xyz(blob["centroid_x"], blob["centroid_y"], fine=True)

    pairs = [("Site04", "Site23"), ("Site04", "Site01"), ("Haworth", "Shoemaker"), ("Site23", "DM1")]
    for ka, kb in pairs:
        a, b = centroid_xyz(ka), centroid_xyz(kb)
        coarse = link_clearance(a, b, sampler, step_m=200.0, fine=False)
        fine = link_clearance(a, b, sampler, step_m=20.0, fine=True)
        print(
            f"{ka:>9} -> {kb:<9} {fine.distance_m/1000:7.1f} km | "
            f"coarse: {'BLOCKED' if coarse.blocked else ('clear' if coarse.ok else 'marginal')} "
            f"min={coarse.min_clearance_m:8.1f} m ratio={coarse.min_fresnel_ratio:6.2f} | "
            f"fine: {'BLOCKED' if fine.blocked else ('clear' if fine.ok else 'marginal')} "
            f"min={fine.min_clearance_m:8.1f} m ratio={fine.min_fresnel_ratio:6.2f}"
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", help="endpoint A as X,Y in projected metres")
    ap.add_argument("--b", help="endpoint B as X,Y in projected metres")
    ap.add_argument("--mast", type=float, default=10.0, help="mast height at both ends, metres")
    ap.add_argument("--freq-ghz", type=float, default=8.4, help="carrier frequency (GHz) for Fresnel")
    ap.add_argument("--step", type=float, default=50.0, help="along-path sample step, metres")
    ap.add_argument("--coarse", action="store_true", help="master DEM only (fast screening)")
    ap.add_argument("--demo", action="store_true", help="evaluate links between largest eligible areas")
    args = ap.parse_args(argv)

    if args.demo:
        _demo()
        return
    if not args.a or not args.b:
        ap.error("--a and --b are required (or use --demo)")

    sampler = TerrainSampler()
    a = sampler.height_xyz(*_parse_xy(args.a), fine=not args.coarse)
    b = sampler.height_xyz(*_parse_xy(args.b), fine=not args.coarse)
    result = link_clearance(
        a, b, sampler,
        mast_a_m=args.mast, mast_b_m=args.mast,
        freq_hz=args.freq_ghz * 1e9, step_m=args.step, fine=not args.coarse,
    )
    status = "BLOCKED" if result.blocked else ("CLEAR (Fresnel ok)" if result.fresnel_ok else "geometric only (Fresnel violated)")
    print(f"A z={a[2]:.1f} m  B z={b[2]:.1f} m  mast={args.mast:g} m  f={args.freq_ghz:g} GHz")
    print(f"distance     : {result.distance_m/1000:.2f} km  ({result.n_samples} samples)")
    print(f"min clearance: {result.min_clearance_m:.1f} m at theta={np.degrees(result.theta_at_min_clearance_rad):.3f} deg, xy=({result.worst_x:.0f}, {result.worst_y:.0f})")
    print(f"min Fresnel ratio: {result.min_fresnel_ratio:.3f}  (need >= 0.6)")
    print(f"status       : {status}")


if __name__ == "__main__":
    main()
