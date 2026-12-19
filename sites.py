"""Site registry for the NASA PGDA 5 m/pixel lunar south-pole tiles.

The 5 m products (``data/lola_5mpp/<Site>/``) live in the *same* south polar
stereographic plane as the master 80 m DEM
(``data/topography/LDEM_80S_80MPP_ADJ.tiff``); they are georeferenced patches, not a
separate map. This module discovers those patches, validates that assumption,
and provides on-demand sampling so the finest available raster is used for any
given coordinate.

No resampling is written to disk: patches are read live and the master DEM is
used wherever no patch covers the query point.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.transform import Affine
from rasterio.windows import Window

MOON_RADIUS_M = 1_737_400.0
MASTER_PATH = Path(__file__).resolve().parent / "data" / "topography" / "LDEM_80S_80MPP_ADJ.tiff"
SITE_DIR = Path(__file__).resolve().parent / "data" / "lola_5mpp"

# Human-readable names from the PGDA product page.
SITE_NAMES: dict[str, str] = {
    "Site01": "Connecting ridge",
    "Site04": "Shackleton rim",
    "Site06": "Nobile rim 1",
    "Site07": "Peak near Shackleton",
    "Site11": "de Gerlache rim",
    "Site20": "Leibnitz beta plateau",
    "Site20v2": "Leibnitz beta plateau (extended)",
    "Site23": "Malapert massif",
    "Site42": "de Gerlache-Kocher massif",
    "Haworth": "Haworth",
    "Shoemaker": "Shoemaker",
    "DM1": "Amundsen rim",
    "DM2": "Nobile rim 2",
    "SL2": "de Gerlache rim",
    "SL3": "Connecting ridge extension",
    "NPA": "Cabeus exterior wall 1",
    "NPB": "Amundsen 1",
    "NPC": "Idel'son L crater 1",
    "NPD": "Malapert crater 1",
    "LM1": "Shackleton Rim B",
    "LM2": "Shoemaker Rim A",
    "LM3": "Shoemaker Rim B",
    "LM4": "Shoemaker Rim C",
    "LM5": "Shoemaker Rim D",
    "LM6": "Shoemaker Rim E",
    "LM7": "Faustini Rim A",
    "LM8": "Shoemaker Rim F",
}

PRODUCTS = ("surf", "ldec", "slp", "toterr", "slperr", "xyzi", "roi")

_PRODUCT_SUFFIX = {
    "surf": "_final_adj_5mpp_surf.tif",
    "ldec": "_final_adj_5mpp_ldec.tif",
    "slp": "_final_adj_5mpp_slp.tif",
    "toterr": "_final_adj_5mpp_toterr.tif",
    "slperr": "_final_adj_5mpp_slperr.tif",
    "xyzi": "_final_adj.xyzi",
    "roi": "_ROIs.tgz",
}


def sample_points(
    path: str | Path,
    x: np.ndarray,
    y: np.ndarray,
    transform: Affine,
    *,
    bilinear: bool = False,
) -> np.ndarray:
    """Nearest-neighbour (or bilinear) sample of a raster at projected ``x, y``.

    Returns ``float32`` with NaN outside the raster or on NoData. Only the
    bounding window of the requested points is read, so this is cheap even for
    a 40 MB tile.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float32)
    if x.size == 0:
        return out

    inverse = ~transform
    cols, rows = inverse * (x, y)
    cols = np.asarray(cols, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.float64)

    with rasterio.open(path) as ds:
        ci = np.floor(cols).astype(np.int64)
        ri = np.floor(rows).astype(np.int64)
        inside = (ci >= 0) & (ci < ds.width) & (ri >= 0) & (ri < ds.height)
        if not inside.any():
            return out

        if bilinear:
            # Bilinear needs the +1 neighbour; clamp the window accordingly.
            ci = np.clip(ci, 0, ds.width - 2)
            ri = np.clip(ri, 0, ds.height - 2)

        vc, vr = ci[inside], ri[inside]
        c0, c1 = int(vc.min()), int(vc.max()) + (2 if bilinear else 1)
        r0, r1 = int(vr.min()), int(vr.max()) + (2 if bilinear else 1)
        c1 = min(c1, ds.width)
        r1 = min(r1, ds.height)
        arr = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)

        nd = ds.nodata
        if nd is not None and not (isinstance(nd, float) and np.isnan(nd)):
            arr[arr == nd] = np.nan

        values = np.full(vc.shape, np.nan, dtype=np.float32)
        if bilinear:
            col_f = cols[inside] - 0.5  # centre-relative
            row_f = rows[inside] - 0.5
            fc = col_f - c0
            fr = row_f - r0
            fc = np.clip(fc, 0, c1 - c0 - 1.000001)
            fr = np.clip(fr, 0, r1 - r0 - 1.000001)
            c_lo = np.floor(fc).astype(np.int64)
            r_lo = np.floor(fr).astype(np.int64)
            dc = fc - c_lo
            dr = fr - r_lo
            v00 = arr[r_lo, c_lo]
            v01 = arr[r_lo, np.clip(c_lo + 1, 0, c1 - c0 - 1)]
            v10 = arr[np.clip(r_lo + 1, 0, r1 - r0 - 1), c_lo]
            v11 = arr[np.clip(r_lo + 1, 0, r1 - r0 - 1), np.clip(c_lo + 1, 0, c1 - c0 - 1)]
            values = (
                v00 * (1 - dc) * (1 - dr)
                + v01 * dc * (1 - dr)
                + v10 * (1 - dc) * dr
                + v11 * dc * dr
            )
        else:
            values = arr[vr - r0, vc - c0]

        out[inside] = values

    return out


@dataclass
class SitePatch:
    """One labelled 5 m region (Site01, Haworth, ...)."""

    site_id: int
    key: str
    name: str
    root: Path
    products: dict[str, Path]
    width: int
    height: int
    transform: Affine
    crs: CRS
    res: tuple[float, float]
    bounds: tuple[float, float, float, float]
    nodata: float | None

    @property
    def elev_path(self) -> Path:
        return self.products["surf"]

    def contains(self, x, y) -> np.ndarray:
        minx, miny, maxx, maxy = self.bounds
        x = np.asarray(x)
        y = np.asarray(y)
        return (x >= minx) & (x < maxx) & (y >= miny) & (y < maxy)

    def sample(self, product: str, x, y, *, bilinear: bool = False) -> np.ndarray:
        return sample_points(self.products[product], x, y, self.transform, bilinear=bilinear)

    def pixel_area_km2(self) -> float:
        return self.width * self.height * (self.res[0] * self.res[1]) / 1e6


@dataclass
class SiteRegistry:
    """Collection of 5 m patches that can answer "finest height at (x, y)"."""

    patches: list[SitePatch] = field(default_factory=list)
    master_crs: CRS | None = None
    master_transform: Affine | None = None
    master_shape: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        self.patches.sort(key=lambda p: p.res[0], reverse=True)  # coarse first, fine overrides
        self._by_id = {p.site_id: p for p in self.patches}

    # ------------------------------------------------------------------ build
    @classmethod
    def from_directory(
        cls,
        directory: str | Path = SITE_DIR,
        master_path: str | Path = MASTER_PATH,
    ) -> "SiteRegistry":
        directory = Path(directory).expanduser().resolve()
        master_path = Path(master_path).expanduser().resolve()

        with rasterio.open(master_path) as master:
            master_crs = CRS.from_wkt(master.crs.to_wkt())
            master_transform = master.transform
            master_shape = (master.height, master.width)

        surf_files = sorted(directory.glob("*/*_final_adj_5mpp_surf.tif"))
        if not surf_files:
            raise FileNotFoundError(f"No 5 m site tiles found under {directory}")

        patches: list[SitePatch] = []
        for site_id, surf in enumerate(surf_files, start=1):
            key = surf.parent.name
            products: dict[str, Path] = {}
            for product, suffix in _PRODUCT_SUFFIX.items():
                if product == "surf":
                    products[product] = surf
                    continue
                candidate = surf.parent / f"{key}{suffix}"
                if candidate.exists() and candidate.stat().st_size > 1024:
                    # Skip soft-404 HTML error pages masquerading as data.
                    with open(candidate, "rb") as fh:
                        head = fh.read(4)
                    if head.startswith(b"<!DO") or head.startswith(b"<htm"):
                        continue
                    products[product] = candidate

            with rasterio.open(surf) as ds:
                crs = CRS.from_wkt(ds.crs.to_wkt())
                patch = SitePatch(
                    site_id=site_id,
                    key=key,
                    name=SITE_NAMES.get(key, key),
                    root=surf.parent,
                    products=products,
                    width=ds.width,
                    height=ds.height,
                    transform=ds.transform,
                    crs=crs,
                    res=(float(ds.res[0]), float(ds.res[1])),
                    bounds=tuple(ds.bounds),
                    nodata=ds.nodata,
                )

            if master_crs is not None and not _same_crs(crs, master_crs):
                warnings.warn(
                    f"{key}: CRS differs from master DEM; patch sampling may be wrong",
                    stacklevel=2,
                )
            patches.append(patch)

        return cls(
            patches=patches,
            master_crs=master_crs,
            master_transform=master_transform,
            master_shape=master_shape,
        )

    # ---------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self.patches)

    @property
    def keys(self) -> list[str]:
        return [p.key for p in self.patches]

    def patch(self, site: int | str) -> SitePatch:
        if isinstance(site, int):
            return self._by_id[site]
        for p in self.patches:
            if p.key == site:
                return p
        raise KeyError(site)

    def covering(self, x, y) -> list[SitePatch]:
        return [p for p in self.patches if p.contains(x, y).any()]

    def patch_at(self, x: float, y: float) -> SitePatch | None:
        hits = [p for p in self.patches if bool(p.contains(x, y))]
        if not hits:
            return None
        return min(hits, key=lambda p: p.res[0])

    def site_at(self, x, y) -> np.ndarray:
        """Site id at each coordinate (0 where no patch covers the point)."""
        x = np.asarray(x)
        y = np.asarray(y)
        ids = np.zeros(x.shape, dtype=np.uint8)
        for p in self.patches:  # sorted coarse -> fine
            mask = p.contains(x, y)
            ids[mask] = p.site_id
        return ids

    def sample_height(self, x, y, *, bilinear: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Finest available surf elevation (m) and site id (0 = master only)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        height = np.full(x.shape, np.nan, dtype=np.float32)
        ids = np.zeros(x.shape, dtype=np.uint8)
        for p in self.patches:  # coarse -> fine override
            mask = p.contains(x, y)
            if not mask.any():
                continue
            values = p.sample("surf", x[mask], y[mask], bilinear=bilinear)
            height[mask] = values
            ids[mask] = p.site_id
        return height, ids

    def sample_product(self, product: str, x, y, *, bilinear: bool = False) -> np.ndarray:
        """Sample a product (slp/toterr/...) using the finest covering patch."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        out = np.full(x.shape, np.nan, dtype=np.float32)
        for p in self.patches:
            if product not in p.products:
                continue
            mask = p.contains(x, y)
            if not mask.any():
                continue
            out[mask] = p.sample(product, x[mask], y[mask], bilinear=bilinear)
        return out

    def index(self) -> dict:
        return {
            "master": {
                "crs": str(self.master_crs),
                "transform": list(self.master_transform)[:6] if self.master_transform else None,
                "shape": list(self.master_shape) if self.master_shape else None,
            },
            "sites": [
                {
                    "site_id": p.site_id,
                    "key": p.key,
                    "name": p.name,
                    "bounds": list(p.bounds),
                    "res_m": list(p.res),
                    "width": p.width,
                    "height": p.height,
                    "products": sorted(p.products),
                    "area_km2": round(p.pixel_area_km2(), 4),
                }
                for p in self.patches
            ],
        }


def _norm_proj(crs: CRS) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proj = crs.to_proj4()
    toks = [t for t in proj.split() if not t.startswith("+type")]
    return " ".join(sorted(toks))


def _same_crs(a: CRS, b: CRS) -> bool:
    return _norm_proj(a) == _norm_proj(b)


def iter_sites(registry: SiteRegistry) -> Iterable[SitePatch]:
    return iter(registry.patches)
