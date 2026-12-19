# Lunar South Pole LOLA Topography (NASA PGDA)

High-resolution 5 m/pixel LOLA topography for candidate lunar south pole
landing sites, from NASA GSFC's Planetary Geology, Geophysics and Geochemistry
Laboratory (PGDA).

- **Source:** https://pgda.gsfc.nasa.gov/products/78
- **Project:** *High-Resolution LOLA Topography for Lunar South Pole Sites*
- **Author:** Michael Kenneth Barker (NASA GSFC)
- **Reference frame:** MOON_ME, ephemeris DE421, south polar stereographic (meters)
- **Resolution:** 5 m/pixel GeoTIFFs (X/Y are pixel centers, GMT pixel-registered)
- **Downloaded:** 2026-12-13

## Organization

```
data/lola_5mpp/
├── README                 # original dataset README (from NASA)
├── MANIFEST.tsv           # file inventory: relpath, bytes, source URL
├── ContextMap.png         # overview map of site locations
├── Site01/
│   ├── Site01_final_adj_5mpp_surf.tif    # surface height Z (m)
│   ├── Site01_final_adj_5mpp_ldec.tif    # LOLA return count per pixel
│   ├── Site01_final_adj_5mpp_slp.tif     # slope (degrees)
│   ├── Site01_final_adj_5mpp_toterr.tif  # total Z uncertainty (m, RMS)
│   ├── Site01_final_adj_5mpp_slperr.tif  # slope uncertainty (deg, RMS)
│   ├── Site01_final_adj.xyzi             # point cloud: X,Y,Z (km), RDRid
│   └── Site01_ROIs.tgz                   # GIS shapefiles of regions of interest
├── Site04/ ...
└── ...
```

Every site directory holds the same six products above. The five `Site01`,
`Site04`, `Site06`, `Site07`, `Site11` directories additionally include a
`*_ROIs.tgz` shapefile archive.

Sites: Site01, Site04, Site06, Site07, Site11, Site20, Site20v2, Site23,
Site42, Haworth, Shoemaker, DM1, DM2, SL2, SL3, NPA, NPB, NPC, NPD, LM1–LM8.

> **Note:** `Site06/Site06_ROIs.tgz` is a soft-404 on NASA's server (HTTP 200
> with an HTML "Not Found" page), so it was omitted. The four other ROI
> archives (Site01, Site04, Site07, Site11) are intact.

## Derived products (generated locally)

`data/derived/` is produced by `pipeline.py` (which calls `overlay.py`,
`eligibility.py`, `areas.py` and `rendering.py`); it is not part of the source
download and is safe to delete/regenerate.

| File | Contents |
|---|---|
| `lola_south_pole_labels_80m.tif` | 5-band `uint8` label overlay on the **same grid** as the master DEM (7600×7600, 80 m): `1` site_id, `2` ROI, `3` slope_master, `4` slope_site_5m, `5` uncertainty quartile |
| `site_index.json` | Bounds, resolution and available products for all 27 regions |
| `overlay_meta.json` | Overlay band metadata and uncertainty thresholds |
| `eligible_sites.npz` | 3.76 M candidate points inside the 5 m regions (50 m spacing, slope ≤ 20°): `x, y, z, lon, lat, slope, toterr, site_id` |
| `eligible_sites_meta.json` | Candidate counts per site and generation parameters |
| `areas_index.json` | Per-site eligible-area totals and per-blob metadata (area, centroid, bbox, mean slope/elevation/uncertainty) |
| `areas_5m/<Site>_blobs.tif` | Native 5 m `uint32` blob-id rasters: `0` = not eligible, `1..n` = connected eligible areas, largest first (gitignored, regenerate with `python areas.py`) |
| `eligible_areas_80m.tif` | `uint8` display summary on the master 80 m grid: site id where an eligible 5 m blob covers the pixel centre |
| `placement.json` | Weighted station selection: 8 proposed antenna points, backbone links with clearance/Fresnel metrics, coverage stats, full config + weights used |
| `design/<name>/placement.json` | Parameterised design output (`design.py`): stations for the requested tower count/base/band, coverage-greedy provenance, relay hops, backbone with link margins |
| `candidates.csv` | Thinned candidate points (419) with coordinates, slope, uncertainty and point score |
| `placement_edges.jsonl` | All 3,971 Fresnel-confirmed links between candidates (gitignored, regenerate with `place.py`) |

The label overlay and the eligible-area rasters are **derived masks** — they do
not modify elevation. Elevation is still read from the master DEM and the 5 m
`*_surf.tif` tiles.

The files above are the default parameterisation (slope ≤ 20°, min blob
0.01 km²). Other parameterisations are stored as side-by-side variants with
their own `--out-dir/--index/--master-out` paths (see `areas.py` docstring and
the root `README.md`); downstream tools select a store with
`place.py --areas-index <index.json>`. Access chunks in code with
`areas.list_blobs()`, `areas.blob_mask(site, blob_id)` and
`areas.sample_in_blob(site, blob_id)`.

## Not downloaded (intentionally)

Each site also offers **100 "clone" LDEM GeoTIFFs**
(`<Site>/Clones/<Site>_final_adj_5mpp_0001..0100_err.tif`), ~162 GB total. They
are statistical ensembles used to model height/slope uncertainty. Excluded to
keep the local footprint at ~9 GB. Fetch any of them directly from the source
URL pattern if needed:

```
https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/<Site>/Clones/<Site>_final_adj_5mpp_0001_err.tif
```

## Citation

Barker, M. K., et al. — *High-Resolution LOLA Topography for Lunar South Pole
Sites*, NASA PGDA. See the original `README` and the product page for the
associated publications and usage terms.
