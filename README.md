# Lunar Network Design
This is done for the NASA moon base challenge. 

## Initial Concept 

The first challenge before building hardware or getting into technical requirements is determining what infrastructure is required. In essence, where do you put such infrastructure on the moon? 

### Placing Infrastructure

The first element of this is relatively non-technical: location and line-of-sight. NASA has published excellent open-source geographic (geotiff) data that includes projections, coordinate reference systems, and pixel resolution.

With this data, we can begin answering the question of where the placement of infrastructure is feasible. We first start with infrastructure, such as antennae, that are on the lunar surface (as opposed to satellites). 

To achieve this, we modeled the terrain surface of the moon on a 3D plane to help us do simple line-of-sight calculations, slope gradients, and other important criteria for placing infrastructure in adequate locations. Because the data used in this project is so comprehensive, it allows us to approximately locate via longitude and latitude an 80 x 80 meter area on the lunar surface where a piece of infrastructure can be placed. NASA also has published data down to 10 x 10 meter areas, but this is too compute-intensive for our computers! 

The first problem is that any two pairs of antenna must have a clear line-of-sight for signals to be visible between one another. Moreover, construction feasibility can be determined using slope gradients of mountains and craters. The general rule of thumb is, the higher the altitude the better, since this also, in turn, helps enhance the line of sight. However, practicality is a major concern. If a slope is too steep, antennae can be structurally unsound, unresilient to storms, and difficult to construct. 

## Finding Eligible Surfaces

As aforementioned, not every surface on the south pole is eligible for a piece of infrastructure. The simplest, though not most efficient, design is to take two random pixels from the geospatial construction, and run a few tests. Are their individual slope gradients too steep? Is the deviation of their slope gradient too high (roughness)? Is the area just too high for NASA to realistically reach? Is there a clear LOS? While this would be the simplest, being high schoolers, Orion and I don't have the compute necessary to map these areas before we graduate high school. Thus, we take a piecemeal approach. 
  
### Slope Gradient 

Finding the slope gradient of an 80x80 area (or one pixel) is one of the easiest ways to quickly remove areas that are unsuitable for infrastructure. Because our mesh effectively consists of small squares, we find what's called a localized gradient. Imagine a 3 x 3 grid, each 80 x 80 meters for a total of 9 grids. Let's say it has a center square denoted by some point:

$$
P = (X, Y, Z)
$$

We first find the radial normal to that point $P$. This is effectively just the angle from the center to that vertex. Let's say the center of the moon is denoted by:

$$
C = (X, Y, Z)
$$

Since it is the center, $C=(0,0,0)$. Thus, the distance (or length) from $P$ to $C$ is: 

$$
r = P - C
$$

$$
\implies r = P = (X, Y, Z)
$$

Next we want to find the length—or magnitude—of this vector:

$$
\|r\| = \sqrt{X^2 + Y^2 + Z^2}
$$

So we can normalize the vector (make it into a unit vector):

$$
n_{\text{radial}} = \frac{r}{\|r\|}
$$

This **solely** indicates the direction from the center of the moon to a point $P$.

***More difficult to visualize***

Imagine some spherical chunk of the moon for a moment. At that same point $P$, there is a horizontal and vertical displacement vector. Let's say $a$ is the horizontal vector, where $a = P_{\text{right}} - P_{\text{left}}$. Then for the vertical, $b = P_{\text{below}} - P_{\text{right}}$. Note: the displacement vector captures length and direction, but we only care about direction since we normalize these vectors anyway: 

$$
n_{\text{terrain}} = \frac{a \times b}{\|a \times b\|}
$$

Finding the normalized cross product finds the perpendicular vector to the vertical and horizontal components, which is $n_{\text{terrain}}$.

Then simply, to find the slope angle between terrain:

$$
\theta = \cos^{-1}(n_{\text{terrain}} \cdot n_{\text{radial}})
$$

Using this, we can determine if a pixel (again: an 80 x 80 meter area) is too steep for infrastructure. From there, we create a list of the index of these pixels, using `row` and `col`, and store it in a `numpy bool array`, where the `row` and `col` of a `boolean` is mapped with the same index to a pixel on the geotiff file. Thus, we are left with every single pixel on the geotiff file being deemed eligible or ineligible for infrastructure. Moreover, for future iterations and filters, we can simply skip areas that are already unsuitable for antennae, and move to only those that are and pass them through more parameters. 

***A rendering of the geotiff files that renders each ineligible location as red***

![Figure 1](figures/lunar_slope_eligibility_2d.png)
These results make sense, since most of the ineligible areas tend to surround areas of extreme elevation – craters or mountains primarily.

### NASA's 5 m Site Regions

NASA's PGDA product *High-Resolution LOLA Topography for Lunar South Pole Sites*
provides **27 named regions at 5 m/pixel**: the places already judged worth
landing on (Shackleton rim, Connecting ridge, Malapert massif, de Gerlache,
Shoemaker, Amundsen, and so on). Those regions are the sensible search space:
instead of testing random 80 m pixels across the whole pole, we test only inside
terrain NASA has already flagged as promising, and at **16× finer resolution**.

The 5 m tiles live in `data/lola_5mpp/` (see `data/README.md`). They use the
**same south polar stereographic plane** as the master 80 m DEM
(`topography/LDEM_80S_80MPP_ADJ.tiff`), so no re-registration is needed — they
are patches of one coordinate plane.

Two artifacts make them usable:

- **`sites.py`** — a registry of the 27 tiles. `registry.sample_height(x, y)`
  returns the finest elevation covering a point (5 m inside a site, master 80 m
  elsewhere), and `LunarSurface.attach_sites()` / `height_at_xy()` expose the same
  behaviour to the rest of the pipeline.
- **`overlay.py`** — writes `data/derived/lola_south_pole_labels_80m.tif`, a
  label-only raster on the master grid (site id, ROI, slope classes, uncertainty
  quartiles). The master elevation is left untouched.

![Figure 2](figures/south_pole_labels_80m.png)
*The 27 NASA 5 m regions labelled on the 80 m south-pole DEM, with ROI outline
(yellow) and steep 5 m terrain (red).*

### Testing Only Inside the Good Regions

Because the 5 m tiles are the pre-vetted locations, `eligibility.py` turns them
into a candidate dataset instead of scanning the whole pole:

```
python eligibility.py --spacing 50 --slope 20
```

That writes `data/derived/eligible_sites.npz`: **3.76 million candidate points**
across the 27 regions, each with projected/geographic coordinates, elevation,
slope, height uncertainty and site id. Downstream link tests sample this set (or
the native 5 m tiles) rather than the full 80 m grid, which is both faster and
more accurate. For any point that falls inside a 5 m region, the technical
calculations (slope, roughness, LOS) use the 5 m data; outside those regions the
80 m master DEM remains the fallback.

![Figure 3](figures/lunar_sites_3d.png)
*3D view of the south-pole terrain with the NASA 5 m regions tinted, each with a
leader line up to a sign box naming the site (`python rendering.py --3d`).*

**Interactive version:** [`figures/lunar_sites_3d.html`](figures/lunar_sites_3d.html)
is a self-contained vtk.js scene (no server, no internet). Open it in a browser
and drag to orbit, scroll to zoom, right-drag to pan. The tinted regions match
the site legend in the corner.

### Eligible 5 m Areas

`areas.py` runs the slope filter over the vetted 5 m tiles themselves, using
NASA's published `*_slp.tif` slope (not a recomputed gradient). A pixel survives
when surface and slope are valid and slope ≤ 20°; surviving pixels are grouped
into connected areas and specks under 0.01 km² are discarded.

```
python areas.py            # or: python pipeline.py --steps areas,figures
```

That produces, in `data/derived/`:

- `areas_5m/<Site>_blobs.tif` — native 5 m `uint32` blob-id rasters
  (`0` = not eligible, `1` = largest area in the site, …)
- `areas_index.json` — per-site totals plus per-blob area, centroid, bounding
  box, mean slope, mean elevation and mean height uncertainty
- `eligible_areas_80m.tif` — display summary of the same areas on the master
  80 m grid

Current result: **1,947 eligible areas, 9,306 km²** surviving out of
10,885 km² of valid 5 m terrain (85.5%). Optional stricter modes:
`--conservative` (slope + slope uncertainty ≤ 20°) and `--max-toterr <m>`.

![Figure 4](figures/eligible_areas_3d.png)
*The filtered eligible areas in 3D: tinted = surviving 5 m areas, red = removed
by the slope filter (`python rendering.py --areas`).*

**Interactive version:** [`figures/eligible_areas_3d.html`](figures/eligible_areas_3d.html)
— same offline vtk.js scene, with a leader-line sign per site showing its
eligible area and blob count, and a legend keyed to the tint colours.

### Rebuilding everything

`pipeline.py` runs the derived-data chain in order (`slope` is opt-in — it is
the expensive full-resolution gradient pass):

```
python pipeline.py --steps all                 # slope, labels, candidates, areas, figures
python pipeline.py --steps areas,figures       # just the eligible areas + 3D view (default-ish)
python pipeline.py                             # labels, candidates, areas, figures
```

Each step is also runnable on its own (`gradient.py`, `overlay.py`,
`eligibility.py`, `areas.py`, `place.py`, `los.py`,
`rendering.py --3d|--areas|--placement`). Dependencies:
`requirements.txt`. Generated bulk data (5 m blob rasters, `gradient_data.npz`,
candidate points, confirmed-link graph) is gitignored and regenerable; see
`data/README.md` for the full inventory.

### Line of Sight, Fresnel, and the Weighted Placement

`los.py` tests a segment properly on the sphere: endpoints become unit vectors,
the chord between antenna tops is sampled along the great circle, and clearance
is chord radius minus terrain radius at each step (5 m tiles inside NASA
regions, 80 m master elsewhere). A link counts only if it never drops below
terrain **and** keeps ≥ 0.6 × the first Fresnel radius clear
(`python los.py --demo`, or `--a X,Y --b X,Y`).

`place.py` then converges 9,306 km² of eligible area down to a few stations
with an explicit weighting system — every weight is a CLI flag, so the
trade-off can be re-run and defended:

| Score | Components (equal-footing 0–1 parts) | Default weights |
|---|---|---|
| Point | slope (35%), height uncertainty (15%), elevation percentile in site (30%), host-blob size (20%) | `--w-slope/--w-uncert/--w-elev/--w-blob` |
| Edge | LOS margin: Fresnel ratio + absolute clearance (50%), link distance (20%), endpoint quality (30%) | `--w-margin/--w-dist/--w-quality` |

Mechanics: sample points in the largest blobs → thin to ≥ 3 km spacing
(4,590 → 419 candidates) → coarse LOS screen (77,900 pairs in range) → fine
5 m recheck of the best 4,000 (3,971 confirmed) → greedy Prim-style backbone
that picks high edge scores **discounted when the neighbourhood is already
covered**, so stations spread out and stay connected.

Current proposition (8.4 GHz, 10 m masts, seed 42) — one connected backbone,
655 km total, covering 50% of all thinned candidates within one hop:

![Figure 5](figures/placement_3d.png)
*Proposed stations (masts/beacons with signs) and confirmed backbone links,
tubes coloured by edge score (`python place.py && python rendering.py --placement`).*

**Interactive version:** [`figures/placement_3d.html`](figures/placement_3d.html)
(offline vtk.js; legend lists each station with its point score).

| Station | Site | lon / lat | Key links |
|---|---|---|---|
| ANT-1 | LM8 Shoemaker Rim F | 60.7° / −87.2° | hub, 65 confirmed links |
| ANT-2 | SL3 Connecting ridge ext. | −97.2° / −89.0° | relay pair with ANT-3 |
| ANT-3 | SL3 Connecting ridge ext. | −110.0° / −89.1° | short hop west |
| ANT-4 | Site42 de Gerlache-Kocher | −119.5° / −85.7° | far-west anchor |
| ANT-5 | SL2 de Gerlache rim | −71.8° / −88.2° | mid-west |
| ANT-6 | NPA Cabeus exterior wall | −66.8° / −86.7° | flat, low-slope spur |
| ANT-7 | Site20 Leibnitz beta plateau | 32.3° / −85.5° | highest hub (108 links) |
| ANT-8 | LM7 Faustini Rim A | 97.9° / −87.6° | east anchor |

Full coordinates, per-station score breakdowns and link metrics are in
`data/derived/placement.json`. Try other philosophies with e.g.
`python place.py --w-margin 0.7 --w-dist 0.1` (safety-first) or
`--w-elev 0.5` (high-ground-first); the JSON records exactly which weights
produced each result.