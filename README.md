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