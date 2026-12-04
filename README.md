# Lunar Network Design
This is done for the NASA moon base challenge. 

Software (primarily this repo) was developed and maintained by Rémy. 
Hardware was developed and designed by Orion 

## Initial Concept 

The first challenge before building hardware or getting into technical requirements is determining what infrastructure is required. In essence, where do you put such infrastructure on the moon? 

### Placing Infrastructure

The first element of this is relatively non-technical: location and line-of-sight. NASA has published excellent open-source geographic (geotiff) data that includes projections, coordinate reference systems, and pixel resolution.

With this data, we can begin answering the question of where the placement of infrastructure is feasible. We first start with infrastructure, such as antennae, that are on the lunar surface (as opposed to satellites). 

To achieve this, we modeled the terrain surface of the moon on a 3D plane to help us do simple line-of-sight calculations, slope gradients, and other important criteria for placing infrastructure in adequate locations. Because the data used in this project is so comprehensive, it allows us to approximately locate via longitude and latitude an 80 x 80 meter area on the lunar surface where a piece of infrastructure can be placed. NASA also has published data down to 10 x 10 meter areas, but this is too compute-intensive for our computers! 

The first problem is that any two pairs of antenna must have a clear line-of-sight for signals to be visible between one another. Moreover, construction feasibility can be determined using slope gradients of mountains and craters. The general rule of thumb is, the higher the altitude the better, since this also, in turn, helps enhance the line of sight. However, practicality is a major concern. If a slope is too steep, antennae can be structurally unsound, unresilient to storms, and difficult to construct. 

