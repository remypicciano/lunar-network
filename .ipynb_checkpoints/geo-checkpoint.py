import matplotlib as plt
import rasterio
from rasterio.plot import show 

file = r'/Users/remy/Documents/Lunar Network/topography/LDEM_80S_80MPP_ADJ.tiff'

with rasterio.open(file) as img:
	show(img)
	plt.show()
