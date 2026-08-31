"""
Plot a lat/lon coordinate matrix on an Equal Earth projection.

Works whether your data covers the whole globe or just a limited region
(e.g. Europe only, or a satellite swath).

Requires: numpy, matplotlib, cartopy
    pip install numpy matplotlib cartopy
    (if pip fails on Windows, try: conda install -c conda-forge cartopy)
"""

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ---------------------------------------------------------------------
# 1. YOUR DATA
# ---------------------------------------------------------------------
# `data` is your matrix: rows = latitude, columns = longitude.
# `lats` and `lons` are 1D arrays telling cartopy what each row/column
# actually corresponds to in degrees. They must match data.shape.
#
# Replace this synthetic example with your real matrix.

lat_min, lat_max = -90, 90        # limited range example (e.g. Europe)
lon_min, lon_max = -180, 180

n_lat, n_lon = 180, 360
lats = np.linspace(lat_min, lat_max, n_lat)
lons = np.linspace(lon_min, lon_max, n_lon)

# Fake "temperature" field just so this script runs standalone.
lon_grid, lat_grid = np.meshgrid(lons, lats)
data = 20 - 0.4 * (lat_grid - lat_min) + 3 * np.sin(np.radians(lon_grid))


# ---------------------------------------------------------------------
# 2. PLOT ON EQUAL EARTH
# ---------------------------------------------------------------------
fig = plt.figure(figsize=(10, 7))
ax = plt.axes(projection=ccrs.EqualEarth())

# Limit the view to your data's region. crs=PlateCarree() because
# lon_min/lon_max/lat_min/lat_max are plain lon/lat degrees, not
# Equal Earth's internal (distorted) coordinate units.
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
ax.set_global()     # Use to get oval shape (Only works for entire globe, not limited regions)

# The crucial part: transform=PlateCarree() tells cartopy your data
# grid is in plain lon/lat, so it reprojects it into Equal Earth
# for you automatically.
mesh = ax.pcolormesh(
    lons, lats, data,
    transform=ccrs.PlateCarree(),
    cmap="RdBu_r",
    shading="auto",
)

ax.coastlines(resolution="50m", linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5)
ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)

cbar = plt.colorbar(mesh, ax=ax, orientation="vertical", pad=0.05, shrink=0.8)
cbar.set_label("Temperature (°C)")

plt.title("Temperature — Equal Earth projection")
plt.tight_layout()
plt.show()

# To save instead of / as well as showing:
# fig.savefig("temperature_map.png", dpi=200, bbox_inches="tight")