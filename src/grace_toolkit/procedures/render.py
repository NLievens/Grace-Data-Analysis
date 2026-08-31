# External Imports
import os
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


def render_single_equal_earth(output_dir, file_name, plot_title, earth_grid_acc, lat_range=(-90, 90), lon_range=(-180, 180), lat_precis=30, lon_precis=60):

    # Define Coordinate Grid
    lats = np.linspace(lat_range[1], lat_range[0], lat_precis)
    lons = np.linspace(lon_range[0], lon_range[1], lon_precis)

    # Initialize Figure and Axes with Equal Earth Projection
    fig = plt.figure(figsize=(10, 7))
    ax = plt.axes(projection=ccrs.EqualEarth())

    # Limit View To Data's Region
    tol = 1e-6

    is_global = (
        abs(lon_range[0] - (-180)) < tol and
        abs(lon_range[1] - 180) < tol and
        abs(lat_range[0] - (-90)) < tol and
        abs(lat_range[1] - 90) < tol
    )

    if is_global:
        ax.set_global()  # Gives the oval/orthographic-style full-globe shape
    else:
        ax.set_extent([lon_range[0], lon_range[1], lat_range[0], lat_range[1]], crs=ccrs.PlateCarree())

    # Transform lon/lat Grid To Equal Earth Projection For Plotting
    mesh = ax.pcolormesh(
        lons, lats, earth_grid_acc,
        transform=ccrs.PlateCarree(),
        cmap="RdBu_r",
        shading="auto",
    )

    # Render Land Shapes & Borders
    ax.coastlines(resolution="50m", linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5)
    ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)

    # Define Colorbar
    cbar = plt.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05, shrink=0.8)
    cbar.set_label("Gravitational Acceleration [m/s\u00B2]", fontsize=12)

    # Refine Plot Layout
    plt.title(plot_title, fontsize=14)
    plt.tight_layout()

    # Export Plot
    file_path = os.path.join(output_dir, file_name)
    plt.savefig(file_path, dpi=300, bbox_inches="tight")







