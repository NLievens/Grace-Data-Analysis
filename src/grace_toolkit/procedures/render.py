# External Imports
import os
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


def render_single_equal_earth(output_dir, file_name, plot_title, earth_grid_acc, lat_range=(-90, 90), lon_range=(-180, 180), lat_precis=30, lon_precis=60, heatmap_style="RdBu_r"):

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
        cmap=heatmap_style,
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


def render_double_equal_earth(output_dir, file_name, plot_name_1, plot_name_2, earth_grid_acc_1, earth_grid_acc_2, lat_range=(-90, 90), lon_range=(-180, 180), lat_precis=30, lon_precis=60):
    # Define Coordinate Grid
    lats = np.linspace(lat_range[1], lat_range[0], lat_precis)
    lons = np.linspace(lon_range[0], lon_range[1], lon_precis)

    # Initialize Figure and Axes with Equal Earth Projection (1 row, 2 columns)
    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 7),
        subplot_kw={"projection": ccrs.EqualEarth()},
    )

    # Limit View To Data's Region
    tol = 1e-6

    is_global = (
        abs(lon_range[0] - (-180)) < tol and
        abs(lon_range[1] - 180) < tol and
        abs(lat_range[0] - (-90)) < tol and
        abs(lat_range[1] - 90) < tol
    )

    # Shared color scale so both colorbars are directly comparable
    vmin = min(np.nanmin(earth_grid_acc_1), np.nanmin(earth_grid_acc_2))
    vmax = max(np.nanmax(earth_grid_acc_1), np.nanmax(earth_grid_acc_2))

    plot_data = [
        (axes[0], earth_grid_acc_1, plot_name_1),
        (axes[1], earth_grid_acc_2, plot_name_2),
    ]

    for ax, grid, sub_title in plot_data:
        if is_global:
            ax.set_global()  # Gives the oval/orthographic-style full-globe shape
        else:
            ax.set_extent([lon_range[0], lon_range[1], lat_range[0], lat_range[1]], crs=ccrs.PlateCarree())

        # Transform lon/lat Grid To Equal Earth Projection For Plotting
        mesh = ax.pcolormesh(
            lons, lats, grid,
            transform=ccrs.PlateCarree(),
            cmap="RdBu_r",
            shading="auto",
            vmin=vmin,
            vmax=vmax,
        )

        # Render Land Shapes & Borders
        ax.coastlines(resolution="50m", linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5)
        ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)

        # Define Colorbar (one per subplot, same vmin/vmax)
        cbar = plt.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05, shrink=0.8)
        cbar.set_label("Gravitational Acceleration [m/s\u00B2]", fontsize=12)

        ax.set_title(sub_title, fontsize=14)

    # Refine Plot Layout
    plt.tight_layout()

    # Export Plot
    file_path = os.path.join(output_dir, file_name)
    plt.savefig(file_path, dpi=300, bbox_inches="tight")



