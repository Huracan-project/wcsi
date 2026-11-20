from string import ascii_lowercase

from cartopy.crs import EqualEarth, PlateCarree
import huracanpy
from matplotlib.colors import BoundaryNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from wcsi.summary import filters

titles = ["Vortex", "Weak", "Baroclinic", "Trough", "Mid-Level", "Other"]
natures = ["Vo", "Wk", "BC", "Tr", "MV", "Ot"]

bounds = [0, 1, 2, 5, 10, 20, 30, 40, 41]
norm = BoundaryNorm(boundaries=bounds, ncolors=256)


def main(
    table,
    tracks,
    ibtracs,
    densities=None,
):
    if densities is None:
        table = filters.year(table, 2007)

        _hits, misses, _false_alarms, _invests = filters.categories(
            table, "WCSI", invests=True
        )
        tracks = tracks.hrcn.sel_id(np.unique(misses.id_era5))

        ibtracs = ibtracs.hrcn.sel_id(misses.id_ibtracs)
        ibtracs = ibtracs.isel(record=np.isin(ibtracs.nature, ["TS", "MX", "NR", "DS"]))

        df_ibtracs = ibtracs[["track_id", "lon", "lat", "time"]].to_dataframe()
        df_era5 = tracks[["track_id", "lon", "lat", "time", "nature"]].to_dataframe()

        merged = pd.merge(df_ibtracs, df_era5, on="time").drop_duplicates()
        merged["dist"] = (
            huracanpy.calc.distance(
                merged.lon_x,
                merged.lat_x,
                merged.lon_y,
                merged.lat_y,
                method="geod",
            )
            * 1e-3
        )
        merged = (
            merged[merged.dist <= 444]
            .sort_values(["track_id_x", "time", "dist"])
            .drop_duplicates(["track_id_x", "time"])
        )

        densities = []
        for nature in natures:
            df = merged[merged.nature == nature]
            densities.append(
                huracanpy.calc.density(
                    df.lon_x, df.lat_x, bin_size=5, lon_range=(-180, 180)
                )
            )

        ibtracs = ibtracs.hrcn.sel_id(misses[misses.id_era5 == -1].id_ibtracs)
        densities.append(ibtracs.hrcn.get_density(bin_size=5, lon_range=(-180, 180)))

        densities = xr.concat(densities, dim="subset")

    # Density by four different categories
    fig, axes = plt.subplots(
        3,
        2,
        sharex="all",
        sharey="all",
        figsize=(8, 7),
        subplot_kw=dict(projection=EqualEarth()),
    )

    axes = axes.flatten()

    for n in range(6):
        d = densities.sel(subset=n)
        print(d.max())

        im = axes[n].pcolormesh(
            d.lon,
            d.lat,
            d,
            cmap="cubehelix_r",
            norm=norm,
            transform=PlateCarree(),
        )
        axes[n].coastlines()
        axes[n].gridlines()
        axes[n].set_title(f"{titles[n]} ({int(d.values.sum())})")
        axes[n].text(0.05, 1.05, f"({ascii_lowercase[n]})", transform=axes[n].transAxes)

    fig.subplots_adjust(bottom=0.15)
    cbar_ax = fig.add_axes((0.1, 0.05, 0.8, 0.05))
    fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Number of points")

    return fig, densities
