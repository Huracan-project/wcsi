from string import ascii_lowercase

from cartopy.crs import EqualEarth, PlateCarree
from matplotlib.colors import BoundaryNorm
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from wcsi.summary import filters

titles = ["Hits", "Misses", "Invests", "False Alarms"]

bounds = np.arange(0, 0.11, 0.01)
norm = BoundaryNorm(boundaries=bounds, ncolors=256)


def main(
    table,
    tracks,
    ibtracs,
    densities=None,
):
    table = filters.year(table, 2007)

    hits, misses, false_alarms, invests = filters.categories(
        table, "WCSI", invests=True
    )

    track_ids = [np.unique(t.id_era5) for t in [hits, invests, false_alarms]]
    ib_ids = np.unique(misses.id_ibtracs)

    if densities is None:
        tracks = tracks.isel(record=tracks.nature == "TC")
        densities = get_densities(track_ids, tracks)

        ibtracs = ibtracs.hrcn.sel_id(ib_ids)
        ibtracs = ibtracs.isel(record=np.isin(ibtracs.nature, ["TS", "MX", "NR", "DS"]))
        d = ibtracs.hrcn.get_density(bin_size=5, method="line")

        densities = xr.concat(
            [densities[0], d, densities[1], densities[2]], dim="subset"
        )

    track_ids.insert(1, ib_ids)


    # Density by four different categories
    fig, axes = plt.subplots(
        2,
        2,
        sharex="all",
        sharey="all",
        figsize=(8, 5),
        subplot_kw=dict(projection=EqualEarth()),
    )

    axes = axes.flatten()

    for n in range(4):
        d = densities.sel(subset=n) / len(track_ids[n])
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
        axes[n].set_title(titles[n] + f"\n{len(track_ids[n])} tracks")
        axes[n].text(0.05, 0.95, f"({ascii_lowercase[n]})", transform=axes[n].transAxes)

    axes[1].set_title(titles[1] + f"\n{len(ib_ids)} tracks")

    fig.subplots_adjust(bottom=0.15)
    cbar_ax = fig.add_axes((0.1, 0.05, 0.8, 0.05))
    fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Number of tracks")

    return fig, densities


def get_densities(subsets, tracks):
    return xr.concat(
        [
            tracks.hrcn.sel_id(subset).hrcn.get_density(bin_size=5, method="line")
            for subset in subsets
        ],
        dim="subset",
    )
