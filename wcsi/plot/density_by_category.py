from string import ascii_lowercase

from cartopy.crs import EqualEarth, PlateCarree
from matplotlib.colors import BoundaryNorm
import matplotlib.pyplot as plt
import numpy as np

titles = ["Hits", "Misses", "Invests", "False Alarms"]

def main(
    densities,
    *,
    cmap="cividis",
    bounds=(0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.145),
):
    # Density by four different categories
    fig, axes = plt.subplots(
        2,
        2,
        sharex="all",
        sharey="all",
        figsize=(8, 5),
        subplot_kw=dict(projection=EqualEarth(central_longitude=180)),
    )
    norm = BoundaryNorm(boundaries=bounds, ncolors=256)
    axes = axes.flatten()

    for n, title in enumerate(titles):
        d = densities.sel(subset=title)
        values = np.where(d.density == 0, np.nan, d.density / d.ntracks)
        print(np.nanmin(values), np.nanmax(values))

        im = axes[n].pcolormesh(
            d.lon,
            d.lat,
            values,
            cmap=cmap,
            norm=norm,
            transform=PlateCarree(),
        )
        axes[n].coastlines()
        axes[n].gridlines()
        axes[n].set_title(f"{title}\n{d.ntracks.values[()]} tracks")
        axes[n].text(0.05, 1.05, f"({ascii_lowercase[n]})", transform=axes[n].transAxes)

    fig.subplots_adjust(bottom=0.15)
    cbar_ax = fig.add_axes((0.1, 0.05, 0.8, 0.05))
    fig.colorbar(
        im, cax=cbar_ax, orientation="horizontal", label="Number of tracks (normalised)"
    )

    return fig
