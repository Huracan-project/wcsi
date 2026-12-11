from string import ascii_lowercase

from cartopy.crs import EqualEarth, PlateCarree
from matplotlib.colors import BoundaryNorm
import matplotlib.pyplot as plt
import numpy as np

from .trackplot import natures

natures = natures["wcsi"]


def main(
    densities,
    *,
    cmap="cividis",
    plot_order=("Vo", "Wk", "BC", "Tr", "MV", "Ot"),
    bounds=(1, 2, 5, 10, 15, 20, 30, 43),
):
    # Density by four different categories
    fig, axes = plt.subplots(
        3,
        2,
        sharex="all",
        sharey="all",
        figsize=(8, 7),
        subplot_kw=dict(projection=EqualEarth(central_longitude=180)),
    )
    norm = BoundaryNorm(boundaries=bounds, ncolors=256)
    axes = axes.flatten()

    for n, nature in enumerate(plot_order):
        d = densities.sel(nature=nature)
        print(nature, d.values.max())

        im = axes[n].pcolormesh(
            d.lon,
            d.lat,
            np.where(d.values == 0, np.nan, d.values),
            cmap=cmap,
            norm=norm,
            transform=PlateCarree(),
        )
        axes[n].coastlines()
        axes[n].gridlines()
        axes[n].set_title(f"{natures[nature][0]} ({int(d.values.sum())})")
        axes[n].text(0.05, 1.05, f"({ascii_lowercase[n]})", transform=axes[n].transAxes)

    fig.subplots_adjust(bottom=0.15)
    cbar_ax = fig.add_axes((0.1, 0.05, 0.8, 0.05))
    fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Number of points")

    return fig
