"""Compute IBTrACS densities for misses by ERA5 track nature."""

import huracanpy
import numpy as np
import pandas as pd
import xarray as xr

from wcsi.plot.trackplot import natures as nature_labels
from wcsi.summary import filters


NATURES = nature_labels["wcsi"]


def main(table, tracks, ibtracs, subset="hits"):
    """Return missed-storm densities grouped by nearby ERA5 nature."""
    table = filters.year(table, 2007)
    tables = filters.categories(table, "WCSI", invests=True)

    if subset == "misses":
        table = tables[1]
    elif subset == "hits":
        table = tables[0]

    tracks = tracks.hrcn.sel_id(np.unique(table.id_era5))

    ibtracs = ibtracs.hrcn.sel_id(table.id_ibtracs)
    ibtracs = ibtracs.isel(record=ibtracs.nature == "TS")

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
    for nature in NATURES:
        df = merged[merged.nature == nature]
        densities.append(
            huracanpy.calc.density(
                df.lon_x, df.lat_x, bin_size=5, lon_range=(-180, 180)
            )
        )

    if subset == "misses":
        ibtracs = ibtracs.hrcn.sel_id(table[table.id_era5 == -1].id_ibtracs)
        densities.append(ibtracs.hrcn.get_density(bin_size=5, lon_range=(-180, 180)))

        return xr.concat(densities, dim="nature").assign_coords(nature=[*NATURES, "NA"])

    else:
        return xr.concat(densities, dim="nature").assign_coords(nature=[*NATURES])
