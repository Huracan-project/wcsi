"""Compute track densities for the WCSI matching categories."""

import numpy as np
import xarray as xr

from wcsi.summary import filters


def main(table, tracks, ibtracs):
    """Return densities for hits, misses, invests, and false alarms."""
    table = filters.year(table, 2007)
    hits, misses, false_alarms, invests = filters.categories(
        table, "WCSI", invests=True
    )

    track_ids = [np.unique(t.id_era5) for t in [hits, invests, false_alarms]]
    tracks = tracks.isel(record=tracks.nature == "TC")
    densities = xr.concat(
        [
            tracks.hrcn.sel_id(subset).hrcn.get_density(
                bin_size=5, method="line"
            )
            for subset in track_ids
        ],
        dim="subset",
    )

    ibtracs_ids = np.unique(misses.id_ibtracs)
    ibtracs = ibtracs.hrcn.sel_id(ibtracs_ids)
    ibtracs = ibtracs.isel(
        record=np.isin(ibtracs.nature, ["TS", "MX", "NR", "DS"])
    )
    misses_density = ibtracs.hrcn.get_density(bin_size=5, method="line")

    return xr.Dataset(
        data_vars=dict(
            density=xr.concat([densities, misses_density], dim="subset"),
            ntracks=(
                "subset",
                [len(ids) for ids in [*track_ids, ibtracs_ids]],
            ),
        ),
        coords=dict(subset=["Hits", "Invests", "False Alarms", "Misses"]),
    )
