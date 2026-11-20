import numpy as np

from wcsi import wcsi, nature, summary

kws = dict(
    npoints=4,
    b_threshold=15,
    vtl_threshold=0,
    vtu_threshold=0,
    vort_threshold=6,
    vort_warm_core_threshold=None,
    intensification_threshold=0,
    coherent=False,
    filter_size=5,
)


def main(
    tracks,
):
    # If lon/lat associated with MSLP are NaN then no genuine minima was identified
    closed_mslp = ~np.isnan(tracks.mslp_min.values)

    # Apply WCSI without the intensification criterion
    print("WCS")
    tracks["wcs"] = (
        "record",
        wcsi(
            track_id=tracks.track_id,
            cps_b=tracks.cps_b,
            cps_vtl=tracks.cps_vtl,
            cps_vtu=tracks.cps_vtu,
            relative_vorticity=tracks.relative_vorticity,
            filter_all=closed_mslp,
            filter_any=None,
            **(kws | dict(intensification_threshold=None)),
        ),
    )

    print("WCSI")
    tracks["wcsi"] = (
        "record",
        wcsi(
            track_id=tracks.track_id,
            cps_b=tracks.cps_b,
            cps_vtl=tracks.cps_vtl,
            cps_vtu=tracks.cps_vtu,
            relative_vorticity=tracks.relative_vorticity,
            filter_all=closed_mslp,
            filter_any=None,
            **kws,
        ),
    )

    print("Add nature")
    kws_nature = kws.copy()
    for key in [
        "npoints",
        "vort_warm_core_threshold",
        "intensification_threshold",
        "coherent",
    ]:
        del kws_nature[key]
    kws_nature["min_count"] = kws["npoints"]

    tracks["nature"] = (
        "record",
        nature(
            track_id=tracks.track_id,
            b=tracks.cps_b,
            vtl=tracks.cps_vtl,
            vtu=tracks.cps_vtu,
            vortex=~closed_mslp,
            wcsi=tracks.wcsi,
            vorticity=tracks.relative_vorticity.sel(pressure=850),
            **kws_nature,
        ),
    )

    print("Generating summary")
    table = summary.generate(
        tracks.track_id, tracks.time, tracks.lon, tracks.lat, tracks.wcsi
    )

    track_ids = np.unique(tracks.track_id[tracks.wcs])
    table["WCS"] = np.isin(table.track_id, track_ids)

    return tracks, table
