"""Classify IBTrACS tracks by wind intensification."""

import numpy as np
import pandas as pd

from wcsi import wcsi


VALID_NATURES = ("TS", "MX", "NR", "DS")
INELIGIBLE_TRACK_NATURES = ("ET", "SS")
MIN_CONSECUTIVE_POINTS = 4
FLAT_INTENSIFICATION_THRESHOLD = -0.01


def main(summary, ibtracs):
    """Return one row per IBTrACS track with its intensity classification."""
    summary = summary.loc[summary.id_ibtracs != ""].copy()

    track_ids = summary.id_ibtracs.unique()
    ibtracs = ibtracs[["track_id", "time", "wind", "nature"]].hrcn.sel_id(track_ids)

    return combine_summary(summary, classify_tracks(ibtracs, track_ids))


def combine_summary(summary, results):
    """Combine track classifications with the matching summary fields."""
    by_track = summary.groupby("id_ibtracs", as_index=False).agg(
        WCSI=("WCSI", "any"),
        ibtracs_nature=("ibtracs_nature", "first"),
        ibtracs_points_6h=("ibtracs_points_6h", "max"),
        ibtracs_category=("ibtracs_category", "max"),
    )
    return by_track.merge(results, on="id_ibtracs", how="left")


def classify_tracks(ibtracs, track_ids):
    """Prepare tracks, then classify TS and mixed-nature wind runs."""
    track_id, inverse = np.unique(ibtracs.track_id.values, return_inverse=True)

    valid_nature = np.isin(ibtracs.nature.values, VALID_NATURES)
    valid_wind = ibtracs.wind.notnull().values
    valid_nature_wind = valid_nature & valid_wind

    # Calculate longest run with valid data in each track
    # Runs with a TC-like nature
    nature_run, _ = consecutive_run_info(valid_nature, inverse, track_id)

    # Runs with a TC-like nature and valid wind data
    nature_wind_run, tc_like_segments = consecutive_run_info(
        valid_nature_wind, inverse, track_id
    )

    # Runs with a TC nature and valid_wind data
    _, tc_segments = consecutive_run_info(
        valid_wind & (ibtracs.nature == "TS"), inverse, track_id
    )

    # Try classifying
    intensity = ibtracs.wind.expand_dims(pressure=[850])

    # TC and intensifying
    istc = wcsi(
        tc_segments,
        relative_vorticity=intensity,
        vort_threshold=None,
        npoints=MIN_CONSECUTIVE_POINTS,
        filter_all=ibtracs.nature == "TS",
    )
    istc = np.unique(ibtracs.track_id[istc])

    istclike = wcsi(
        tc_like_segments,
        relative_vorticity=intensity,
        vort_threshold=None,
        npoints=MIN_CONSECUTIVE_POINTS,
        filter_all=np.isin(ibtracs.nature, VALID_NATURES),
    )
    istclike = np.unique(ibtracs.track_id[istclike])

    istclike_flat = wcsi(
        tc_like_segments,
        relative_vorticity=intensity,
        vort_threshold=None,
        intensification_threshold=FLAT_INTENSIFICATION_THRESHOLD,
        npoints=MIN_CONSECUTIVE_POINTS,
        filter_all=np.isin(ibtracs.nature, VALID_NATURES),
    )
    istclike_flat = np.unique(ibtracs.track_id[istclike_flat])

    # Save to dataframe
    results = pd.DataFrame(
        {
            "id_ibtracs": track_id,
            "nature_run_npoints": nature_run,
            "nature_wind_run_npoints": nature_wind_run,
        }
    )

    # Tracks not included in IBTrACS netcdf file due to 6-hourly data filtering
    missing = set(track_ids) - set(results.id_ibtracs)
    results = pd.concat(
        [
            results,
            pd.DataFrame(
                {
                    "id_ibtracs": track_id,
                    "nature_run_npoints": 0,
                    "nature_wind_run_npoints": 0,
                }
                for track_id in missing
            ),
        ],
        ignore_index=True,
    )

    results["istc"] = results.id_ibtracs.isin(istc)
    results["istclike"] = results.id_ibtracs.isin(istclike)
    results["istclike_flat"] = results.id_ibtracs.isin(istclike_flat)

    return results


def consecutive_run_info(valid, inverse, track_ids):
    """Return maximum run length per track and a unique ID for every run."""
    same_track = np.r_[False, inverse[1:] == inverse[:-1]]
    starts = valid & ~(np.r_[False, valid[:-1]] & same_track)

    run_number = np.cumsum(starts) - 1
    run_lengths = np.bincount(run_number[valid])
    run_tracks = inverse[np.flatnonzero(starts)]

    max_length = np.zeros(len(track_ids), dtype=int)
    np.maximum.at(max_length, run_tracks, run_lengths)

    return max_length, run_number
