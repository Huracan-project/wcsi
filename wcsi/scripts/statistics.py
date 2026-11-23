"""
Calculate summary statistics for different subsets of tracks

Statistics
    - Hits, Misses, False Alarms (invests)
    - Probability of Detection, False alarm rate, critical success index
        - Add uncertainty from binomial distribution
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from wcsi.summary import filters

def main(summary, ibtracs, era5, jra3q, syclops):
    outputs = {}
    stats = _main(summary, start_year=1979, invests=False)
    outputs["WCSI_scores_1979-2024.csv"] = stats
    stats = _main(summary, start_year=2007, invests=True)
    outputs["WCSI_scores_invests_2007-2024.csv"] = stats

    era5 = era5.hrcn.sel_id(summary.id_era5.unique())
    era5_basin = era5.basin.values
    era5_track_id = era5.track_id.values
    era5.close()
    del era5

    jra3q = jra3q.hrcn.sel_id(summary.id_jra3q.unique())
    jra3q_basin = jra3q.basin.values
    jra3q_track_id = jra3q.track_id.values
    jra3q.close()
    del jra3q

    syclops = syclops.hrcn.sel_id(np.unique(summary.id_syclops))
    syclops_basin = syclops.hrcn.get_basin(convention="ibtracs").values
    syclops_track_id = syclops.track_id.values
    syclops.close()
    del syclops

    for basin in ["NA", "WP", "EP", "NI", "SI", "SP"]:
        print("\n", basin)
        ibtracs_ids = np.unique(ibtracs.track_id[ibtracs.basin == basin])
        era5_ids = np.unique(era5_track_id[era5_basin == basin])
        jra3q_ids = np.unique(jra3q_track_id[jra3q_basin == basin])
        syclops_ids = np.unique(syclops_track_id[syclops_basin == basin])

        notibtracs = summary.id_ibtracs == ""
        summary_ = summary[
            np.isin(summary.id_ibtracs, ibtracs_ids)
            | (np.isin(summary.id_era5, era5_ids) & notibtracs)
            | (np.isin(summary.id_jra3q, jra3q_ids) & notibtracs)
            | (np.isin(summary.id_syclops, syclops_ids) & notibtracs)
        ]
        stats = _main(summary_, start_year=1979, invests=False)
        outputs[f"WCSI_scores_{basin}_1979-2024.csv"] = stats
        stats = _main(summary_, start_year=2007, invests=True)
        outputs[f"WCSI_scores_{basin}_invests_2007-2024.csv"] = stats

    # Repeat for IBTrACS >= 34kts
    summary_ = summary.copy()
    summary_.loc[~(summary_.ibtracs_category > -1), "id_ibtracs"] = ""
    outputs["WCSI_scores_34kts_1979-2024.csv"] = _main(
        summary_, start_year=1979, invests=False
    )

    # IBTrACS < 34 kts
    outputs["WCSI_scores_weak_1979-2024.csv"] = _main(
        summary[summary_.ibtracs_category == -1], start_year=1979, invests=False
    )

    # IBTrACS no valid wind data
    outputs["WCSI_scores_nowind_1979-2024.csv"] = _main(
        summary[summary_.ibtracs_category.isnull()], start_year=1979, invests=False
    )
    return outputs


def _main(
    summary,
    start_year,
    invests=False,
    subsets=("all", "H2017_nolat", "H2017", "WCS", "WCSI"),
):
    summary = filters.year(summary, start_year)

    tracks = ["era5", "jra3q", "syclops"]

    total = summary[summary.id_ibtracs != ""].id_ibtracs.nunique()

    stats = []
    print(start_year)
    for name in tracks:
        print(name)
        table = summary[(summary.id_ibtracs != "") | (summary[f"id_{name}"] != -1)]
        if name == "era5":
            for subset in subsets:
                print(subset)

                if subset == "all":
                    table_ = table
                else:
                    table_ = table[table[subset]]

                row = get_stats(table_, total, name, invests=invests)
                row["subset"] = f"era5_{subset}"
                stats.append(row)
        else:
            row = get_stats(table, total, name, invests=invests)
            row["subset"] = name
            stats.append(row)

    print()

    return pd.DataFrame(stats)


def get_stats(table, total, label, invests=False):

    matches = table[(table[f"id_{label}"] != -1) & (table.id_ibtracs != "")]

    # Total numbers
    hit = matches.id_ibtracs.nunique()
    miss = total - hit
    fa = table.loc[
        (table[f"id_{label}"] != -1) & (table.id_ibtracs == ""), f"id_{label}"
    ].nunique()

    stats = dict(
        hit=hit,
        miss=miss,
        false_alarm=fa,
    )

    # Scores
    statistic_with_errors(stats, "pod", hit, total)
    statistic_with_errors(stats, "far", fa, hit + fa)
    statistic_with_errors(stats, "csi", hit, total + fa)

    if invests:
        invest = table.loc[
            (table[f"id_superbt_{label}"] != "") & (table.id_ibtracs == ""),
            f"id_{label}",
        ].nunique()
        stats["invest"] = invest
        statistic_with_errors(stats, "far_invest", fa - invest, hit + fa - invest)
        statistic_with_errors(stats, "csi_invest", hit, total + fa - invest)

    return stats


def statistic_with_errors(stats, label, x, y):
    ci = binomtest(x, y).proportion_ci()
    stats[label] = x / y
    stats[f"{label}_low"] = ci.low
    stats[f"{label}_high"] = ci.high
