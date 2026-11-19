"""Command-line interface for WCSI paper figures."""

from pathlib import Path

from cyclopts import App
import huracanpy
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from wcsi.plot import (
    density_by_category,
    density_by_nature_misses,
    era5_vs_jra3q,
    era5_vs_jra3q_structure,
    max_intensity_by_category,
    roebber,
    trackplot,
)


app = App(name="wcsi-plot", help="Create WCSI paper figures.")


def save_figure(figure, output):
    """Save and close a figure produced by a plotting library function."""
    figure.savefig(output)
    plt.close(figure)


@app.command(name="density-by-category")
def plot_density_by_category(
    *,
    summary: Path = Path("WCSI_summary_all.parquet"),
    tracks: Path = Path("ERA5.nc"),
    ibtracs: Path = Path("IBTrACS.nc"),
    cache: Path = Path("density_by_category.nc"),
    output: Path = Path("density_by_category.pdf"),
):
    densities = xr.open_dataarray(cache) if cache.exists() else None
    figure, densities = density_by_category.main(
        pd.read_parquet(summary),
        huracanpy.load(str(tracks)),
        huracanpy.load(str(ibtracs)),
        densities,
    )
    if not cache.exists():
        densities.to_netcdf(cache)
    save_figure(figure, output)


@app.command(name="density-by-nature-misses")
def plot_density_by_nature_misses(
    *,
    summary: Path = Path("WCSI_summary_all.parquet"),
    tracks: Path = Path("ERA5.nc"),
    ibtracs: Path = Path("IBTrACS.nc"),
    cache: Path = Path("density_by_nature.nc"),
    output: Path = Path("density_by_nature.pdf"),
):
    densities = xr.open_dataarray(cache) if cache.exists() else None
    figure, densities = density_by_nature_misses.main(
        pd.read_parquet(summary),
        huracanpy.load(str(tracks)),
        huracanpy.load(str(ibtracs)),
        densities,
    )
    if not cache.exists():
        densities.to_netcdf(cache)
    save_figure(figure, output)


@app.command(name="era5-vs-jra3q")
def plot_era5_vs_jra3q(
    *,
    summary: Path = Path("WCSI_summary_all.parquet"),
    matched_lmi: Path = Path("matched_lmi.parquet"),
    intensifying: Path = Path("ibtracs_intensifying.csv"),
    output: Path = Path("era5_vs_jra3q.pdf"),
):
    """Plot ERA5 and JRA3Q matching and intensity statistics."""
    summary_data = pd.read_parquet(summary)
    matched_lmi_data = pd.read_parquet(matched_lmi)
    intensifying_data = pd.read_csv(intensifying)
    figure = era5_vs_jra3q.main(
        summary_data, matched_lmi_data, intensifying_data
    )
    save_figure(figure, output)


@app.command(name="era5-vs-jra3q-structure")
def plot_era5_vs_jra3q_structure(
    *,
    summary: Path = Path("WCSI_summary_all.parquet"),
    matched_lmi: Path = Path("matched_lmi.parquet"),
    output: Path = Path("era5_vs_jra3q_structure.pdf"),
):
    """Plot matched ERA5 and JRA3Q cyclone-structure statistics."""
    summary_data = pd.read_parquet(summary)
    matched_lmi_data = pd.read_parquet(matched_lmi)
    matched_lmi_data = matched_lmi_data[
        (matched_lmi_data.id_jra3q != -1) & (matched_lmi_data.id_era5 != -1)
    ]

    ibtracs_ids = np.unique(
        summary_data[
            summary_data.WCSI & (summary_data.id_jra3q != -1)
        ].id_ibtracs
    )
    matched_lmi_data = matched_lmi_data[
        np.isin(matched_lmi_data.id_ibtracs, ibtracs_ids)
    ]
    figure = era5_vs_jra3q_structure.main(matched_lmi_data)
    save_figure(figure, output)


@app.command(name="max-intensity-by-category")
def plot_max_intensity_by_category(
    *,
    summary: Path = Path("WCSI_summary_all.parquet"),
    matched_lmi: Path = Path("matched_lmi.parquet"),
    matched_lmi_superbt: Path = Path("matched_lmi_superbt.parquet"),
    tracks: Path = Path("ERA5.nc"),
    output: Path = Path("max_intensity_by_category.pdf"),
):
    figure = max_intensity_by_category.main(
        pd.read_parquet(summary),
        pd.read_parquet(matched_lmi),
        pd.read_parquet(matched_lmi_superbt),
        huracanpy.load(str(tracks)),
    )
    save_figure(figure, output)


@app.command(name="roebber")
def plot_roebber(
    *,
    data: Path = Path("."),
    output: Path = Path("roebber.pdf"),
):
    filenames = [
        "WCSI_scores_1979-2024.csv",
        "WCSI_scores_invests_2007-2024.csv",
        *[
            f"WCSI_scores_{basin}_{suffix}.csv"
            for basin in ["WP", "EP", "NA", "NI", "SI", "SP"]
            for suffix in ["1979-2024", "invests_2007-2024"]
        ],
    ]
    scores = {filename: pd.read_csv(data / filename) for filename in filenames}
    save_figure(roebber.main(scores), output)


@app.command(name="trackplot")
def plot_tracks(
    reanalysis: Path = Path("ERA5.nc"),
    ibtracs: Path = Path("IBTrACS.nc"),
    superbt: Path = Path("superbt.nc"),
    summary: Path = Path("WCSI_summary_all.parquet"),
    reanalysis_label: str = "era5",
    output: Path = Path("."),
):
    # Plot commands are batch exporters and must also work on headless servers.
    mpl.use("Agg")

    figures = trackplot.main(
        huracanpy.load(str(reanalysis)),
        huracanpy.load(str(ibtracs)),
        huracanpy.load(str(superbt)),
        pd.read_parquet(summary),
        reanalysis_label,
    )
    for relative_path, figure in figures:
        filename = output / relative_path
        filename.parent.mkdir(parents=True, exist_ok=True)
        if not filename.exists():
            figure.savefig(filename)
        plt.close(figure)


if __name__ == "__main__":
    app()
