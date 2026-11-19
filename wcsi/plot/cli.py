"""Command-line interface for WCSI paper figures."""

from pathlib import Path

from cyclopts import App
import huracanpy
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

# Plot commands are batch exporters and must also work on headless servers.
mpl.use("Agg")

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


def save_figure(figure, output_file):
    """Save and close a figure produced by a plotting library function."""
    figure.savefig(output_file)
    plt.close(figure)


@app.command(name="density-by-category")
def plot_density_by_category(
    *,
    summary_file: Path = Path("WCSI_summary_all.parquet"),
    tracks_file: Path = Path("ERA5.nc"),
    ibtracs_file: Path = Path("IBTrACS.nc"),
    cache_file: Path = Path("density_by_category.nc"),
    output_file: Path = Path("density_by_category.pdf"),
):
    densities = xr.open_dataarray(cache_file) if cache_file.exists() else None
    figure, densities = density_by_category.main(
        pd.read_parquet(summary_file),
        huracanpy.load(str(tracks_file)),
        huracanpy.load(str(ibtracs_file)),
        densities,
    )
    if not cache_file.exists():
        densities.to_netcdf(cache_file)
    save_figure(figure, output_file)


@app.command(name="density-by-nature-misses")
def plot_density_by_nature_misses(
    *,
    summary_file: Path = Path("WCSI_summary_all.parquet"),
    tracks_file: Path = Path("ERA5.nc"),
    ibtracs_file: Path = Path("IBTrACS.nc"),
    cache_file: Path = Path("density_by_nature.nc"),
    output_file: Path = Path("density_by_nature.pdf"),
):
    densities = xr.open_dataarray(cache_file) if cache_file.exists() else None
    figure, densities = density_by_nature_misses.main(
        pd.read_parquet(summary_file),
        huracanpy.load(str(tracks_file)),
        huracanpy.load(str(ibtracs_file)),
        densities,
    )
    if not cache_file.exists():
        densities.to_netcdf(cache_file)
    save_figure(figure, output_file)


@app.command(name="era5-vs-jra3q")
def plot_era5_vs_jra3q(
    *,
    summary_file: Path = Path("WCSI_summary_all.parquet"),
    matched_lmi_file: Path = Path("matched_lmi.parquet"),
    intensifying_file: Path = Path("ibtracs_intensifying.csv"),
    output_file: Path = Path("era5_vs_jra3q.pdf"),
):
    """Plot ERA5 and JRA3Q matching and intensity statistics."""
    summary = pd.read_parquet(summary_file)
    matched_lmi = pd.read_parquet(matched_lmi_file)
    intensifying = pd.read_csv(intensifying_file)
    figure = era5_vs_jra3q.main(summary, matched_lmi, intensifying)
    save_figure(figure, output_file)


@app.command(name="era5-vs-jra3q-structure")
def plot_era5_vs_jra3q_structure(
    *,
    summary_file: Path = Path("WCSI_summary_all.parquet"),
    matched_lmi_file: Path = Path("matched_lmi.parquet"),
    output_file: Path = Path("era5_vs_jra3q_structure.pdf"),
):
    """Plot matched ERA5 and JRA3Q cyclone-structure statistics."""
    summary = pd.read_parquet(summary_file)
    matched_lmi = pd.read_parquet(matched_lmi_file)
    matched_lmi = matched_lmi[
        (matched_lmi.id_jra3q != -1) & (matched_lmi.id_era5 != -1)
    ]

    ibtracs_ids = np.unique(
        summary[summary.WCSI & (summary.id_jra3q != -1)].id_ibtracs
    )
    matched_lmi = matched_lmi[np.isin(matched_lmi.id_ibtracs, ibtracs_ids)]
    figure = era5_vs_jra3q_structure.main(matched_lmi)
    save_figure(figure, output_file)


@app.command(name="max-intensity-by-category")
def plot_max_intensity_by_category(
    *,
    summary_file: Path = Path("WCSI_summary_all.parquet"),
    matched_lmi_file: Path = Path("matched_lmi.parquet"),
    matched_lmi_superbt_file: Path = Path("matched_lmi_superbt.parquet"),
    tracks_file: Path = Path("ERA5.nc"),
    output_file: Path = Path("max_intensity_by_category.pdf"),
):
    figure = max_intensity_by_category.main(
        pd.read_parquet(summary_file),
        pd.read_parquet(matched_lmi_file),
        pd.read_parquet(matched_lmi_superbt_file),
        huracanpy.load(str(tracks_file)),
    )
    save_figure(figure, output_file)


@app.command(name="roebber")
def plot_roebber(
    *,
    data_path: Path = Path("."),
    output_file: Path = Path("roebber.pdf"),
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
    scores = {filename: pd.read_csv(data_path / filename) for filename in filenames}
    save_figure(roebber.main(scores), output_file)


@app.command(name="trackplot")
def plot_tracks(
    data_path: Path = Path("."),
    reanalysis_fname: str = "ERA5.nc",
    ibtracs_fname: str = "IBTrACS.nc",
    superbt_fname: str = "superbt.nc",
    summary_fname: str = "WCSI_summary_all.parquet",
    reanalysis_label: str = "era5",
    plot_path: Path = Path("."),
):
    figures = trackplot.main(
        huracanpy.load(str(data_path / reanalysis_fname)),
        huracanpy.load(str(data_path / ibtracs_fname)),
        huracanpy.load(str(data_path / superbt_fname)),
        pd.read_parquet(data_path / summary_fname),
        reanalysis_label,
    )
    for relative_path, figure in figures:
        filename = plot_path / relative_path
        filename.parent.mkdir(parents=True, exist_ok=True)
        if not filename.exists():
            figure.savefig(filename)
        plt.close(figure)


if __name__ == "__main__":
    app()
