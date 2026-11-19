"""Command-line interface for WCSI paper-data processing."""

from pathlib import Path

from cyclopts import App
import huracanpy
import pandas as pd

from wcsi.scripts import (
    apply_wcsi,
    combine_summaries,
    ibtracs_intensifying,
    ibtracs_subset,
    matched_lmi,
    statistics,
)
from wcsi.scripts.mslp import mask_duplicates


app = App(name="wcsi-data", help="Prepare and analyse WCSI paper data.")


def load_tracks(filename):
    """Load a track dataset from any format supported by huracanpy."""
    return huracanpy.load(str(filename))


@app.command(name="mask-duplicates")
def mask_duplicates_cli(filename_in: Path, filename_out: Path):
    tracks = mask_duplicates.main(load_tracks(filename_in))
    huracanpy.save(tracks, str(filename_out))


@app.command(name="apply-wcsi")
def apply_wcsi_cli(
    filename_in: Path,
    filename_out: Path,
    *,
    summary_file: Path,
):
    tracks, summary = apply_wcsi.main(load_tracks(filename_in))
    huracanpy.save(tracks, str(filename_out))
    summary.to_parquet(summary_file)


@app.command(name="ibtracs-subset")
def ibtracs_subset_cli(
    *,
    download_file: Path = Path("tmp.csv"),
    ibtracs_file: Path = Path("IBTrACS.nc"),
    summary_file: Path = Path("ibtracs_summary.parquet"),
    superbt_file: Path = Path("superbt.nc"),
):
    ibtracs = huracanpy.load(
        filename=str(download_file),
        source="ibtracs",
        ibtracs_subset="ALL",
        usecols=ibtracs_subset.usecols,
    )
    superbt = huracanpy.load(source="superbt")
    ibtracs, summary, superbt = ibtracs_subset.main(ibtracs, superbt)
    ibtracs.hrcn.save(str(ibtracs_file))
    summary.to_parquet(summary_file)
    superbt.hrcn.save(str(superbt_file))


@app.command(name="combine-summaries")
def combine_summaries_cli(
    *,
    data_path: Path = Path("."),
    output_file: Path | None = None,
):
    output_file = data_path / "WCSI_summary_all.parquet" if output_file is None else output_file
    summary = combine_summaries.main(
        load_tracks(data_path / "ERA5.nc"),
        load_tracks(data_path / "IBTrACS.nc"),
        pd.read_parquet(data_path / "ibtracs_summary.parquet"),
        pd.read_parquet(data_path / "ERA5.parquet"),
        huracanpy.load(
            str(data_path / "SyCLoPS_classified_ERA5_1940_2024_6hr.parquet"),
            rename=dict(tid="track_id"),
        ),
        load_tracks(data_path / "JRA3Q.nc"),
        load_tracks(data_path / "superbt.nc"),
        load_tracks(data_path / "ERA5_tcident.nc"),
        load_tracks(data_path / "ERA5_nolat-tcident.nc"),
    )
    summary.to_parquet(output_file)


@app.command(name="statistics")
def statistics_cli(
    *,
    data_path: Path = Path("."),
    output_path: Path | None = None,
):
    output_path = data_path if output_path is None else output_path
    output_path.mkdir(parents=True, exist_ok=True)
    outputs = statistics.main(
        pd.read_parquet(data_path / "WCSI_summary_all.parquet"),
        load_tracks(data_path / "IBTrACS.nc"),
        load_tracks(data_path / "ERA5.nc"),
        load_tracks(data_path / "JRA3Q.nc"),
        huracanpy.load(
            str(data_path / "SyCLoPS_classified_ERA5_1940_2024_6hr.parquet"),
            rename=dict(tid="track_id"),
        ),
    )
    for filename, table in outputs.items():
        table.to_csv(output_path / filename)


@app.command(name="matched-lmi")
def matched_lmi_cli(
    *,
    data_path: Path = Path("."),
    output_path: Path | None = None,
):
    output_path = data_path if output_path is None else output_path
    output_path.mkdir(parents=True, exist_ok=True)
    datasets = {
        "era5": load_tracks(data_path / "ERA5.nc"),
        "jra3q": load_tracks(data_path / "JRA3Q.nc"),
        "ecan": load_tracks(data_path / "ECMWF-OP-AN_TRACK.nc"),
    }
    matched, matched_superbt = matched_lmi.main(
        load_tracks(data_path / "IBTrACS.nc"),
        datasets,
        load_tracks(data_path / "superbt.nc"),
    )
    matched.to_parquet(output_path / "matched_lmi.parquet")
    matched_superbt.to_parquet(output_path / "matched_lmi_superbt.parquet")


@app.command(name="ibtracs-intensifying")
def ibtracs_intensifying_cli(
    *,
    summary_file: Path,
    tracks_file: Path,
    output_file: Path = Path("ibtracs_intensifying.csv"),
    plot_file: Path = Path("ibtracs_intensifying_sankey.pdf"),
    plot_file_2007: Path = Path("ibtracs_intensifying_sankey_2007-2024.pdf"),
    flowchart_file: Path = Path("ibtracs_intensifying_flowchart.pdf"),
    saved_summary: Path | None = None,
):
    summary = pd.read_parquet(summary_file)
    tracks = load_tracks(tracks_file)
    saved = pd.read_csv(saved_summary) if saved_summary is not None else None
    comparison, sankey, sankey_2007, flowchart = ibtracs_intensifying.main(
        summary, tracks, saved
    )
    comparison.to_csv(output_file, index=False)
    sankey.savefig(plot_file, bbox_inches="tight", dpi=300)
    sankey_2007.savefig(plot_file_2007, bbox_inches="tight", dpi=300)
    flowchart.savefig(flowchart_file, bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    app()
