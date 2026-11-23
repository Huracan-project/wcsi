"""Command-line interface for WCSI paper-data processing."""

from pathlib import Path

from cyclopts import App
import huracanpy
import pandas as pd

from wcsi.scripts import (
    apply_wcsi,
    combine_summaries,
    density_by_category,
    density_by_nature_misses,
    ibtracs_intensifying,
    ibtracs_subset,
    matched_lmi,
    statistics,
)
from wcsi.scripts.mslp import mask_duplicates


app = App(name="wcsi-data", help="Prepare and analyse WCSI paper data.")


def save_tracks(tracks, filename, *, source=None):
    """Save tracks, using an atomic replacement when updating the input file."""
    filename = Path(filename)
    if source is None or filename.resolve() != Path(source).resolve():
        huracanpy.save(tracks, str(filename))
        return

    temporary = filename.with_name(f".{filename.stem}.tmp{filename.suffix}")
    huracanpy.save(tracks, str(temporary))
    tracks.close()
    temporary.replace(filename)


@app.command(name="density-by-category")
def density_by_category_cli(
    *,
    summary: Path = Path("WCSI_summary_all.parquet"),
    tracks: Path = Path("ERA5.nc"),
    ibtracs: Path = Path("IBTrACS.nc"),
    output: Path = Path("density_by_category.nc"),
):
    densities = density_by_category.main(
        pd.read_parquet(summary),
        huracanpy.load(str(tracks)),
        huracanpy.load(str(ibtracs)),
    )
    densities.to_netcdf(output)


@app.command(name="density-by-nature")
def density_by_nature_misses_cli(
    *,
    summary: Path = Path("WCSI_summary_all.parquet"),
    tracks: Path = Path("ERA5.nc"),
    ibtracs: Path = Path("IBTrACS.nc"),
    output: Path = Path("density_by_nature.nc"),
):
    densities = density_by_nature_misses.main(
        pd.read_parquet(summary),
        huracanpy.load(str(tracks)),
        huracanpy.load(str(ibtracs)),
    )
    densities.to_netcdf(output)


@app.command(name="mask-duplicates")
def mask_duplicates_cli(source: Path, output: Path):
    tracks = mask_duplicates.main(huracanpy.load(str(source)))
    save_tracks(tracks, output, source=source)


@app.command(name="apply-wcsi")
def apply_wcsi_cli(
    source: Path,
    output: Path,
    *,
    summary: Path,
):
    tracks, table = apply_wcsi.main(huracanpy.load(str(source)))
    save_tracks(tracks, output, source=source)
    table.to_parquet(summary)


@app.command(name="ibtracs-subset")
def ibtracs_subset_cli(
    *,
    download: Path = Path("tmp.csv"),
    ibtracs: Path = Path("IBTrACS.nc"),
    summary: Path = Path("ibtracs_summary.parquet"),
    superbt: Path = Path("superbt.nc"),
):
    ibtracs_data = huracanpy.load(
        filename=str(download),
        source="ibtracs",
        ibtracs_subset="ALL",
        usecols=ibtracs_subset.usecols,
    )
    superbt_data = huracanpy.load(source="superbt")
    ibtracs_data, table, superbt_data = ibtracs_subset.main(
        ibtracs_data, superbt_data
    )
    ibtracs_data.hrcn.save(str(ibtracs))
    table.to_parquet(summary)
    superbt_data.hrcn.save(str(superbt))


@app.command(name="combine-summaries")
def combine_summaries_cli(
    *,
    era5: Path = Path("ERA5.nc"),
    era5_summary: Path = Path("ERA5.parquet"),
    jra3q: Path = Path("JRA3Q.nc"),
    ibtracs: Path = Path("IBTrACS.nc"),
    ibtracs_summary: Path = Path("ibtracs_summary.parquet"),
    superbt: Path = Path("superbt.nc"),
    syclops: Path = Path("SyCLoPS_classified_ERA5_1940_2024_6hr.parquet"),
    era5_tcident: Path = Path("ERA5_tcident.nc"),
    era5_nolat_tcident: Path = Path("ERA5_nolat-tcident.nc"),
    output: Path = Path("WCSI_summary_all.parquet"),
):
    table = combine_summaries.main(
        huracanpy.load(str(era5)),
        huracanpy.load(str(ibtracs)),
        pd.read_parquet(ibtracs_summary),
        pd.read_parquet(era5_summary),
        huracanpy.load(str(syclops), rename=dict(tid="track_id")),
        huracanpy.load(str(jra3q)),
        huracanpy.load(str(superbt)),
        huracanpy.load(str(era5_tcident)),
        huracanpy.load(str(era5_nolat_tcident)),
    )
    table.to_parquet(output)


@app.command(name="statistics")
def statistics_cli(
    *,
    summary: Path = Path("WCSI_summary_all.parquet"),
    ibtracs: Path = Path("IBTrACS.nc"),
    era5: Path = Path("ERA5.nc"),
    jra3q: Path = Path("JRA3Q.nc"),
    syclops: Path = Path("SyCLoPS_classified_ERA5_1940_2024_6hr.parquet"),
    output: Path = Path("."),
):
    output.mkdir(parents=True, exist_ok=True)
    outputs = statistics.main(
        pd.read_parquet(summary),
        huracanpy.load(str(ibtracs)),
        huracanpy.load(str(era5)),
        huracanpy.load(str(jra3q)),
        huracanpy.load(str(syclops), rename=dict(tid="track_id")),
    )
    for filename, table in outputs.items():
        table.to_csv(output / filename)


@app.command(name="matched-lmi")
def matched_lmi_cli(
    *,
    ibtracs: Path = Path("IBTrACS.nc"),
    superbt: Path = Path("superbt.nc"),
    era5: Path = Path("ERA5.nc"),
    jra3q: Path = Path("JRA3Q.nc"),
    ecmwf: Path = Path("ECMWF-OP-AN_TRACK.nc"),
    output: Path = Path("."),
):
    output.mkdir(parents=True, exist_ok=True)
    datasets = {
        "era5": huracanpy.load(str(era5)),
        "jra3q": huracanpy.load(str(jra3q)),
        "ecan": huracanpy.load(str(ecmwf)),
    }
    matched, matched_superbt = matched_lmi.main(
        huracanpy.load(str(ibtracs)),
        datasets,
        huracanpy.load(str(superbt)),
    )
    matched.to_parquet(output / "matched_lmi.parquet")
    matched_superbt.to_parquet(output / "matched_lmi_superbt.parquet")


@app.command(name="ibtracs-intensifying")
def ibtracs_intensifying_cli(
    *,
    summary: Path,
    tracks: Path,
    output: Path = Path("ibtracs_intensifying.csv"),
    plot: Path = Path("ibtracs_intensifying_sankey.pdf"),
    plot_2007: Path = Path("ibtracs_intensifying_sankey_2007-2024.pdf"),
    flowchart: Path = Path("ibtracs_intensifying_flowchart.pdf"),
    saved_summary: Path | None = None,
):
    summary_data = pd.read_parquet(summary)
    tracks_data = huracanpy.load(str(tracks))
    saved = pd.read_csv(saved_summary) if saved_summary is not None else None
    comparison, sankey, sankey_2007, flow = ibtracs_intensifying.main(
        summary_data, tracks_data, saved
    )
    comparison.to_csv(output, index=False)
    sankey.savefig(plot, bbox_inches="tight", dpi=300)
    sankey_2007.savefig(plot_2007, bbox_inches="tight", dpi=300)
    flow.savefig(flowchart, bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    app()
