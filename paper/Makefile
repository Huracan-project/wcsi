# Reproducible data and figure workflow for the WCSI paper.
#
# Run `make help` for the main targets and configurable source paths.

SHELL := /bin/bash
.DELETE_ON_ERROR:

PAPER_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PROJECT_ROOT := $(abspath $(PAPER_DIR)/..)
DATA_DIR := $(PAPER_DIR)/data
FIGURE_DIR := $(PAPER_DIR)/figures
MPLCONFIGDIR := $(PAPER_DIR)/.matplotlib

RUN_ENV = env PYTHONPATH="$(PROJECT_ROOT):$(PYTHONPATH)" MPLCONFIGDIR="$(MPLCONFIGDIR)"
DATA_CLI = $(RUN_ENV) wcsi-data
PLOT_CLI = $(RUN_ENV) wcsi-plot

# Raw track files.
ERA5_TRACKS_SOURCE ?=
JRA3Q_TRACKS_SOURCE ?=

# Additional inputs required by combine_summaries and matched_lmi.
ERA5_TCIDENT_SOURCE ?=
ERA5_NOLAT_TCIDENT_SOURCE ?=
SYCLOPS_SOURCE ?=
ECMWF_SOURCE ?=

ERA5_MASKED := $(DATA_DIR)/ERA5_masked.nc
ERA5_NC := $(DATA_DIR)/ERA5.nc
ERA5_SUMMARY := $(DATA_DIR)/ERA5.parquet
JRA3Q_MASKED := $(DATA_DIR)/JRA3Q_masked.nc
JRA3Q_NC := $(DATA_DIR)/JRA3Q.nc
JRA3Q_SUMMARY := $(DATA_DIR)/JRA3Q.parquet

IBTRACS_NC := $(DATA_DIR)/IBTrACS.nc
IBTRACS_SUMMARY := $(DATA_DIR)/ibtracs_summary.parquet
SUPERBT_NC := $(DATA_DIR)/superbt.nc
COMBINED_SUMMARY := $(DATA_DIR)/WCSI_summary_all.parquet
MATCHED_LMI := $(DATA_DIR)/matched_lmi.parquet
MATCHED_LMI_SUPERBT := $(DATA_DIR)/matched_lmi_superbt.parquet
INTENSIFYING := $(DATA_DIR)/ibtracs_intensifying.csv

ERA5_TCIDENT := $(DATA_DIR)/ERA5_tcident.nc
ERA5_NOLAT_TCIDENT := $(DATA_DIR)/ERA5_nolat-tcident.nc
SYCLOPS := $(DATA_DIR)/SyCLoPS_classified_ERA5_1940_2024_6hr.parquet
ECMWF := $(DATA_DIR)/ECMWF-OP-AN_TRACK.nc

BASINS := NA WP EP NI SI SP
SCORE_FILES := \
	$(DATA_DIR)/WCSI_scores_1979-2024.csv \
	$(DATA_DIR)/WCSI_scores_invests_2007-2024.csv \
	$(foreach basin,$(BASINS),$(DATA_DIR)/WCSI_scores_$(basin)_1979-2024.csv) \
	$(foreach basin,$(BASINS),$(DATA_DIR)/WCSI_scores_$(basin)_invests_2007-2024.csv) \
	$(DATA_DIR)/WCSI_scores_34kts_1979-2024.csv \
	$(DATA_DIR)/WCSI_scores_weak_1979-2024.csv \
	$(DATA_DIR)/WCSI_scores_nowind_1979-2024.csv

SANKEY_FIGURES := \
	$(FIGURE_DIR)/ibtracs_intensifying_sankey.pdf \
	$(FIGURE_DIR)/ibtracs_intensifying_sankey_2007-2024.pdf \
	$(FIGURE_DIR)/ibtracs_intensifying_flowchart.pdf

STATIC_FIGURES := \
	$(FIGURE_DIR)/density_by_category.pdf \
	$(FIGURE_DIR)/density_by_nature.pdf \
	$(FIGURE_DIR)/era5_vs_jra3q.pdf \
	$(FIGURE_DIR)/era5_vs_jra3q_structure.pdf \
	$(FIGURE_DIR)/max_intensity_by_category.pdf \
	$(FIGURE_DIR)/roebber.pdf \
	$(SANKEY_FIGURES)

.PHONY: all data figures trackplots remote-tracks downloads help clean-figures

all: figures

data: $(COMBINED_SUMMARY) $(SCORE_FILES) $(MATCHED_LMI) \
	$(MATCHED_LMI_SUPERBT) $(INTENSIFYING)

figures: $(STATIC_FIGURES) trackplots

remote-tracks: $(ERA5_NC) $(ERA5_SUMMARY) $(JRA3Q_NC) $(JRA3Q_SUMMARY)

downloads: $(IBTRACS_NC) $(IBTRACS_SUMMARY) $(SUPERBT_NC)

$(DATA_DIR) $(FIGURE_DIR) $(MPLCONFIGDIR):
	mkdir -p "$@"

$(ERA5_NC) $(ERA5_SUMMARY) &: $(ERA5_MASKED) | $(DATA_DIR) $(MPLCONFIGDIR)
	$(DATA_CLI) apply-wcsi "$(ERA5_MASKED)" "$(ERA5_NC)" \
		--summary-file "$(ERA5_SUMMARY)"

$(JRA3Q_NC) $(JRA3Q_SUMMARY) &: $(JRA3Q_MASKED) | $(DATA_DIR) $(MPLCONFIGDIR)
	$(DATA_CLI) apply-wcsi "$(JRA3Q_MASKED)" "$(JRA3Q_NC)" \
		--summary-file "$(JRA3Q_SUMMARY)"

$(ERA5_MASKED): $(ERA5_TRACKS_SOURCE) | $(DATA_DIR) $(MPLCONFIGDIR)
	$(DATA_CLI) mask-duplicates "$(ERA5_TRACKS_SOURCE)" "$@"

$(JRA3Q_MASKED): $(JRA3Q_TRACKS_SOURCE) | $(DATA_DIR) $(MPLCONFIGDIR)
	$(DATA_CLI) mask-duplicates "$(JRA3Q_TRACKS_SOURCE)" "$@"

$(IBTRACS_NC) $(IBTRACS_SUMMARY) $(SUPERBT_NC) &: | $(DATA_DIR) $(MPLCONFIGDIR)
	$(DATA_CLI) ibtracs-subset \
		--download-file "$(DATA_DIR)/tmp.csv" \
		--ibtracs-file "$(IBTRACS_NC)" \
		--summary-file "$(IBTRACS_SUMMARY)" \
		--superbt-file "$(SUPERBT_NC)"

$(ERA5_TCIDENT): $(ERA5_TCIDENT_SOURCE) | $(DATA_DIR)
	cp "$<" "$@"

$(ERA5_NOLAT_TCIDENT): $(ERA5_NOLAT_TCIDENT_SOURCE) | $(DATA_DIR)
	cp "$<" "$@"

$(SYCLOPS): $(SYCLOPS_SOURCE) | $(DATA_DIR)
	cp "$<" "$@"

$(ECMWF): $(ECMWF_SOURCE) | $(DATA_DIR)
	cp "$<" "$@"

$(COMBINED_SUMMARY): $(ERA5_NC) $(ERA5_SUMMARY) $(JRA3Q_NC) \
	$(JRA3Q_SUMMARY) $(IBTRACS_NC) $(IBTRACS_SUMMARY) $(SUPERBT_NC) \
	$(ERA5_TCIDENT) $(ERA5_NOLAT_TCIDENT) $(SYCLOPS) | $(MPLCONFIGDIR)
	$(DATA_CLI) combine-summaries \
		--data-path "$(DATA_DIR)" \
		--output-file "$@"

$(SCORE_FILES) &: $(COMBINED_SUMMARY) $(IBTRACS_NC) $(ERA5_NC) \
	$(JRA3Q_NC) $(SYCLOPS) | $(MPLCONFIGDIR)
	$(DATA_CLI) statistics \
		--data-path "$(DATA_DIR)" \
		--output-path "$(DATA_DIR)"

$(MATCHED_LMI) $(MATCHED_LMI_SUPERBT) &: $(IBTRACS_NC) $(SUPERBT_NC) \
	$(ERA5_NC) $(JRA3Q_NC) $(ECMWF) | $(MPLCONFIGDIR)
	$(DATA_CLI) matched-lmi \
		--data-path "$(DATA_DIR)" \
		--output-path "$(DATA_DIR)"

$(INTENSIFYING) $(SANKEY_FIGURES) &: $(COMBINED_SUMMARY) $(IBTRACS_NC) \
	| $(FIGURE_DIR) $(MPLCONFIGDIR)
	$(DATA_CLI) ibtracs-intensifying \
		--summary-file "$(COMBINED_SUMMARY)" \
		--tracks-file "$(IBTRACS_NC)" \
		--output-file "$(INTENSIFYING)" \
		--plot-file "$(FIGURE_DIR)/ibtracs_intensifying_sankey.pdf" \
		--plot-file-2007 "$(FIGURE_DIR)/ibtracs_intensifying_sankey_2007-2024.pdf" \
		--flowchart-file "$(FIGURE_DIR)/ibtracs_intensifying_flowchart.pdf"

$(FIGURE_DIR)/density_by_category.pdf $(DATA_DIR)/density_by_category.nc &: \
	$(COMBINED_SUMMARY) $(ERA5_NC) $(IBTRACS_NC) | $(FIGURE_DIR) $(MPLCONFIGDIR)
	$(PLOT_CLI) density-by-category \
		--summary-file "$(COMBINED_SUMMARY)" \
		--tracks-file "$(ERA5_NC)" \
		--ibtracs-file "$(IBTRACS_NC)" \
		--cache-file "$(DATA_DIR)/density_by_category.nc" \
		--output-file "$(FIGURE_DIR)/density_by_category.pdf"

$(FIGURE_DIR)/density_by_nature.pdf $(DATA_DIR)/density_by_nature.nc &: \
	$(COMBINED_SUMMARY) $(ERA5_NC) $(IBTRACS_NC) | $(FIGURE_DIR) $(MPLCONFIGDIR)
	$(PLOT_CLI) density-by-nature-misses \
		--summary-file "$(COMBINED_SUMMARY)" \
		--tracks-file "$(ERA5_NC)" \
		--ibtracs-file "$(IBTRACS_NC)" \
		--cache-file "$(DATA_DIR)/density_by_nature.nc" \
		--output-file "$(FIGURE_DIR)/density_by_nature.pdf"

$(FIGURE_DIR)/era5_vs_jra3q.pdf: $(COMBINED_SUMMARY) $(MATCHED_LMI) \
	$(INTENSIFYING) | $(FIGURE_DIR) $(MPLCONFIGDIR)
	$(PLOT_CLI) era5-vs-jra3q \
		--summary-file "$(COMBINED_SUMMARY)" \
		--matched-lmi-file "$(MATCHED_LMI)" \
		--intensifying-file "$(INTENSIFYING)" \
		--output-file "$@"

$(FIGURE_DIR)/era5_vs_jra3q_structure.pdf: $(COMBINED_SUMMARY) $(MATCHED_LMI) \
	| $(FIGURE_DIR) $(MPLCONFIGDIR)
	$(PLOT_CLI) era5-vs-jra3q-structure \
		--summary-file "$(COMBINED_SUMMARY)" \
		--matched-lmi-file "$(MATCHED_LMI)" \
		--output-file "$@"

$(FIGURE_DIR)/max_intensity_by_category.pdf: $(COMBINED_SUMMARY) $(MATCHED_LMI) \
	$(MATCHED_LMI_SUPERBT) $(ERA5_NC) | $(FIGURE_DIR) $(MPLCONFIGDIR)
	$(PLOT_CLI) max-intensity-by-category \
		--summary-file "$(COMBINED_SUMMARY)" \
		--matched-lmi-file "$(MATCHED_LMI)" \
		--matched-lmi-superbt-file "$(MATCHED_LMI_SUPERBT)" \
		--tracks-file "$(ERA5_NC)" \
		--output-file "$@"

$(FIGURE_DIR)/roebber.pdf: $(SCORE_FILES) | $(FIGURE_DIR) $(MPLCONFIGDIR)
	$(PLOT_CLI) roebber \
		--data-path "$(DATA_DIR)" \
		--output-file "$@"

# trackplot is a batch exporter with many dynamic PNG names, so a stamp records
# completion while the generated files remain under figures/.
$(FIGURE_DIR)/.trackplots.stamp: $(COMBINED_SUMMARY) $(ERA5_NC) $(IBTRACS_NC) \
	$(SUPERBT_NC) | $(FIGURE_DIR) $(MPLCONFIGDIR)
	$(PLOT_CLI) trackplot \
		--data-path "$(DATA_DIR)" \
		--plot-path "$(FIGURE_DIR)"
	touch "$@"

trackplots: $(FIGURE_DIR)/.trackplots.stamp

clean-figures:
	find "$(FIGURE_DIR)" -mindepth 1 -delete

help:
	@echo "Targets:"
	@echo "  make              Build data products and every plot script except"
	@echo "                    matching_by_filter_with_invests."
	@echo "  make data         Build combined summaries, statistics, and LMI tables."
	@echo "  make figures      Build static figures and the trackplot batch export."
	@echo "  make remote-tracks  Mask duplicates and apply WCSI if cached products"
	@echo "                    are not already in paper/data/."
	@echo "  make downloads    Download IBTrACS/SuperBT only when cached files are absent."
	@echo "  make clean-figures  Remove only generated files under paper/figures/."
	@echo
	@echo "Source variables:"
	@echo "  ERA5_TRACKS_SOURCE, JRA3Q_TRACKS_SOURCE"
	@echo "  ERA5_TCIDENT_SOURCE, ERA5_NOLAT_TCIDENT_SOURCE"
	@echo "  SYCLOPS_SOURCE, ECMWF_SOURCE"

