# Reproducible data and figure workflow for the WCSI paper.
#
# Run `make help` for the main targets and configurable source paths.

SHELL := /bin/bash
.DELETE_ON_ERROR:

PAPER_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DATA_DIR := $(PAPER_DIR)/data
FIGURE_DIR := $(PAPER_DIR)/figures

# Raw track files.
ERA5 ?= ${DATA_DIR}/ERA5.nc
JRA3Q ?= ${DATA_DIR}/JRA3Q.nc

# Additional inputs required by combine_summaries and matched_lmi.
ERA5_TCIDENT ?= ${DATA_DIR}/ERA5_tcident.nc
ERA5_NOLAT_TCIDENT ?= ${DATA_DIR}/ERA5_nolat-tcident.nc
SYCLOPS ?= ${DATA_DIR}/SyCLoPS_classified_ERA5_1940_2024_6hr.parquet
ECMWF ?= ${DATA_DIR}/ecmwf-analysis_alt-hart_nature.nc

ERA5_PREPARED := $(DATA_DIR)/.ERA5_prepared
ERA5_SUMMARY := $(DATA_DIR)/ERA5.parquet
JRA3Q_PREPARED := $(DATA_DIR)/.JRA3Q_prepared
JRA3Q_SUMMARY := $(DATA_DIR)/JRA3Q.parquet

IBTRACS_NC := $(DATA_DIR)/IBTrACS.nc
IBTRACS_SUMMARY := $(DATA_DIR)/ibtracs_summary.parquet
SUPERBT_NC := $(DATA_DIR)/superbt.nc
COMBINED_SUMMARY := $(DATA_DIR)/WCSI_summary_all.parquet
MATCHED_LMI := $(DATA_DIR)/matched_lmi.parquet
MATCHED_LMI_SUPERBT := $(DATA_DIR)/matched_lmi_superbt.parquet
INTENSIFYING := $(DATA_DIR)/ibtracs_intensifying.csv
DENSITY_BY_CATEGORY := $(DATA_DIR)/density_by_category.nc
DENSITY_BY_NATURE := $(DATA_DIR)/density_by_nature.nc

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
	$(MATCHED_LMI_SUPERBT) $(INTENSIFYING) $(DENSITY_BY_CATEGORY) \
	$(DENSITY_BY_NATURE)

figures: $(STATIC_FIGURES) trackplots

remote-tracks: $(ERA5_PREPARED) $(ERA5_SUMMARY) \
	$(JRA3Q_PREPARED) $(JRA3Q_SUMMARY)

downloads: $(IBTRACS_NC) $(IBTRACS_SUMMARY) $(SUPERBT_NC)

$(DATA_DIR) $(FIGURE_DIR):
	mkdir -p "$@"

$(ERA5_PREPARED) $(ERA5_SUMMARY) &: $(ERA5) | $(DATA_DIR)
	wcsi-data mask-duplicates "$<" "$<"
	wcsi-data apply-wcsi "$<" "$<" \
		--summary "$(ERA5_SUMMARY)"
	touch "$(ERA5_PREPARED)"

$(JRA3Q_PREPARED) $(JRA3Q_SUMMARY) &: $(JRA3Q) | $(DATA_DIR)
	wcsi-data mask-duplicates "$<" "$<"
	wcsi-data apply-wcsi "$<" "$<" \
		--summary "$(JRA3Q_SUMMARY)"
	touch "$(JRA3Q_PREPARED)"

$(IBTRACS_NC) $(IBTRACS_SUMMARY) $(SUPERBT_NC) &: | $(DATA_DIR)
	wcsi-data ibtracs-subset \
		--download "$(DATA_DIR)/tmp.csv" \
		--ibtracs "$(IBTRACS_NC)" \
		--summary "$(IBTRACS_SUMMARY)" \
		--superbt "$(SUPERBT_NC)"

$(COMBINED_SUMMARY): $(ERA5_PREPARED) $(ERA5_SUMMARY) $(JRA3Q_PREPARED) \
	$(JRA3Q_SUMMARY) $(IBTRACS_NC) $(IBTRACS_SUMMARY) $(SUPERBT_NC) \
	$(ERA5_TCIDENT) $(ERA5_NOLAT_TCIDENT) $(SYCLOPS) \
	| $(DATA_DIR)
	wcsi-data combine-summaries \
		--era5 "$(ERA5)" \
		--era5-summary "$(ERA5_SUMMARY)" \
		--jra3q "$(JRA3Q)" \
		--ibtracs "$(IBTRACS_NC)" \
		--ibtracs-summary "$(IBTRACS_SUMMARY)" \
		--superbt "$(SUPERBT_NC)" \
		--era5-tcident "$(ERA5_TCIDENT)" \
		--era5-nolat-tcident "$(ERA5_NOLAT_TCIDENT)" \
		--syclops "$(SYCLOPS)" \
		--output "$@"

$(SCORE_FILES) &: $(COMBINED_SUMMARY) $(IBTRACS_NC) $(ERA5_PREPARED) \
	$(JRA3Q_PREPARED) $(SYCLOPS) | $(DATA_DIR)
	wcsi-data statistics \
		--summary "$(COMBINED_SUMMARY)" \
		--ibtracs "$(IBTRACS_NC)" \
		--era5 "$(ERA5)" \
		--jra3q "$(JRA3Q)" \
		--syclops "$(SYCLOPS)" \
		--output "$(DATA_DIR)"

$(MATCHED_LMI) $(MATCHED_LMI_SUPERBT) &: $(IBTRACS_NC) $(SUPERBT_NC) \
	$(ERA5_PREPARED) $(JRA3Q_PREPARED) $(ECMWF) | $(DATA_DIR)
	wcsi-data matched-lmi \
		--ibtracs "$(IBTRACS_NC)" \
		--superbt "$(SUPERBT_NC)" \
		--era5 "$(ERA5)" \
		--jra3q "$(JRA3Q)" \
		--ecmwf "$(ECMWF)" \
		--output "$(DATA_DIR)"

$(INTENSIFYING) $(SANKEY_FIGURES) &: $(COMBINED_SUMMARY) $(IBTRACS_NC) \
	| $(FIGURE_DIR)
	wcsi-data ibtracs-intensifying \
		--summary "$(COMBINED_SUMMARY)" \
		--tracks "$(IBTRACS_NC)" \
		--output "$(INTENSIFYING)" \
		--plot "$(FIGURE_DIR)/ibtracs_intensifying_sankey.pdf" \
		--plot-2007 "$(FIGURE_DIR)/ibtracs_intensifying_sankey_2007-2024.pdf" \
		--flowchart "$(FIGURE_DIR)/ibtracs_intensifying_flowchart.pdf"

$(DENSITY_BY_CATEGORY): $(COMBINED_SUMMARY) $(ERA5_PREPARED) \
	$(IBTRACS_NC) | $(DATA_DIR)
	wcsi-data density-by-category \
		--summary "$(COMBINED_SUMMARY)" \
		--tracks "$(ERA5)" \
		--ibtracs "$(IBTRACS_NC)" \
		--output "$@"

$(DENSITY_BY_NATURE): $(COMBINED_SUMMARY) $(ERA5_PREPARED) \
	$(IBTRACS_NC) | $(DATA_DIR)
	wcsi-data density-by-nature \
		--summary "$(COMBINED_SUMMARY)" \
		--tracks "$(ERA5)" \
		--ibtracs "$(IBTRACS_NC)" \
		--output "$@"

$(FIGURE_DIR)/density_by_category.pdf: $(DENSITY_BY_CATEGORY) \
	| $(FIGURE_DIR)
	wcsi-plot density-by-category --densities "$<" --output "$@"

$(FIGURE_DIR)/density_by_nature.pdf: $(DENSITY_BY_NATURE) \
	| $(FIGURE_DIR)
	wcsi-plot density-by-nature --densities "$<" --output "$@"

$(FIGURE_DIR)/era5_vs_jra3q.pdf: $(COMBINED_SUMMARY) $(MATCHED_LMI) \
	$(INTENSIFYING) | $(FIGURE_DIR)
	wcsi-plot era5-vs-jra3q \
		--summary "$(COMBINED_SUMMARY)" \
		--matched-lmi "$(MATCHED_LMI)" \
		--intensifying "$(INTENSIFYING)" \
		--output "$@"

$(FIGURE_DIR)/era5_vs_jra3q_structure.pdf: $(COMBINED_SUMMARY) $(MATCHED_LMI) \
	| $(FIGURE_DIR)
	wcsi-plot era5-vs-jra3q-structure \
		--summary "$(COMBINED_SUMMARY)" \
		--matched-lmi "$(MATCHED_LMI)" \
		--output "$@"

$(FIGURE_DIR)/max_intensity_by_category.pdf: $(COMBINED_SUMMARY) $(MATCHED_LMI) \
	$(MATCHED_LMI_SUPERBT) $(ERA5_PREPARED) | $(FIGURE_DIR)
	wcsi-plot max-intensity-by-category \
		--summary "$(COMBINED_SUMMARY)" \
		--matched-lmi "$(MATCHED_LMI)" \
		--matched-lmi-superbt "$(MATCHED_LMI_SUPERBT)" \
		--tracks "$(ERA5)" \
		--output "$@"

$(FIGURE_DIR)/roebber.pdf: $(SCORE_FILES) | $(FIGURE_DIR)
	wcsi-plot roebber \
		--data "$(DATA_DIR)" \
		--output "$@"

# trackplot is a batch exporter with many dynamic PNG names, so a stamp records
# completion while the generated files remain under figures/.
$(FIGURE_DIR)/.trackplots.stamp: $(COMBINED_SUMMARY) $(ERA5_PREPARED) $(IBTRACS_NC) \
	$(SUPERBT_NC) | $(FIGURE_DIR)
	wcsi-plot trackplot \
		--reanalysis "$(ERA5)" \
		--ibtracs "$(IBTRACS_NC)" \
		--superbt "$(SUPERBT_NC)" \
		--summary "$(COMBINED_SUMMARY)" \
		--output "$(FIGURE_DIR)"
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
	@echo "  make remote-tracks  Mask duplicates and apply WCSI in place to the"
	@echo "                    ERA5 and JRA3Q source files."
	@echo "  make downloads    Download IBTrACS/SuperBT only when cached files are absent."
	@echo "  make clean-figures  Remove only generated files under paper/figures/."
	@echo
	@echo "Source variables:"
	@echo "  ERA5, JRA3Q"
	@echo "  ERA5_TCIDENT, ERA5_NOLAT_TCIDENT"
	@echo "  SYCLOPS, ECMWF"

