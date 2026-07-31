#!/usr/bin/env bash
# =============================================================================
# run_all.sh — reproduce the post-fire turbidity pipeline end to end.
#
# Runs from the repo root:  bash run_all.sh
#
# NOTE ON DATA: the bulk raw inputs (GAGES-II boundaries, MTBS rasters, PRISM,
# WPQ water-quality downloads) are NOT committed — see data/README.md for how to
# obtain them. Steps that consume raw data are marked [NEEDS RAW DATA]. The
# committed small inputs + results are enough to re-run the FIGURE/TABLE steps
# (Section C) directly.
#
# Two steps require MANUAL external action and are marked [MANUAL]; the pipeline
# pauses at each. Approximate runtimes are per-step on a laptop.
# =============================================================================
set -euo pipefail
PY="${PYTHON:-python}"
run() { echo -e "\n=== $* ==="; "$PY" "$@"; }

# ----------------------------------------------------------------------------
# A. DATA PREP                                                  [NEEDS RAW DATA]
# ----------------------------------------------------------------------------
run Code/step1_unzip.py                      # unzip raw archives            ~1 min
run Code/step2_stack_wq.py                    # stack/clean grab WQ           ~1 min
run Code/step3_fire_to_watershed.py           # fire points -> GAGES-II basins ~2 min
run Code/step8_fetch_discharge.py             # USGS daily discharge (API)    ~20 min
run Code/step9_fetch_continuous_wq.py         # USGS continuous turb/fDOM(API)~15 min
run Code/step10_expand_sites_wqp.py           # WQP sites -> basins           ~3 min
run Code/step3b_fire_to_watershed_expanded.py # expand to all WQ watersheds   ~3 min
run Code/step3c_finalize_scope.py             # scope: outlet + interior<1000km2 ~1 min
run Code/step5_burn_severity.py               # MTBS zonal severity stats     ~10 min

# [MANUAL] step11 exports gage coords, you pull daily PRISM, then it ingests.
echo -e "\n[MANUAL] step11: run once to EXPORT prism_locations.csv, pull daily PRISM"
echo        "         (https://prism.oregonstate.edu), place the CSVs, then re-run to ingest."
run Code/step11_prism_daily.py                # PRISM daily ppt/tmax          ~5 min

# [MANUAL] step12 needs Google Earth Engine auth (`earthengine authenticate`).
echo -e "\n[MANUAL] step12: requires Earth Engine auth; exports basin polygons, runs GEE."
run Code/step12_fetch_ndvi.py                 # MODIS NDVI per basin (GEE)     ~10 min

run Code/step13_build_daily_features.py       # observation-level feature table ~5 min
                                              # -> data/observation_features_*.csv.gz

# ----------------------------------------------------------------------------
# B. MODELS & ANALYSIS
# ----------------------------------------------------------------------------
run Code/step15_model_crosswatershed.py       # Model B (levels, GroupKFold)  ~15 min (CPU-heavy)
run Code/step14_model_persite_baseline.py     # Model A (per-site baseline)    ~5 min
run Code/step16_episodic_doseresponse.py      # per-site dose-response         ~1 min
run Code/step17_pooled_doseresponse.py        # recovery-decay (strongest causal evidence) ~2 min
run Code/step18_ndvi_recovery.py              # NDVI recovery vs turbidity      ~1 min
run Code/step19_spike_classifier.py           # spike-day classifier (HGB)      ~5 min
run Code/step21_sitelevel_significance.py     # gage-level Wilcoxon + bootstrap ~2 min

# ----------------------------------------------------------------------------
# C. FIGURES & TABLES  (runnable from committed inputs alone)
# ----------------------------------------------------------------------------
run Code/regen_modelB_oof.py                  # regenerate OOF preds locally   ~3 min
run Code/make_paper_figures.py                # Figs 1,3,4,5 + levels-vs-extremes ~2 min
run Code/make_figs56_hgb.py                   # ROC/PR/importance figure        ~5 min
run Code/fix_fig6_v2.py                        # worked-example gage figure      ~1 min
run Code/make_fig_events2.py                  # two-site events figure          ~1 min
run Code/make_fire_contrast.py                # levels-vs-spikes contrast       <1 min
run Code/make_fig_recovery_placebo.py         # recovery + placebo overlay      ~1 min
run Code/make_graphical_abstract.py           # graphical abstract              <1 min
run Code/make_tables.py                       # ALL tables (run LAST)           <1 min
run Code/step20_summary_panel.py              # local 2x2 montage -> figures/summary_panel.png; NOT committed (superseded by fig0 graphical abstract)

# ----------------------------------------------------------------------------
# D. QA / ROBUSTNESS (optional; writes to results/QA)
# ----------------------------------------------------------------------------
run Code/qa_modelB.py                         # ablations, flow-only, oracle    ~5 min
run Code/qa_episodic.py                        # placebo, coverage, priors       ~2 min
run Code/qa_classifier.py                      # PR-AUC + shuffle-null     ~5 min
run Code/qa_figures.py                         # QA figures                       ~1 min

echo -e "\nDONE. Superseded v1 scripts in Code/superseded/ are NOT part of this run."
