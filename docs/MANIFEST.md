# Project Manifest

A one-line index of the committed repository. See `README.md` (overview + reproduction),
`docs/FINDINGS.md` (results), and `docs/DATA_DICTIONARY.md` (file schemas).

## Root
- `README.md`, `LICENSE` (MIT), `CITATION.cff`, `requirements.txt`, `run_all.sh`, `.gitignore`

## Code/  (run order in `run_all.sh`; step numbers are historical)
- `step1_unzip.py` — bulk-unzip raw archives
- `step2_stack_wq.py` — clean + stack grab turbidity/DOC
- `step3_fire_to_watershed.py` — fire ignition points → GAGES-II basins
- `step3b_fire_to_watershed_expanded.py` — expand to all WQ-covered watersheds
- `step3c_finalize_scope.py` — scope = outlet + interior basins <1,000 km² (577)
- `step5_burn_severity.py` — MTBS raster zonal stats (% area by severity)
- `step8_fetch_discharge.py` — NWIS daily discharge
- `step9_fetch_continuous_wq.py` — NWIS continuous turbidity + fDOM
- `step10_expand_sites_wqp.py` — spatially place WQP sites into basins
- `step11_prism_daily.py` — daily PRISM export/ingest (manual pull)
- `step12_fetch_ndvi.py` — MODIS NDVI per basin (Earth Engine; manual auth)
- `step13_build_daily_features.py` — observation-level feature tables (`.csv.gz`)
- `step14_model_persite_baseline.py` — Model A (per-site baseline; episodic effect)
- `step15_model_crosswatershed.py` — Model B (cross-watershed level prediction + SHAP)
- `step16_episodic_doseresponse.py` — per-site spike vs severity (exploratory)
- `step17_pooled_doseresponse.py` — pooled dose + recovery-decay (strongest causal evidence)
- `step18_ndvi_recovery.py` — NDVI recovery + NDVI-drop as dose
- `step19_spike_classifier.py` — gradient-boosting spike classifier (predictive)
- `step20_summary_panel.py` — local 2×2 montage (output superseded by fig0; not committed)
- `step21_sitelevel_significance.py` — site-level Wilcoxon + block bootstrap → `figures/paper/fig_persite_spikerate.png`, `results/sitelevel_stats.csv`
- figure/table generators: `make_paper_figures.py`, `make_figs56_hgb.py`, `make_fig_recovery_placebo.py`, `make_fig_events2.py`, `make_fire_contrast.py`, `fix_fig6_v2.py`, `make_graphical_abstract.py`, `make_tables.py`, `regen_modelB_oof.py`
- QA: `qa_modelB.py`, `qa_episodic.py`, `qa_classifier.py`, `qa_figures.py`
- `_repo.py` — repo-root resolver (portable paths)
- `superseded/` — v1 event-based design: `step4_targets.py`, `step6_merge.py`, `step7_model_shap.py`, `fix_fig6.py` (+ `README.md`)

## data/  (committed small inputs; bulk raw data not committed — see `data/README.md`)
- `observation_features_{turbidity,doc,fdom}.csv.gz` — the modeling tables
- `fire_watershed_events*.csv`, `site_watershed_map*.csv` — crosswalks
- `burn_severity.csv`, `ndvi_ts.csv`, `prism_locations*.csv`
- `us_states.geojson`, `ndvi_basins.geojson`
- `gagesii/` — GAGES-II attribute tables the pipeline reads
- `modeling_table.csv`, `targets.csv` — v1 artifacts (read only by `superseded/`)

## docs/
- `FINDINGS.md`, `PROCESS_NOTES.md`, `DATA_DICTIONARY.md`, `MANIFEST.md` (this file),
  `FIGURE_GUIDE.md`, `TABLES.md`, `QA_REPORT.md`

## figures/paper/  (numbered manuscript figures + table images; Figure-number map in `docs/FIGURE_GUIDE.md`)
- `fig0_graphical_abstract.{png,pdf}`, `fig1_study_area.png`, `fig2_modelB_levels.png`,
  `fig_levels_vs_extremes.png`, `fig_persite_spikerate.png`, `fig_recovery_placebo.png`,
  `fig5_symmetric_null.png`, `fig5_roc_importance.png`, `fig_prediction_vs_events_2sites.png`,
  `fig_fire_contrast.png`, `table1a/1b/2/3/4_*.png`

## figures/diagnostics/  (SHAP, per-step, QA, and alternate figures)
- Model A/B diagnostics, `step16–19_*.png`, `fig_qa_*.png`, and the alternates
  `fig3_recovery_decay.png` and `fig6_prediction_vs_events.png`

## results/  (metrics, out-of-fold predictions, summary tables)
- `modelB_oof_{turbidity,doc}.csv`, `modelB_metrics.txt`, `modelA_persite_turbidity.csv`
- `step16_episodic_doseresponse.csv`, `step17_pooled_doseresponse.csv`, `step18_ndvi_site_summary.csv`, `step19_metrics.txt`
- `headline_stats.csv`, `classifier_stats.csv`, `sitelevel_stats.csv`, `spike_predictions.csv`, `table*.csv`
- `QA/` — `modelB_sensitivity.csv`, `classifier_qa.csv`, `persite_ratios.csv`, `placebo_recovery.csv`, `shuffle_null.csv`, `doseresponse_correlations.csv`
