# Figure Guide

Figure numbers match `manuscript_full_v3.docx` exactly. **Filenames are stable internal IDs,
not paper numbers** (e.g. `fig5_roc_importance.png` = Figure 7; `fig5_symmetric_null.png` =
Figure 6). Paper figures are in `figures/paper/`, diagnostics in `figures/diagnostics/`.
Predictor codes are defined in Table 1a/1b.

## Paper figures (figures/paper/)

| Fig | File | Manuscript caption (opening) | Script |
|---|---|---|---|
| Abstract | fig0_graphical_abstract.png / .pdf | Research-methodology framework → the finding | make_graphical_abstract.py |
| 1 | fig1_study_area.png | "Study domain and monitoring coverage across the western United States." | make_paper_figures.py |
| 2 | fig2_modelB_levels.png | "Cross-watershed prediction of daily turbidity levels under leave-watersheds-out cross-validation." | make_paper_figures.py |
| 3 | fig_levels_vs_extremes.png | "Wildfire alters the tail of the turbidity distribution, not its center." | make_paper_figures.py |
| 4 | fig_persite_spikerate.png | "Per-site extreme-turbidity frequency before and after fire." | step21_sitelevel_significance.py |
| 5 | fig_recovery_placebo.png | "Extreme-turbidity frequency as a function of time since fire … peaks at 32.1% …" (placebo overlaid) | make_fig_recovery_placebo.py |
| 6 | fig5_symmetric_null.png | "Neither burn severity nor watershed setting is statistically resolved at n = 23." (6b = setting-space scatter, descriptive only) | make_paper_figures.py |
| 7 | fig5_roc_importance.png | "Predicting extreme-turbidity days at watersheds withheld from training …" (ROC / PR / permutation importance) | make_figs56_hgb.py |
| 8 | fig_prediction_vs_events_2sites.png | "Worked examples at two watersheds in different regions …" | make_fig_events2.py |
| 9 | fig_fire_contrast.png | "Adding fire features changes extreme-day prediction but not level prediction." | make_fire_contrast.py |

Table images (figures/paper/): `table1a_variables_dynamic`, `table1b_variables_static`,
`table2_data_sources`, `table3_key_results`, `table4_model_summary` — `make_tables.py`.

## Diagnostic figures (figures/diagnostics/)

| File | Shows | Supports | Script |
|---|---|---|---|
| modelA_effect_summary.png | per-site fire-effect distribution | §3.2 no chronic change | step14_model_persite_baseline.py |
| modelB_turbidity_pred_vs_actual.png | Model B turbidity OOF scatter | §3.1 | step15_model_crosswatershed.py |
| modelB_turbidity_shap_bar.png / _shap_beeswarm.png | SHAP importance (turbidity) | §3.1 fire ranks low | step15_model_crosswatershed.py |
| modelB_doc_pred_vs_actual.png / _shap_bar.png / _shap_beeswarm.png | DOC counterparts | §3.1 DOC transfers | step15_model_crosswatershed.py |
| step16_exceedance_vs_severity.png / step16_correlations.png | spike freq vs severity / trait correlations | §3.4 no dose-response | step16_episodic_doseresponse.py |
| step17_spike_by_recovery.png / step17_spike_by_severity.png | recovery curve / spike by severity bin | §3.3, §3.4 | step17_pooled_doseresponse.py |
| step18_ndvi_recovery.png / step18_ndvi_vs_spike.png | NDVI recovery / NDVI-drop vs spikes | §3.4 | step18_ndvi_recovery.py |
| step19_spike_importance.png | classifier permutation importance | §3.5 days_since_fire #1 | step19_spike_classifier.py |
| fig_qa_placebo.png | placebo vs real recovery | robustness (peak is fire-driven) | qa_figures.py |
| fig_qa_persite_ratios.png | per-site 0–1 / 0–2 yr ratios | 19-clear / 4-noise reconciliation | qa_figures.py |
| fig_qa_mde_envelope.png | minimum-detectable-ρ power envelope | §3.4 power bound | qa_figures.py |
| fig3_recovery_decay.png | plain recovery curve (no placebo overlay) — alternate to Figure 5 | §3.3 | make_paper_figures.py |
| fig6_prediction_vs_events.png | single-gage worked example — precursor to the two-site Figure 8 | §3.6 | fix_fig6_v2.py |

## Regeneration order
`make_paper_figures.py` → `make_figs56_hgb.py` → `make_fig_recovery_placebo.py` →
`make_fig_events2.py` → `make_fire_contrast.py` → `fix_fig6_v2.py` →
`make_graphical_abstract.py` → `step21_sitelevel_significance.py` → `make_tables.py` (LAST;
reads `headline_stats.csv`, `classifier_stats.csv`, `sitelevel_stats.csv`).

Note on significance: a pooled χ² over the 70,813 site-days pseudoreplicates and is **not
reported**; the defensible test treats the gage as the unit (Figure 4 /
`step21_sitelevel_significance.py`) — all 23 per-site differences are positive (clear at 19
gages, within noise at 4), so the sign/Wilcoxon test returns *p = 1.2×10⁻⁷*, the exact floor
at n = 23, with block-bootstrap 95% CI [+9.7, +19.8] pts.
```
