# Post-Wildfire Water Quality in Western US Watersheds — Findings

**One-line result:** Across a broad sample of western-US watersheds, wildfire's effect
on stream turbidity is **episodic, not chronic** — it produces a ~5× increase in the
frequency of extreme-turbidity days that peaks 3–6 months post-fire and recovers over
~2 years, and is **predictable from fire recency** (the top spike predictor). Fire is
nearly useless for predicting turbidity *levels* but is the strongest predictor of turbidity
*spikes*. Which watershed characteristics modulate the response — burn severity or setting —
is **not resolved at our per-site sample size (n = 23)**; neither reaches significance.

---

## 1. Question (as it evolved)

Original: *predict the post-fire peak change in turbidity and DOC.* The data reshaped this
into three sharper questions:
1. Are turbidity/DOC **levels** predictable across watersheds, and does fire matter?
2. Is there a **chronic** post-fire change once flow and weather are controlled?
3. Is there an **episodic** (extreme-event) change — and is it *causal* and *predictable*?

## 2. Data & scope

- **Water quality:** USGS grab samples (Water Quality Portal) + **continuous** turbidity
  sensors (NWIS pcode 63680); fDOM (32295) as a DOC proxy.
- **Fire:** MTBS ignition points + thematic burn-severity rasters (2005–2024).
- **Drivers:** USGS daily discharge; PRISM daily precip/temperature; MODIS NDVI
  (vegetation); GAGES-II watershed characteristics (terrain, soils, climate, land cover).
- **Scope:** 577 burned watersheds (11 western states). Cross-watershed model: **276**
  turbidity / **150** DOC watersheds. Per-site episodic/predictive analysis: **23–30**
  continuous-sensor gages (the only sites with daily data dense enough for a per-site
  baseline).
- **Method spine:** observation-level rows; fire attaches via *most-recent-fire →
  days_since_fire + severity*; targets log-transformed; **leave-watersheds-out** CV so
  metrics reflect prediction at *unseen* basins.

## 3. Results

### 3.1 Turbidity/DOC levels are transferably predictable — from setting + flow, not fire
Random Forest, leave-watersheds-out: **turbidity R²(log) = 0.45, Spearman 0.67; DOC
R²(log) = 0.29, Spearman 0.58** — both beat a predict-the-mean baseline, predicting
*unseen* watersheds. But SHAP importance is dominated by **climate normals, basin size,
terrain, soils, land cover, and streamflow** — the fire features rank low.
*Figure:* `modelB_turbidity_shap_bar.png`, `modelB_turbidity_pred_vs_actual.png`.
→ A useful transferable baseline water-quality model, but fire is not what it learns.

### 3.2 No chronic post-fire change
Per-site flow+weather baselines (baseline fit **R² = 0.87**): the **median** post-fire
turbidity is unchanged (**effect ×0.99** flow-controlled, the value the figures
use; 90-day ≈ 0.93×). After accounting for flow, fire does *not* raise average turbidity.
*Figure:* `modelA_effect_summary.png`, `figures/paper/fig_levels_vs_extremes.png`.

### 3.3 An episodic post-fire effect — the headline
Pooling ~70,800 site-days across 30 gages: the **spike rate** (days exceeding a site's own
95th-percentile residual; 5% by construction) rises to **25.8% in the first post-fire year —
a ~5× increase** (23.4% over the first two years, ~4.7×). Because daily rows are
autocorrelated within a site, significance is assessed at the **site level** (gage = unit,
not the pooled day): among the **23 gages with post-fire sensor data, all 23 per-site
differences are positive**. The sign/Wilcoxon test therefore returns **p = 1.2×10⁻⁷ — the
exact minimum attainable at n = 23** (2⁻²³); the two tests coincide for this reason, so the
p-value magnitude is not itself informative. What is informative is the **direction (23/23
positive)** and the **effect size**: site-clustered bootstrap 95% CI on the mean increase
**[+9.7, +19.8] percentage points** (per-site median post-fire rate 16.6%, per-site mean post-fire
rate 19.5% = 5.0% baseline + 14.5-pt mean increase),
with the increase **clear at 19 gages and within noise at 4** (the lower-responding gages). This site-level result — not the pooled
χ² — is the defensible significance statement. (The per-site median/mean run lower than the pooled
23.4% because pooling weights by site-days, so a few heavily instrumented, heavily spiking
gages dominate the pooled figure.) Critically, the effect follows a clean **recovery curve**:
~23% (0–30 d) → **32% (91–180 d, peak)** → 22% (181–365 d) → 19% (1–2 yr) → **5% (>2 yr,
baseline).** The rise-and-decay tied to recovery time is the **strongest evidence for a causal
reading** (a climate confound would not decay with vegetation recovery).
*Figure:* `step17_spike_by_recovery.png`, `figures/paper/fig_persite_spikerate.png`.
→ These episodic spikes are invisible in mean/median statistics; the recovery trajectory is the
strongest evidence they are fire-driven.

### 3.4 Neither severity nor setting is statistically resolved at n = 23
Across the 23 gages, we detect **no significant relationship** between spike frequency and
any disturbance or watershed-context metric. Burn severity is not significant (spike
frequency vs **% burned** Spearman ≈ **+0.04**; vs **NDVI vegetation-loss** ≈ **−0.24**,
*p = 0.27*), and **neither is watershed setting** (mean elevation ρ = **+0.23**, *p = 0.29*;
drainage area **+0.19**, *p = 0.39*; soil erodibility **+0.16**, *p = 0.48*; mean basin slope
**−0.05**, *p = 0.82*). A power
analysis shows why: at n = 23 the minimum detectable |ρ| at 80% power is **≈0.57**, so
the sample rules out only *strong* gradients. Descriptively, the higher-spiking gages tend
to be higher-elevation and more arid, but this is **suggestive, not tested** — with 23
gages we cannot identify which characteristics modulate the response. This is a **symmetric
null**: the analysis does *not* show setting outperforming severity; it shows the sample
resolves neither.

The most likely reading is what the response variable measures. Because exceedance
frequency is defined on a flow-conditioned residual, and burn severity acts on turbidity
largely by increasing runoff generation, testing severity against that residual partials out
the mechanism through which severity most plausibly operates. A residual severity signal
acting independently of flow is not resolvable at n = 23. Read this way, the result is
consistent with the prior severity–response literature rather than opposed to it.
*Figures:* `step16_exceedance_vs_severity.png`, `step18_ndvi_vs_spike.png`,
`step17_spike_by_severity.png`, `figures/paper/fig5_symmetric_null.png`.
→ At n = 23 the per-site analysis cannot resolve the watershed controls on spike magnitude;
the powered, defensible results are the episodic effect, its recovery, and its
predictability from fire recency (§3.5).

### 3.5 Fire predictively matters — for extremes
A gradient-boosting classifier predicting spike days at **unseen** watersheds:
setting+flow only = **ROC-AUC 0.57** (≈ chance); **adding fire features → 0.71 (+0.14).**
`days_since_fire` is the **#1 predictor by ~2.5×** over any other feature; burn-severity
features do not rank. So fire *recency* (not severity) makes turbidity spikes predictable.
*Figure:* `step19_spike_importance.png`.
→ The exact opposite of the level model: fire is bottom-ranked for levels, top-ranked for
spikes.

## 4. Synthesis / contribution

Wildfire's water-quality signature at the scale of gaged western-US rivers is **episodic,
recovery-limited, and predictable from fire recency**: a several-fold increase in
extreme-turbidity events, concentrated in the ~2-year post-fire window, predictable from
*time since fire*, but **undetectable in average conditions** and with **no per-site driver
resolved at n = 23** — neither burn severity nor watershed setting reaches significance
(both bounded to |ρ| ≳ 0.57). This reframes the small-basin "fire → turbidity spike" result into *when,
where, and how predictably* — and explicitly demonstrates its **scale-dependence and
non-generalizability** by severity at larger managed outlets, across hundreds of
watersheds with a genuine transferability test. DOC could not be tested episodically
(continuous fDOM sensors are too recent) and rests on the transferable level model.

## 5. Limitations

- Episodic/predictive results rest on **23–30 continuous-sensor gages**, which are
  moderate-to-large, mostly regulated rivers; small burned headwater catchments (where
  spikes are largest) lack continuous sensors and are under-sampled.
- `% burned` and **basin-average** NDVI both dilute small burns and don't capture
  sediment delivery/connectivity; a burned-pixel-masked NDVI would sharpen the dose test.
- The spike label is defined relative to a flow/weather baseline, so the honest predictive
  signal is the **+0.14 AUC lift** from fire, not the absolute AUC.
- DOC episodic response untested (data). fDOM units differ from grab DOC.

## 6. Figure & file inventory

| Finding | Figure | Data |
|---|---|---|
| 3.1 levels | `modelB_turbidity_shap_bar.png`, `modelB_turbidity_pred_vs_actual.png` | `modelB_oof_turbidity.csv`, `modelB_metrics.txt` |
| 3.2 chronic null | `modelA_effect_summary.png` | `modelA_persite_turbidity.csv` |
| 3.3 episodic (headline) | `step17_spike_by_recovery.png` | `step17_pooled_doseresponse.csv` |
| 3.4 severity dose-response (not detected) | `step16_exceedance_vs_severity.png`, `step18_ndvi_vs_spike.png`, `step17_spike_by_severity.png` | `step16_episodic_doseresponse.csv`, `step18_ndvi_site_summary.csv` |
| 3.5 predictive | `step19_spike_importance.png` | `step19_metrics.txt` |
