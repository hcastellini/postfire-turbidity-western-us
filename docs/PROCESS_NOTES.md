# Process Notes — how the project got to its result

The chronological journey and the reasoning behind each pivot. (For the *final*
pipeline see `README.md`; for results see `docs/FINDINGS.md`.) This is the
"how we got here / why we changed course" record.

## 1. v1 design (event-based) — and why it failed
The first design was **cross-sectional**: one row per watershed-fire, target =
post-fire peak *minus* pre-fire baseline (the "delta"), predicted by static
watershed features + burn severity + monthly precip. Random Forest, leave-one-
watershed-out. Result: **turbidity R² = −0.09, DOC = 0.04** — no signal.
Diagnosis: far too few rows (~45 turb / 22 DOC watersheds after clean-window +
sampling filters), **no discharge** (the dominant turbidity driver), sparse grab
samples with extreme outliers, and coarse monthly precip. The design had almost
no statistical power for a storm-driven process.

## 2. The pivot: observation-level + the missing drivers
A reference paper (Chen et al., *Water* 2025) modeled **daily time series** at 4
basins with discharge + antecedent precip. We took its *methods* (daily rows,
discharge, antecedent-rain windows, continuous sensors) but deliberately **not**
its scope — its stated limitation was 4 basins with no generalizability, so we made
**breadth + transferability across the western US** the contribution. Redesign:
one row per *measurement*; fire attaches via *most-recent-fire → days_since_fire +
severity* (which also handles repeated fires without a clean-window filter).

## 3. Data-expansion decisions
Added USGS **daily discharge**, USGS **continuous turbidity/fDOM sensors**, and
**WQP station coordinates** to spatially place non-outlet sites into basins
(219→~1,900 WQ-covered watersheds). Chose a scope of **outlet gages + interior
sites in basins < 1,000 km²** (577 burned watersheds) — a deliberate quantity-vs-
noise tradeoff, since interior sites in huge basins mis-represent the fire. Pulled
**daily PRISM** (user-side) and later **MODIS NDVI** (Earth Engine).

## 4. Model B (levels) — real skill, but not from fire
Cross-watershed RF predicting daily turbidity/DOC levels reached **R²(log) = 0.45 /
0.29** at *unseen* watersheds — a genuine transferable baseline model. But SHAP
showed the skill comes from **climate/terrain/soils + streamflow; fire features
rank low.** (A metric lesson here: original-units R² read ~0.00 because a few
extreme values dominate; the honest metric is **log-space R²**. We standardized on
that.) Conclusion: Model B answers "what's the baseline water quality," not "what
does fire do."

## 5. The near-miss null, then the key insight
Per-site baseline-residual (Model A) controlling for flow/weather gave a **median
post-fire effect ×0.99** — we almost concluded "no fire effect." The pivotal
realization: **post-fire turbidity is episodic (storm-driven spikes); the median
averages it away.** Switching to **tail metrics** (exceedance above each site's own
95th percentile) revealed a **5× spike rate**. Step 17's **recovery-decay curve**
(spikes peak 3–6 months post-fire, return to baseline by >2 yr) is the **strongest
evidence for a causal reading** — ruling out the climate confound (a post-drought-wet-year effect would
not decay with vegetation recovery). This was the turning point of the project.

## 6. "Severity doesn't predict it" — a symmetric null, not a bug
Dose-response tests (Steps 16–18) found spike frequency **not significantly correlated**
with any disturbance or setting metric at n = 23 (`%burned` ρ≈+0.04, p≈0.86; NDVI
vegetation-loss ρ≈−0.24, p=0.27; mean elevation ρ≈+0.23, p=0.29). The honest reading is a
**symmetric null**: at n = 23 the sample cannot resolve which characteristics modulate the
response (minimum detectable |ρ|≈0.57), so we claim neither severity nor setting.
Candidate explanations we can offer *descriptively only* (not test): (a) `%burned` is a poor
proxy for *sediment delivery* to the gage, (b) the **storm lottery** (a burn only spikes if
an erosive storm hits), (c) **scale/regulation** diluting the signal at large managed
outlets, and (d) higher-elevation, more arid basins *appear* to spike more. We report the
null and its power bound; we do not assert a mechanism.

## 7. Making fire *predictively* matter
Since fire lived in the extremes, we predicted the **extremes directly**: a
gradient-boosting spike-day classifier (Step 19), leave-watersheds-out. Adding fire
features lifted **ROC-AUC 0.57 → 0.71 (+0.14)**, with **`days_since_fire` the #1 predictor**
— the mirror image of Model B (fire bottom-ranked for levels, top-ranked for
spikes). We noted the ceiling (~0.71) is set by irreducible storm randomness +
transfer to unseen basins, not by the algorithm. (Two "baseline" numbers coexist and are
not in conflict: the **5%** spike rate is by construction *within each site's pre-fire
baseline*, whereas the classifier's training-set spike **prevalence ~12%** is measured
across all site-days, which are enriched with post-fire days.)

## 8. Significance — testing at the site level, not the pooled day
Daily turbidity is strongly autocorrelated within a gage, so any test that treats the
~70,800 site-days as independent observations **pseudoreplicates**: with a handful of gages
each contributing thousands of rows, a pooled χ² returns an astronomically small p-value
that reflects sample size, not evidence (ours underflows to 0). We therefore assess the
post-fire spike-rate increase with the **gage as the unit of analysis**. For each of the
**23 gages with post-fire sensor data** we compute a baseline spike rate (≈5% by
construction) and a post-fire (0–2 yr) spike rate, test the paired per-site difference with
a **Wilcoxon signed-rank test** and a **sign test**, and quantify the effect with a
**site-level (cluster) block bootstrap** — resampling gages, not days. All 23 gages
individually increase — all 23 per-site differences are positive (clear at 19 gages, within noise
at 4), so the sign/Wilcoxon test
hits its **exact floor at n=23 (p = 1.2×10⁻⁷; magnitude not informative, direction is)**. The
mean increase is **+14.5 percentage points** (block-bootstrap 95% CI **[+9.7, +19.8]**),
per-site median post-fire rate 16.6%. We report this per-site distribution and effect size;
the pooled χ² is **not reported** (a "not independence-valid" statistic earns nothing). This
makes the result robust to the single most likely methodological objection.
(Step 21; Fig 4b `figures/paper/fig_persite_spikerate.png`; `results/sitelevel_stats.csv`.)

## 9. Methodological choices worth citing
- Observation-level, not event-level (repeated fires handled via days_since_fire).
- **Log-space** metrics for skewed turbidity.
- **Leave-watersheds-out** CV (transferability, not interpolation).
- Per-site **baseline-residual** to isolate fire from flow/weather.
- **Tail/exceedance** metrics, not means — the insight that unlocked the result.
- **Recovery-decay** as the strongest causal evidence.
- **Site-level (cluster) significance** — gage as the unit; block bootstrap over gages, not pseudoreplicated days.

## 10. Binding limitation that shaped everything
The episodic/predictive results rest on the **23–30 gages with continuous sensors**
(grab samples are too sparse for a per-site daily baseline). These skew to larger,
regulated rivers; small burned headwaters — where spikes are largest — lack
continuous sensors. Hence the two sample sizes: **276** watersheds for the level
model, **23–30** for the episodic/predictive analysis.
