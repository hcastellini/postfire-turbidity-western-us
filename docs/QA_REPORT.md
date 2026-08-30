# Pre-writing QA — findings to fold in

Curated set of the pre-writing checks that **strengthen or reassure** the paper. Nothing here
modifies the headline results in `docs/` or `figures/paper/` — these are ready to lift into the
manuscript.

Scripts: `Code/qa_modelB.py`, `qa_episodic.py`, `qa_classifier.py`, `qa_figures.py`.

## Verdict at a glance

| # | Item | Result |
|---|---|---|
| 1.2 | Recovery = seasonal artifact? (placebo) | **Strengthens** — placebo curves flat; the peak is real |
| 1.3 | Turbidity units not comparable | **Limitation** — grab is mostly NTU; not inflating skill |
| 1.4 | Levels with/without fire | **Strengthens** — fire adds ~0 to levels vs +0.14 AUC to spikes |
| 1.5 | Short baselines bias threshold | **Reassuring** — holds on ≥12-month sites |
| 2.1 | PR-AUC | **Report it** — PR 0.16→0.25 alongside ROC |
| 2.2 | Hyperparameter parity | **OK** — identical HGB for both variants |
| 2.3 | Prior fires in baseline | **Clean** — 0 contaminated baseline days |
| 2.4 | days_since_fire = calendar proxy? | **Reassuring** — real lift ~3.5× the shuffled-date lift |
| 2.5 | What to do with DOC | **Decision** — keep as supporting transfer evidence |
| 2.6 | Naive benchmark for Model B | **Strengthens** — flow-only fails; full model near ceiling |

---

## 1.2 Placebo test — the recovery peak is not a seasonal artifact  *(strong win)*
The Model A per-site baseline already includes seasonal terms (`month`, `doy_sin`,
`doy_cos`). Placebo test: each site given a pseudo-fire shifted **back 1 and 2 years** into
its pre-fire record (same calendar month, same seasonal position), identical spike labels
(`placebo_recovery.csv`, `fig_qa_placebo.png`):

| bin | real post-fire | placebo −1 yr | placebo −2 yr |
|---|---|---|---|
| 0–1m | 23.4% | 4.8% | 4.3% |
| 1–3m | 29.2% | 6.8% | 5.5% |
| 3–6m | **32.1%** | 3.9% | 6.5% |
| 6–12m | 22.3% | 4.7% | 4.4% |
| 1–2y | 19.3% | — | 5.0% |

**Both placebo curves are flat at ~5%.** A fake fire at the same time of year in the
pre-fire record produces no peak → the 3–6-month peak is fire-driven, not the first
post-fire wet season. This directly answers the most likely objection to your headline
figure and belongs in the paper.

## 1.3 Turbidity units across sites
Continuous data (86,271 rows) is **FNU only**. Grab data (27,549 rows in Model B) is mixed;
the 27,549 modeled grab rows are **~72% NTU, 16% FNU, 12% NTRU**, plus traces. (The
~87 / 11 / 3.5% figures previously reported here described the *full* cleaned WQP pool with
NTRU folded into NTU; they are superseded and are not the population the manuscript
describes.) Model B thus blends NTU (grab) with FNU (continuous). **Not inflating skill:**
restricting Model B to the continuous-sensor rows scores *higher* (R²(log) 0.545 vs 0.451),
and the true FNU subset (continuous + FNU grab) gives 0.563 — mixed grab units make the
pooled model harder, not easier. Both restrictions also shrink the watershed sample (to 44
and 102 gages) and favor denser records, so neither isolates unit heterogeneity alone. **Action:** report the code distribution in Table 2 and state the heterogeneity as a
limitation.

## 1.4 Levels with/without fire — the central-contrast sentence  *(strong, low-effort)*
Identical folds/hyperparameters, fire feature block dropped (`modelB_sensitivity.csv`):
turbidity **no-fire R²(log) = 0.454 vs full = 0.451** → fire changes levels skill by
**−0.003 (nothing)** (DOC: no-fire 0.313 vs full 0.294, same story).

Sentence for the abstract: **"Adding fire features changed cross-watershed R²(log) from 0.45
to 0.45 for turbidity *levels*, versus ROC-AUC 0.57 to 0.71 for turbidity *spikes*."** This
is the direct, symmetric version of your contrast — stronger than the importance ranking.

## 1.5 Short baselines
5 sites have < 12 months of month-coverage; 1 site < 365 days. Baseline length is
uncorrelated with spike frequency (ρ = −0.06, p = 0.78). **Restricting the site-level test
to the 18 sites with ≥ 12-month baselines: 18/18 still increase, Wilcoxon p = 3.8×10⁻⁶.**
Conclusions hold; one sentence.

## 2.1 PR-AUC
Base rate = 0.122, so ROC overstates practical performance. Paper pipeline
(`step19_metrics.txt`, HGB): **PR-AUC 0.159 (setting+flow) → 0.250 (+fire)**; QA
corroboration (`classifier_qa.csv`, RF) 0.18 → 0.25. The +fire model roughly doubles PR-AUC
over the 0.12 no-skill line. **Report both ROC and PR in Table 3; add a PR panel to Fig 6.**

## 2.2 Hyperparameter parity
`make_figs56_hgb.py` fits both the setting+flow and +fire models with the same `HGB()`
factory (`random_state=42, max_iter=300, learning_rate=0.06`); neither is tuned separately.
The +0.14 lift is like-for-like. State in Methods.

## 2.3 Prior fires inside baseline windows
16 of 23 spike gages have more than one MTBS fire, but **0 baseline site-days fall within 2
years of an earlier fire** — the baseline construction already excludes post-fire windows.

## 2.4 days_since_fire = calendar-time proxy?
Permuted fire ignition dates across gages (preserving marginal timing), recomputed
`days_since_fire`, re-fit (`shuffle_null.csv`, RF, single split): **real +fire lift +0.056
vs shuffled-date lift +0.016** (shuffled AUCs 0.62–0.67; real +fire 0.684; no-fire 0.628).
Randomizing fire timing collapses ~70% of the lift → `days_since_fire` is doing genuine
fire-recency work, not proxying calendar time or sensor drift. One Methods sentence.

## 2.5 DOC
Model B DOC transfers (R²(log) 0.29; beats mean; fire adds nothing, mirroring turbidity); no
episodic analysis (fDOM sensors too recent). **Recommendation:** keep DOC as an
explicitly-scoped *supporting* result — "the level model transfers to a second constituent"
— stated up front, not as a co-headline.

## 2.6 Naive benchmark for Model B
`modelB_sensitivity.csv`: turbidity **flow-only R²(log) = −0.10** (flow alone doesn't
transfer); **site-median oracle ceiling = 0.53**; full model 0.45 sits near the ceiling. The
lift over flow-only is almost entirely the **static watershed-setting features** — not flow,
not fire. (DOC: flow-only 0.00, ceiling 0.49, full 0.29.)

---

## §3.4 severity dose-response — full correlation table (reproduced)
`doseresponse_correlations.csv`, vs 0–1-yr spike frequency, n = 23 — reproduces the
checklist. Nothing significant; strongest is a severity metric (mean burn severity
ρ = −0.355, p = 0.097). **Minimum detectable |ρ| = 0.57** at 80% power
(`fig_qa_mde_envelope.png`). Severity coverage: % burned 0.1–94.3 (median 7.2,
IQR 1.4–18.8); **15 of 23 sites ≤ 10% burned** — sparse in the high-severity regime where
published group contrasts are defined. Multiple predictors tested, none significant → no
multiplicity correction needed.

## Gage 14182500 (94.3% burned) — retained
Excluding it moves the %burned–spike correlation from **ρ = +0.040 → +0.164** (still n.s.,
n = 22). The null is not a one-point artifact. Report the sensitivity; keep the gage.

## Per-site reconciliation of "all 23 increased" (for Fig 4b, optional honesty)
`persite_ratios.csv`, `fig_qa_persite_ratios.png`: over 0–2 yr, all 23 gages exceed baseline
but **19 are clear increases (>1 pt) and 4 are within noise** (the buffered basins the
setting narrative predicts); over 0–1 yr, **20/23 increase** (3 buffered basins dip slightly).
The site-level Wilcoxon (p ≈ 1×10⁻⁷ across 23 gages) is unaffected. If you want Fig 4b to be
bulletproof, present it as this descriptive distribution rather than a "23/23" sign count.
