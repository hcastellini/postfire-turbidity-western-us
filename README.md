# Post-Wildfire Stream Turbidity in the Western United States

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21743615.svg)](https://doi.org/10.5281/zenodo.21743615)

Wildfire is known to raise stream turbidity, but whether that effect is a *chronic* shift in
typical conditions or an *episodic* burst of extreme events — and whether it can be anticipated
at unmonitored watersheds — has been unclear. This repository holds the code, figures, and
results for an observation-level, discharge-aware analysis of daily stream turbidity across
577 burned western-US watersheds (2005–2024), integrating USGS streamflow and water quality,
MTBS burn severity, PRISM climate, MODIS NDVI, and GAGES-II watershed attributes. Random-forest
(levels) and gradient-boosting (extreme-day) models are evaluated with leave-watersheds-out
cross-validation, so reported skill reflects prediction at basins the model never saw — the
transfer to unseen watersheds that prior single-region models, most recently Chen & Chang
(2025) calibrated within four basins in Oregon and Northern California, could not test.

## Key findings — levels vs. extremes
- **Fire changes the tail, not the center.** Once discharge and weather are controlled, typical
  turbidity is unchanged (median fire effect **×0.99**), while the frequency of extreme-turbidity
  days rises from a 5% baseline to **25.8% in the first year (~5×)** and stays elevated for ~2 years.
- **Episodic and recovering.** The extreme-day rate peaks at **32% at 3–6 months** and returns to
  baseline by >2 years. At the gage level all 23 post-fire gages increase — **19 clear, 4 within
  noise**; the sign/Wilcoxon test hits its exact n=23 floor (p = 1.2×10⁻⁷), mean increase **+14.5
  pts (95% CI [+9.7, +19.8])**.
- **Recency, not severity, carries the signal.** Extreme days are predictable at unseen watersheds
  — ROC-AUC **0.57 → 0.71** when fire features are added, with `days_since_fire` the #1 predictor.
  Burn severity does not rank, and at n=23 **no per-site driver — severity or setting — is
  resolvable** (a symmetric null; minimum detectable |ρ| ≈ 0.57).
- **A moderate, transferable levels model.** Daily turbidity levels are **moderately predictable**
  across unseen watersheds (R²(log) = 0.45, Spearman 0.67; DOC 0.29 / 0.58), but that skill comes
  from watershed setting + streamflow — **not fire**.

## Reproducing
- **Python 3.9** (`requirements.txt` is pinned against 3.9.7). Install into a **dedicated env**
  (see the shap/numba conflict note in the file):
  `pip install -r requirements.txt`, or
  `conda create -n wildfire python=3.9 --file requirements.txt -c conda-forge`.
- `bash run_all.sh` runs the pipeline in order. The **figure/table steps run from the committed
  inputs alone**; the data-prep steps need the raw downloads (see `data/README.md`) and two
  **manual** steps — the daily-PRISM pull (`step11`) and Earth Engine auth (`step12`).

## Repository layout

```
Code/                 pipeline scripts (step1..step21, figure/table generators)
Code/superseded/      abandoned v1 event-based design (kept for the record)
data/                 small committed inputs + gagesii/  (bulk raw data not committed)
docs/                 findings, process notes, data dictionary, manifest, figure/table guides
figures/paper/        manuscript figures + table images
figures/diagnostics/  QA, SHAP, per-site, placebo, and robustness figures
results/              metrics, out-of-fold predictions, summary tables (+ QA/)
```

## Data sources
| Source | Product | Link |
|---|---|---|
| USGS NWIS | discharge (00060), turbidity (63680), fDOM (32295) | https://waterdata.usgs.gov/nwis |
| Water Quality Portal | turbidity + DOC grab samples | https://www.waterqualitydata.us |
| MTBS | burn-severity rasters + fire perimeters | https://www.mtbs.gov |
| PRISM | daily precipitation + temperature | https://prism.oregonstate.edu |
| MODIS MOD13Q1 (via Google Earth Engine) | NDVI | https://developers.google.com/earth-engine |
| USGS GAGES-II | watershed attributes + basin boundaries | https://water.usgs.gov/GIS/metadata/usgswrd/XML/gagesII_Sept2011.xml |

USGS, MTBS, and PRISM products are public-domain / freely available; please cite each per its own
terms. MODIS NDVI accessed through Google Earth Engine.

## Limitations (summary; full treatment in docs/FINDINGS.md)
- Episodic/predictive results rest on 23–30 continuous-sensor gages — moderate-to-large, mostly
  regulated rivers; small burned headwaters (where spikes are largest) are under-sampled.
- Turbidity units are heterogeneous: continuous sensors are FNU, the 27,549 modeled grab samples are
  ~72% NTU / 16% FNU / **12% NTRU**; the pooled levels model blends optical geometries. Restricting to
  the continuous-sensor rows *raises* R²(log) to 0.545 (true FNU subset: 0.563), so mixing does not
  inflate skill — though both restrictions also shrink the sample and favor denser records.
- **DOC's episodic response is untested** — continuous fDOM sensors are too recent to provide
  pre-fire baselines; DOC rests on the transferable level model only.
- **Dose metrics dilute with catchment area** — `% burned` and basin-average NDVI both shrink for
  a severe burn in a large basin and capture neither sediment delivery nor hillslope-to-channel
  connectivity.
- At n = 23 the per-site analysis resolves neither severity nor setting (minimum detectable |ρ| ≈ 0.57).

## License & citation
- **Code:** MIT (`LICENSE`). **Documentation, figures, and derived data tables:** CC BY 4.0.
- Cite via `CITATION.cff`. **Zenodo DOI:** [10.5281/zenodo.21743615](https://doi.org/10.5281/zenodo.21743615) (all versions) · [10.5281/zenodo.21743616](https://doi.org/10.5281/zenodo.21743616) (this release).

## Acknowledgment
Analysis code and repository documentation were developed with assistance from Anthropic's Claude.
All analytical decisions, statistical choices, and interpretation of results are the author's own.
