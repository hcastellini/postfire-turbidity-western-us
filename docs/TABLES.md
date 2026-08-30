# Reference tables

Numbers are computed from the pipeline outputs (see `Code/make_tables.py`); the styled
PNG versions (`table*.png`) sit alongside this file.

## Table 2a. Explanatory Variables — Dynamic Predictors

| Code | Description | Units | Source |
|---|---|---|---|
| **Streamflow** | | | |
| Q_Mean | Mean daily streamflow | cfs | USGS 00060 |
| Q_MA3 | 3-day moving-average streamflow | cfs | Derived |
| Q_MA7 | 7-day moving-average streamflow | cfs | Derived |
| Q_Anom | Streamflow anomaly vs. pre-fire median | ratio | Derived |
| Q_Log | Log-transformed streamflow | log cfs | Derived |
| **Precipitation** | | | |
| PPT | Daily precipitation | mm | PRISM |
| CUM1_Ppt | Antecedent cumulative precipitation, 1 day | mm | PRISM |
| CUM3_Ppt | Antecedent cumulative precipitation, 3 days | mm | PRISM |
| CUM7_Ppt | Antecedent cumulative precipitation, 7 days | mm | PRISM |
| CUM14_Ppt | Antecedent cumulative precipitation, 14 days | mm | PRISM |
| CUM30_Ppt | Antecedent cumulative precipitation, 30 days | mm | PRISM |
| **Air Temperature** | | | |
| Tmean | Mean daily air temperature | °C | PRISM |
| Tmean_MA3 | 3-day moving-average mean temperature | °C | Derived |
| Tmean_MA7 | 7-day moving-average mean temperature | °C | Derived |
| Tmax | Maximum daily air temperature | °C | PRISM |
| **Season** | | | |
| Month | Calendar month | 1–12 | Date |
| DOY_Sin | Sine of day-of-year (seasonality) | unitless | Date |
| DOY_Cos | Cosine of day-of-year (seasonality) | unitless | Date |

## Table 2b. Explanatory Variables — Static Setting, Fire & Response

| Code | Description | Units | Source |
|---|---|---|---|
| **Watershed Setting (static)** | | | |
| Drain_Area | Gage drainage area | km² | GAGES-II |
| Basin_Area | Contributing basin area | km² | GAGES-II |
| Elev_Mean | Mean basin elevation | m | GAGES-II |
| Slope_Pct | Mean basin slope | % | GAGES-II |
| Relief_Ratio | Basin relief ratio | unitless | GAGES-II |
| K_Factor | Soil erodibility (USLE K-factor) | unitless | GAGES-II |
| Soil_AWC | Soil available water capacity | unitless | GAGES-II |
| Soil_Perm | Soil permeability | in/hr | GAGES-II |
| Clay_Pct | Soil clay content | % | GAGES-II |
| Sand_Pct | Soil sand content | % | GAGES-II |
| PPT_Avg | Mean annual precipitation | cm | GAGES-II |
| Temp_Avg | Mean annual air temperature | °C | GAGES-II |
| Snow_Pct | Precipitation falling as snow | % | GAGES-II |
| BFI | Baseflow index | % | GAGES-II |
| Topo_Wet | Topographic wetness index | unitless | GAGES-II |
| Forest_Pct | Forest land cover | % | NLCD 2006 |
| Shrub_Pct | Shrub land cover | % | NLCD 2006 |
| Grass_Pct | Grassland land cover | % | NLCD 2006 |
| Is_Outlet | Gage located at basin outlet (flag) | 0/1 | Derived |
| **Fire & Burn Severity** | | | |
| Days_Since_Fire | Days since most recent fire | days | Derived |
| Post_Fire | Post-fire period (flag) | 0/1 | Derived |
| Fire_Size | Fire burned-area size | acres | MTBS |
| Pct_Burn | Watershed area burned (any severity) | % | MTBS |
| Pct_UnburnedLow | Watershed at unburned-to-low severity | % | MTBS |
| Pct_Low | Watershed burned at low severity | % | MTBS |
| Pct_Mod | Watershed burned at moderate severity | % | MTBS |
| Pct_High | Watershed burned at high severity | % | MTBS |
| Pct_IncrGreen | Watershed with increased greenness | % | MTBS |
| Sev_Mean | Mean burn severity over burned area | index | MTBS |
| **Response Variables** | | | |
| Turbidity | Daily mean turbidity (target) | FNU | USGS 63680 / WQP |
| DOC_fDOM | Dissolved organic carbon via fDOM proxy (target) | mg/L (QSU) | USGS 32295 |

## Table 1. Data Sources

| Dataset / Product | Variables | Source | Resolution | Period |
|---|---|---|---|---|
| USGS Water Quality | Turbidity (63680), fDOM (32295) | USGS NWIS | Daily, per gage | 2005–2024 |
| USGS Streamflow | Discharge (00060) | USGS NWIS | Daily | 2004–2024 |
| Burn Severity | dNBR classes, fire perimeters | MTBS | 30 m; per fire | 2005–2024 |
| Daily Climate | Precipitation, air temperature | PRISM | 4 km, daily | 2004–2024 |
| Vegetation Recovery | NDVI | MODIS MOD13Q1 | 250 m, 16-day | 2004–2024 |
| Watershed Attributes | Elevation, slope, soils, land cover, baseflow | USGS GAGES-II | Static, per basin | — |
| Watershed Boundaries | Basin polygons | USGS GAGES-II | Static | — |

## Table 4. Key Results and Numbers

| Metric | Value | Detail |
|---|---|---|
| **Cross-Watershed Levels — Model B (Leave-Watersheds-Out)** | | |
| Turbidity R² (log space) | 0.45 | Out-of-fold; predicts unseen watersheds |
| Turbidity Spearman ρ | 0.67 | Observed vs. predicted |
| DOC R² (log space) | 0.29 | fDOM proxy |
| DOC Spearman ρ | 0.58 | Observed vs. predicted |
| **Typical Levels vs. Extremes — Model A** | | |
| Median fire effect, post-fire | ×0.99 | Flow-controlled; reference period ×0.97 (no chronic change) |
| Extreme-event (spike) rate, baseline | 5.0% | By construction (site 95th-percentile of reference period) |
| Extreme-event rate, post-fire 0–1 yr | 25.8% | ≈5.1× baseline |
| Extreme-event rate, post-fire 0–2 yr | 23.4% | ≈4.7× baseline |
| **Site-Level Significance — Gage = Unit (N = 23)** | | |
| Post-fire increase (0–2 yr) | 19 clear / 4 within noise | Of 23 gages; within-noise = lower-responding gages |
| Sign / Wilcoxon (per-site) | p = 1.2×10⁻⁷ | Exact one-sided floor at n=23 (all 23 differences positive) |
| Mean increase (site-clustered) | +14.5 pts | Block-bootstrap 95% CI [+9.7, +19.8] |
| **Recovery — Spike Rate by Time Since Fire** | | |
| 0–1 mo / 1–3 mo / 3–6 mo | 23.4% / 29.2% / 32.1% | Peaks at 3–6 months |
| 6–12 mo / 1–2 yr / >2 yr | 22.3% / 19.3% / 5.0% | >2 yr bin is the reference period (5.0% by construction) |
| **Per-Site Drivers — Symmetric Null (n = 23)** | | |
| Spike freq. vs. NDVI drop (severity) | ρ = -0.24 | p = 0.27 — not significant |
| Spike freq. vs. mean elevation (setting) | ρ = +0.23 | p = 0.29 — not significant |
| Min. detectable |ρ| (80% power) | ≈ 0.57 | n = 23, α = 0.05; resolves neither severity nor setting |
| **Spike-Day Classifier (Leave-Watersheds-Out)** | | |
| ROC-AUC, setting + flow | 0.57 | Watershed setting and streamflow only |
| ROC-AUC, + fire features | 0.71 | Lift +0.14; Days_Since_Fire is #1 predictor |
| PR-AUC, setting+flow → +fire | 0.16 → 0.25 | Base rate 0.12; PR is the honest low-prevalence metric |
| **Sample** | | |
| Burned watersheds | 577 | Western US, 2005–2024 |
| Continuous-sensor gages | 44 (30 modeled) | Modeled = ≥100 reference-period site-days |
| Site-days (episodic analysis) | 70,813 | Continuous turbidity sensors |

## Table 3. Model Summary

| Model | Target | Algorithm | Validation | Key Metrics |
|---|---|---|---|---|
| Model B — Levels | Daily turbidity / DOC | Random Forest | Leave-watersheds-out (GroupKFold) | Turb R²(log)=0.45, ρ=0.67 |
| Model A — Baseline | Per-site turbidity residual | RF baseline + 95th-pct threshold | Within-site (reference-period baseline) | Median effect ×0.99 |
| Spike Classifier | Spike day (yes / no) | HistGradientBoosting | Leave-watersheds-out (GroupKFold) | AUC 0.57 → 0.71 (+0.14) |
