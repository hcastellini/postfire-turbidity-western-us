# Data Dictionary

Describes the key processed files. `GAGE_ID` / `STAID` = zero-padded USGS station id
(**always read as string** to keep leading zeros). Dates are `YYYY-MM-DD`.

## data/ — processed inputs

**`turbidity_all.csv` / `doc_all.csv`** — cleaned grab samples (Step 2)
`parameter, site_id, usgs_staid, site_name, date, value, unit_raw, unit_std,
source_state, provider, act_lat, act_lon`. `value` = turbidity (NTU-family) or DOC (mg/L).

**`discharge_daily.csv`** (Step 8) — `STAID, date, discharge_cfs` (daily mean streamflow).

**`climate_daily.csv`** (Step 11) — `STAID, date, ppt, tmax, tmean` (daily PRISM; mm, °C).

**`continuous_turbidity_daily.csv`** (Step 9) — `STAID, date, turbidity_fnu` (sensor, FNU).
**`fdom_daily.csv`** (Step 9) — `STAID, date, fdom_qse` (fDOM, QSE µg/L; DOC proxy).

**`burn_severity.csv`** (Step 5) — one row per `GAGE_ID × fire_year`:
`ws_area_km2, pct_unburned_low, pct_low, pct_moderate, pct_high, pct_incr_green,
pct_burned_any, high_frac_of_burned, sev_mean_burned`. `pct_*` = fraction of watershed
area in each MTBS severity class (0–1).

**`fire_watershed_events.csv`** (Steps 3/3b/3c) — one row per watershed-fire:
`GAGE_ID, event_id, incid_name, ig_date, fire_year, burnbndac_acres, has_turbidity,
has_doc, has_outlet_site, basin_area_km2, n_turb_sites, n_doc_sites` (scoped: 577 burned
watersheds = outlet sites + interior sites in basins < 1,000 km²).

**`site_watershed_map_final.csv`** (Steps 10/3c) — `site_id, lat, lon, GAGE_ID,
basin_area_km2, is_outlet` (which watershed each WQ site drains to).

**`ndvi_ts.csv`** (Step 12) — `GAGE_ID, date, ndvi` (16-day MODIS basin-mean NDVI, 0–1).

**`observation_features_{turbidity,doc,fdom}.csv.gz`** (Step 13) — **the modeling table**,
one row per measurement, columns:
- keys/target: `GAGE_ID, site_id, date, value, source` (grab/continuous), `is_outlet`
- discharge: `discharge_cfs, Q_ma3, Q_ma7, Q_anom, log_Q`
- antecedent weather: `ppt, cum_ppt_1/3/7/14/30, tmean, tmean_ma3, tmean_ma7, tmax`
- fire: `days_since_fire, post_fire, burnbndac_acres, pct_unburned_low, pct_low,
  pct_moderate, pct_high, pct_incr_green, pct_burned_any, sev_mean_burned`
- static: `DRAIN_SQKM, ELEV_MEAN_M_BASIN, SLOPE_PCT, RRMEAN, KFACT_UP, PERMAVE, AWCAVE,
  SANDAVE, CLAYAVE, PPTAVG_BASIN, T_AVG_BASIN, SNOW_PCT_PRECIP, BFI_AVE, TOPWET,
  FORESTNLCD06, SHRUBNLCD06, GRASSNLCD06, basin_area_km2`
- season: `month, doy_sin, doy_cos`
Note: pre-fire rows have `days_since_fire = 9999`, `post_fire = 0`, severity = 0.

## results/ — results

**`modelB_oof_{turbidity,doc}.csv`** — leave-watersheds-out predictions:
`GAGE_ID, site_id, date, value, predicted`. **`modelB_metrics.txt`** — R²(log)/Spearman/top
features per target.

**`modelA_persite_turbidity.csv`** — per continuous site (Steps 14):
`GAGE_ID, n_base, n_resp_1yr, n_resp_90, baseline_fit_R2, effect_ratio_1yr,
effect_ratio_90, exceed_freq_1yr, peak_effect_1yr, max_effect_1yr`.
`effect_ratio` = post-fire turbidity ÷ flow/weather-expected (>1 = elevated);
`exceed_freq_1yr` = fraction of post-fire days above the site's own 95th-pct residual
(5% = null); `peak_effect_1yr` / `max_effect_1yr` = 95th-pct / max post-fire multiplier.

**`step16_episodic_doseresponse.csv`** — per-site episodic metrics joined to worst-burn
severity + traits (`pct_high_pct, pct_burned_pct, sev_mean_burned, DRAIN_SQKM,
ELEV_MEAN_M_BASIN, SLOPE_PCT, KFACT_UP`).

**`step17_pooled_doseresponse.csv`** — pooled spike rate by `% burned` bin.

**`step18_ndvi_site_summary.csv`** — `GAGE_ID, ndvi_min_anom, ndvi_drop_mag,
exceed_freq_1yr` (NDVI post-fire drop vs spike frequency).

**`step19_metrics.txt`** — spike base rate; ROC/PR-AUC for setting+flow vs +fire; top
features.

## Key numbers (headline)

- Model B: turbidity R²(log)=0.45 / Spearman 0.67; DOC 0.29 / 0.58 (leave-watersheds-out).
- Model A: baseline fit R²=0.87; median post-fire effect ×0.99 (flow-controlled; no chronic change).
- Episodic: post-fire spike rate 25.8% (0–1 yr) / 23.4% (0–2 yr) vs 5% baseline (~5× / ~4.7×);
  site-level: all 23 differences positive → sign/Wilcoxon p=1.2e-7 (exact floor at n=23; 19 clear, 4 within noise); peaks 91–180 d, recovers by >2 yr.
- Dose (symmetric null, n=23): `% burned` ρ≈+0.04; NDVI-drop ρ≈−0.24, p=0.27; elevation ρ=+0.23, p=0.29
  (neither severity nor setting significant; min. detectable |ρ|≈0.57 at 80% power — sample resolves neither).
- Predictive: spike-day ROC-AUC 0.57 (setting+flow) → 0.71 (+fire, +0.14); `days_since_fire` #1.
