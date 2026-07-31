# data/

Small, curated inputs that are hard to regenerate but tiny. The **bulk raw data is not
committed** (see "Obtaining the raw data" below); scripts resolve the repo root
automatically (`Code/_repo.py`), or set `WILDFIRE_ROOT` to point elsewhere.

## Committed here

| File(s) | What |
|---|---|
| `observation_features_{turbidity,doc,fdom}.csv.gz` | the **observation-level modeling tables** (one row per measurement, all features). Gzipped to stay under blob limits; pandas reads `.csv.gz` transparently. Regenerable by `step13_build_daily_features.py`. |
| `fire_watershed_events*.csv` | fire→watershed crosswalk (outlet-only, expanded, and final scoped) |
| `site_watershed_map*.csv` | water-quality site → GAGES-II basin crosswalk |
| `burn_severity.csv` | MTBS % area by severity class, per watershed |
| `ndvi_ts.csv` | MODIS NDVI time series per basin |
| `prism_locations*.csv` | gage/site coordinates for the manual PRISM pull |
| `us_states.geojson`, `ndvi_basins.geojson` | state outlines (Fig 1) and simplified basin polygons |
| `gagesii/` | the **8 GAGES-II attribute tables the scripts actually read** (basinid, topo, soils, climate, hydro, lc06_basin, bas_morph, + the variable dictionary) — a subset of the full GAGES-II release |
| `modeling_table.csv`, `targets.csv` | **v1 event-design artifacts** (provenance: the superseded cross-sectional design). Read **only** by `Code/superseded/`; no current script uses them. |

## Not committed (regenerated or downloaded)

Large intermediates the pipeline builds — `discharge_daily.csv`, `continuous_turbidity_daily.csv`,
`fdom_daily.csv`, `climate_daily.csv`, `turbidity_all.csv`, `doc_all.csv`, the raw
`observation_features_*.csv` — are produced by the pipeline and gitignored.

## Obtaining the raw data (place under `data/raw/`)

| Source | Product | Used by |
|---|---|---|
| USGS GAGES-II | basin **boundaries** (`data/raw/GAGES-II Boundary/`) and characteristics | steps 3, 5, 10, 12 |
| MTBS | annual CONUS burn-severity rasters + fire points | steps 1, 3, 5 |
| PRISM | daily ppt / tmax (manual pull; see `step11_prism_daily.py`) | step 11 |
| Water Quality Portal | turbidity + DOC results and station coords | steps 2, 10 |
| USGS NWIS | daily discharge (00060), continuous turbidity (63680), fDOM (32295) | steps 8, 9 |

See `run_all.sh` for the full order and which steps need raw data vs. run from the
committed subset.
