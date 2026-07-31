"""
STEP 13 of the redesign  (Phase 2: feature engineering)
=======================================================
Build the OBSERVATION-LEVEL feature matrix that both models consume.

Plain-language summary
----------------------
Every water-quality measurement becomes one row. For each row (a watershed on a
date) we attach the drivers of turbidity/DOC:
  * discharge (that day + 3/7-day means + anomaly vs the watershed's median)
  * antecedent precipitation (cumulative 1/3/7/14/30-day) and temperature
  * days since the most recent fire in that watershed + that fire's burn severity
  * static watershed characteristics (slope, soils, land cover, climate normals)
  * season (month, day-of-year sin/cos)

Attaching the fire by "most recent fire on/before this date" means:
  - rows BEFORE any fire are natural PRE-fire baselines (post_fire=0, severity=0),
  - rows after a fire carry days_since_fire + severity,
  - watersheds that burned repeatedly are handled automatically (each row uses its
    latest preceding fire) -- no clean-window filtering required.

Outputs (one row per measurement):
  data/observation_features_turbidity.csv.gz   (grab NTU/FNU + continuous FNU)
  data/observation_features_doc.csv.gz          (grab DOC mg/L)
  data/observation_features_fdom.csv.gz         (continuous fDOM, DOC proxy)

No leakage: no feature is derived from the measured value being predicted.
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd

# ============================================================================
# CONFIG
# ============================================================================
CUM_PPT_WIN = [1, 3, 7, 14, 30]     # antecedent precip windows (days)
Q_MA_WIN    = [3, 7]                # discharge moving-average windows
T_MA_WIN    = [3, 7]               # temperature moving-average windows
MIN_OBS_PER_WS = 5                  # drop watersheds with fewer usable rows
DSF_SENTINEL = 9999                 # days_since_fire for pre-fire / unburned rows

TARGETS = {
    "turbidity": {"grab": "turbidity_all.csv",
                  "cont": "continuous_turbidity_daily.csv", "cont_val": "turbidity_fnu"},
    "doc":       {"grab": "doc_all.csv", "cont": None, "cont_val": None},
    "fdom":      {"grab": None, "cont": "fdom_daily.csv", "cont_val": "fdom_qse"},
}

# static GAGES-II features (STAID-keyed) -> (file, columns)
STATIC = {
    "conterm_basinid.txt":    ["DRAIN_SQKM"],
    "conterm_topo.txt":       ["ELEV_MEAN_M_BASIN", "SLOPE_PCT", "RRMEAN"],
    "conterm_soils.txt":      ["KFACT_UP", "PERMAVE", "AWCAVE", "SANDAVE", "CLAYAVE"],
    "conterm_climate.txt":    ["PPTAVG_BASIN", "T_AVG_BASIN", "SNOW_PCT_PRECIP"],
    "conterm_hydro.txt":      ["BFI_AVE", "TOPWET"],
    "conterm_lc06_basin.txt": ["FORESTNLCD06", "SHRUBNLCD06", "GRASSNLCD06"],
}
STATIC_NODATA = [-999, -9999, -9998]


def find_base_dir() -> Path:
    candidates = [_ROOT]
    try:
        candidates.append(Path(__file__).resolve().parents[1])
    except NameError:
        pass
    candidates += [Path.cwd(), Path.cwd().parent,
                   _ROOT]
    for c in candidates:
        if c and (c / "data").is_dir():
            return c
    raise SystemExit("ERROR: could not find project root containing 'Clean Data'.")


BASE_DIR = find_base_dir()
CLEAN    = BASE_DIR / "data"
GCSV     = CLEAN / "gagesii"


# ---------------------------------------------------------------------------
# shared inputs (loaded once)
# ---------------------------------------------------------------------------
def load_site_map() -> pd.DataFrame:
    m = pd.read_csv(CLEAN / "site_watershed_map_final.csv",
                    dtype={"site_id": str, "GAGE_ID": str})
    return m[["site_id", "GAGE_ID", "is_outlet"]]


def load_fires() -> pd.DataFrame:
    f = pd.read_csv(CLEAN / "fire_watershed_events.csv", dtype={"GAGE_ID": str})
    f["ig_date"] = pd.to_datetime(f["ig_date"], errors="coerce")
    f["burnbndac_acres"] = pd.to_numeric(f.get("burnbndac_acres"), errors="coerce")
    return f.dropna(subset=["ig_date"])


def load_severity() -> pd.DataFrame:
    s = pd.read_csv(CLEAN / "burn_severity.csv", dtype={"GAGE_ID": str})
    keep = ["GAGE_ID", "fire_year", "pct_unburned_low", "pct_low", "pct_moderate",
            "pct_high", "pct_burned_any", "sev_mean_burned"]
    return s[[c for c in keep if c in s.columns]]


def _grouped_roll(df, key, val, win, how):
    """Rolling sum/mean within each key group (rows sorted by date)."""
    r = df.groupby(key, sort=False)[val].rolling(win, min_periods=1)
    s = (r.sum() if how == "sum" else r.mean())
    return s.reset_index(level=0, drop=True)


def load_climate_features() -> pd.DataFrame:
    c = pd.read_csv(CLEAN / "climate_daily.csv", dtype={"STAID": str})
    c["date"] = pd.to_datetime(c["date"], errors="coerce")
    c = c.dropna(subset=["STAID", "date"]).sort_values(["STAID", "date"])
    if "ppt" in c.columns:
        for w in CUM_PPT_WIN:
            c[f"cum_ppt_{w}"] = _grouped_roll(c, "STAID", "ppt", w, "sum")
    if "tmean" in c.columns:
        for w in T_MA_WIN:
            c[f"tmean_ma{w}"] = _grouped_roll(c, "STAID", "tmean", w, "mean")
    return c.rename(columns={"STAID": "GAGE_ID"})


def load_discharge_features() -> pd.DataFrame:
    d = pd.read_csv(CLEAN / "discharge_daily.csv", dtype={"STAID": str})
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["discharge_cfs"] = pd.to_numeric(d["discharge_cfs"], errors="coerce")
    d = d.dropna(subset=["STAID", "date", "discharge_cfs"]).sort_values(["STAID", "date"])
    for w in Q_MA_WIN:
        d[f"Q_ma{w}"] = _grouped_roll(d, "STAID", "discharge_cfs", w, "mean")
    med = d.groupby("STAID")["discharge_cfs"].median().rename("Q_med")
    d = d.merge(med, on="STAID")
    d["Q_anom"] = d["discharge_cfs"] / (d["Q_med"] + 1e-6)
    d["log_Q"] = np.log1p(d["discharge_cfs"].clip(lower=0))
    return d.rename(columns={"STAID": "GAGE_ID"}).drop(columns="Q_med")


def load_static() -> pd.DataFrame:
    merged = None
    for fname, cols in STATIC.items():
        head = pd.read_csv(GCSV / fname, nrows=0)
        keep = [c for c in cols if c in head.columns]
        df = pd.read_csv(GCSV / fname, usecols=["STAID"] + keep, dtype={"STAID": str})
        df["STAID"] = df["STAID"].str.strip()
        for c in keep:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df[keep] = df[keep].replace(STATIC_NODATA, np.nan)
        merged = df if merged is None else merged.merge(df, on="STAID", how="outer")
    return merged.rename(columns={"STAID": "GAGE_ID"})


def load_ndvi():
    p = CLEAN / "ndvi_ts.csv"
    if not p.exists():
        return None
    n = pd.read_csv(p, dtype={"GAGE_ID": str})
    n["date"] = pd.to_datetime(n["date"], errors="coerce")
    return n.dropna(subset=["GAGE_ID", "date"]).sort_values("date")


# ---------------------------------------------------------------------------
def build_observations(cfg, site_map, burned) -> pd.DataFrame:
    frames = []
    if cfg["grab"]:
        g = pd.read_csv(CLEAN / cfg["grab"], usecols=["site_id", "date", "value"],
                        dtype={"site_id": str})
        g = g.merge(site_map, on="site_id", how="inner")
        g["date"] = pd.to_datetime(g["date"], errors="coerce")
        g["value"] = pd.to_numeric(g["value"], errors="coerce")
        g["source"] = "grab"
        frames.append(g[["GAGE_ID", "site_id", "date", "value", "is_outlet", "source"]])
    if cfg["cont"]:
        c = pd.read_csv(CLEAN / cfg["cont"], dtype={"STAID": str})
        c = c.rename(columns={"STAID": "GAGE_ID", cfg["cont_val"]: "value"})
        c["date"] = pd.to_datetime(c["date"], errors="coerce")
        c["value"] = pd.to_numeric(c["value"], errors="coerce")
        c["site_id"] = "USGS-" + c["GAGE_ID"]
        c["is_outlet"] = True
        c["source"] = "continuous"
        frames.append(c[["GAGE_ID", "site_id", "date", "value", "is_outlet", "source"]])
    obs = pd.concat(frames, ignore_index=True).dropna(subset=["GAGE_ID", "date", "value"])
    obs = obs[(obs["value"] >= 0) & obs["GAGE_ID"].isin(burned)]
    return obs.reset_index(drop=True)


def attach_features(obs, fires, sev, clim, disch, static, ndvi) -> pd.DataFrame:
    obs = obs.sort_values("date").reset_index(drop=True)

    # most recent fire on/before each observation
    fa = (fires[["GAGE_ID", "ig_date", "fire_year", "burnbndac_acres"]]
          .sort_values("ig_date").rename(columns={"ig_date": "date"}))
    fa["fire_ig_date"] = fa["date"]
    m = pd.merge_asof(obs, fa, on="date", by="GAGE_ID", direction="backward")
    m["days_since_fire"] = (m["date"] - m["fire_ig_date"]).dt.days
    m["post_fire"] = m["fire_ig_date"].notna().astype(int)

    # severity of that fire
    m = m.merge(sev, on=["GAGE_ID", "fire_year"], how="left")

    # dynamic drivers
    m = m.merge(clim, on=["GAGE_ID", "date"], how="left")
    m = m.merge(disch, on=["GAGE_ID", "date"], how="left")
    if ndvi is not None:
        m = pd.merge_asof(m.sort_values("date"), ndvi, on="date", by="GAGE_ID",
                          direction="backward")

    # static + basin size
    m = m.merge(static, on="GAGE_ID", how="left")
    ba = (pd.read_csv(CLEAN / "site_watershed_map_final.csv",
                      dtype={"GAGE_ID": str})
          .groupby("GAGE_ID")["basin_area_km2"].first().reset_index())
    m = m.merge(ba, on="GAGE_ID", how="left")

    # season
    m["month"] = m["date"].dt.month
    doy = m["date"].dt.dayofyear
    m["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    m["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # fill fire/severity for pre-fire rows
    sev_cols = ["pct_unburned_low", "pct_low", "pct_moderate", "pct_high",
                "pct_burned_any", "sev_mean_burned"]
    for c in sev_cols:
        if c in m.columns:
            m[c] = m[c].fillna(0.0)
    m["days_since_fire"] = m["days_since_fire"].fillna(DSF_SENTINEL)
    m["burnbndac_acres"] = m["burnbndac_acres"].fillna(0.0)
    m["is_outlet"] = m["is_outlet"].astype(int)
    return m


def screen_and_report(m, name):
    # require core dynamic coverage (flow + a precip window)
    core = [c for c in ["discharge_cfs", "cum_ppt_7"] if c in m.columns]
    before = len(m)
    m = m.dropna(subset=core)
    # drop sparse watersheds
    counts = m.groupby("GAGE_ID")["value"].transform("size")
    m = m[counts >= MIN_OBS_PER_WS].copy()

    out = CLEAN / f"observation_features_{name}.csv.gz"
    m.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"\n--- {name.upper()} ---")
    print(f"  rows after feature-join       : {before:,}")
    print(f"  rows with flow+precip coverage: {len(m):,} "
          f"(dropped {before - len(m):,})")
    print(f"  watersheds (>= {MIN_OBS_PER_WS} obs)   : {m['GAGE_ID'].nunique():,}")
    if len(m):
        print(f"  pre-fire / post-fire rows     : "
              f"{(m['post_fire'] == 0).sum():,} / {(m['post_fire'] == 1).sum():,}")
        print(f"  source (grab/continuous)      : "
              + m["source"].value_counts().to_dict().__repr__())
        print(f"  date span                     : "
              f"{m['date'].min().date()} .. {m['date'].max().date()}")
    print(f"  saved -> {out.name}")
    return m


# ============================================================================
def main():
    print("=" * 74)
    print("STEP 13: BUILD OBSERVATION-LEVEL FEATURES")
    print("=" * 74)
    print(f"Project root: {BASE_DIR}")
    print("Loading shared inputs (fires, severity, climate, discharge, static)...")
    site_map = load_site_map()
    fires    = load_fires()
    burned   = set(fires["GAGE_ID"])
    sev      = load_severity()
    clim     = load_climate_features()
    disch    = load_discharge_features()
    static   = load_static()
    ndvi     = load_ndvi()
    print(f"  burned watersheds: {len(burned):,} | "
          f"NDVI: {'present' if ndvi is not None else 'not yet (skipped)'}")

    for name, cfg in TARGETS.items():
        if (cfg["grab"] and (CLEAN / cfg["grab"]).exists()) or \
           (cfg["cont"] and (CLEAN / cfg["cont"]).exists()):
            obs = build_observations(cfg, site_map, burned)
            m = attach_features(obs, fires, sev, clim, disch, static, ndvi)
            screen_and_report(m, name)
        else:
            print(f"\n--- {name.upper()} --- inputs not found, skipped")

    print("\n" + "=" * 74)
    print("STEP 13 DONE. Feature tables ready for Step 14 (per-site) and 15 (cross-ws).")
    print("=" * 74)


if __name__ == "__main__":
    main()
