"""
STEP 6 of the wildfire water-quality ML pipeline  (your original "Step 5")
==========================================================================
MERGE everything into ONE modeling table: one row per watershed-fire event with
    watershed features + burn severity + precipitation + the two targets.

Plain-language summary
----------------------
Spine = the events that have a usable target (Step 4). Onto each we join:
  1. Burn severity (Step 5)                 on GAGE_ID + fire_year
  2. GAGES-II watershed features            on GAGE_ID == STAID
  3. PRISM precipitation (event-specific)   via nearest watershed-centroid match

PRISM precip features (per event, from that watershed's matched PRISM point):
  * ppt_pre_365     : total precip in the 12 months BEFORE ignition (antecedent).
  * ppt_post_90     : total precip in the ~3 months AFTER ignition -- the rain /
                      snowmelt that actually mobilizes sediment and DOC.
  * ppt_mean_annual : long-term mean annual precip at that point (climatology).
NOTE: PRISM is MONTHLY, so the 90-day post window is approximated by 3 calendar
months. Flagged as a resolution limitation.

You asked to report how many watersheds map to UNIQUE vs SHARED PRISM points --
done at the end (each PRISM point was generated from a watershed centroid, so we
expect ~1:1 with near-zero match distance).

Output: data/modeling_table.csv
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd

# ============================================================================
# CONFIG: curated GAGES-II features (pre-fire, physical -- no streamflow outcome)
# ============================================================================
GAGES_FEATURES = {
    "conterm_basinid.txt":   ["DRAIN_SQKM", "HUC02", "LAT_GAGE", "LNG_GAGE"],
    "conterm_bas_morph.txt": ["BAS_COMPACTNESS", "LAT_CENT", "LONG_CENT"],
    "conterm_topo.txt":      ["ELEV_MEAN_M_BASIN", "ELEV_STD_M_BASIN", "SLOPE_PCT",
                              "RRMEAN", "ASPECT_NORTHNESS", "ASPECT_EASTNESS"],
    "conterm_soils.txt":     ["KFACT_UP", "PERMAVE", "AWCAVE", "CLAYAVE", "SILTAVE",
                              "SANDAVE", "ROCKDEPAVE", "OMAVE", "BDAVE",
                              "HGA", "HGB", "HGC", "HGD"],
    "conterm_climate.txt":   ["PPTAVG_BASIN", "T_AVG_BASIN", "SNOW_PCT_PRECIP",
                              "PET", "PRECIP_SEAS_IND"],
    "conterm_hydro.txt":     ["BFI_AVE", "TOPWET", "STREAMS_KM_SQ_KM", "RUNAVE7100"],
    "conterm_lc06_basin.txt":["FORESTNLCD06", "EVERGRNLCD06", "SHRUBNLCD06",
                              "GRASSNLCD06", "BARRENNLCD06"],
}
GAGES_NODATA = [-999, -9999, -9998]     # GAGES-II missing-value sentinels


def find_base_dir() -> Path:
    candidates = [_ROOT]
    try:
        candidates.append(Path(__file__).resolve().parents[1])
    except NameError:
        pass
    candidates += [Path.cwd(), Path.cwd().parent,
                   _ROOT]
    for c in candidates:
        if c and (c / "data" / "raw").is_dir():
            return c
    raise SystemExit("ERROR: could not find project root containing 'Raw Data'.")


BASE_DIR   = find_base_dir()
CLEAN      = BASE_DIR / "data"
GCSV       = CLEAN / "gagesii"
PRISM_DIRS = [BASE_DIR / "data" / "raw" / "PRISM 2005-2014",
              BASE_DIR / "data" / "raw" / "PRISM 2015-2024"]
OUT_CSV    = CLEAN / "modeling_table.csv"


# ---------------------------------------------------------------------------
# GAGES-II features
# ---------------------------------------------------------------------------
def load_gages_features(gage_ids: set) -> pd.DataFrame:
    print("\nAssembling GAGES-II watershed features...")
    merged = None
    for fname, cols in GAGES_FEATURES.items():
        path = GCSV / fname
        head = pd.read_csv(path, nrows=0)
        keep = [c for c in cols if c in head.columns]
        missing = set(cols) - set(keep)
        if missing:
            print(f"  [WARN] {fname}: columns not found -> {sorted(missing)}")
        df = pd.read_csv(path, usecols=["STAID"] + keep, dtype={"STAID": str})
        df["STAID"] = df["STAID"].str.strip()
        df = df[df["STAID"].isin(gage_ids)]
        for c in keep:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df[keep] = df[keep].replace(GAGES_NODATA, np.nan)
        merged = df if merged is None else merged.merge(df, on="STAID", how="outer")
        print(f"  {fname:26s} -> {len(keep)} feature(s)")
    print(f"  GAGES features for {len(merged):,} watersheds, "
          f"{merged.shape[1]-1} columns")
    return merged.rename(columns={"STAID": "GAGE_ID"})


# ---------------------------------------------------------------------------
# PRISM precipitation
# ---------------------------------------------------------------------------
def load_prism_points():
    """Parse all PRISM files -> per-point monthly series. Handles the 10-line
    metadata preamble and the .later / later filename variants automatically."""
    print("\nParsing PRISM precipitation files...")
    frames = []
    for d in PRISM_DIRS:
        files = sorted(d.glob("*.csv"))
        print(f"  {d.name}: {len(files)} file(s)")
        for f in files:
            # find the real header row (starts with 'Name,Longitude')
            hdr = 0
            with open(f, encoding="latin-1") as fh:
                for i, line in enumerate(fh):
                    if line.startswith("Name,Longitude"):
                        hdr = i
                        break
            df = pd.read_csv(f, skiprows=hdr, encoding="latin-1")
            df = df.rename(columns={"Longitude": "lon", "Latitude": "lat",
                                    "Date": "date", "ppt (mm)": "ppt"})
            df = df[["lon", "lat", "date", "ppt"]].dropna()
            frames.append(df)
    allp = pd.concat(frames, ignore_index=True)
    allp["lon"] = pd.to_numeric(allp["lon"], errors="coerce")
    allp["lat"] = pd.to_numeric(allp["lat"], errors="coerce")
    allp["ppt"] = pd.to_numeric(allp["ppt"], errors="coerce")
    allp["month"] = pd.to_datetime(allp["date"], format="%Y-%m",
                                   errors="coerce").values.astype("datetime64[M]")
    allp = allp.dropna(subset=["lon", "lat", "ppt", "month"])
    # unique point = rounded (lon, lat)
    allp["pt"] = (allp["lon"].round(4).astype(str) + "_"
                  + allp["lat"].round(4).astype(str))
    allp = allp.drop_duplicates(subset=["pt", "month"])

    pts = allp.drop_duplicates("pt")[["pt", "lon", "lat"]].reset_index(drop=True)
    # one groupby pass (O(n)) instead of a per-point rescan
    series = {pt: (g["month"].values, g["ppt"].values.astype(float))
              for pt, g in allp.sort_values("month").groupby("pt")}
    print(f"  {len(pts):,} unique PRISM points, "
          f"{allp['month'].min()} -> {allp['month'].max()}")
    return pts, series


PRISM_TOL_DEG = 0.02   # ~2 km. PRISM was generated from GAGE coords, so a true
                       # match is ~0. Beyond this, the watershed simply isn't in
                       # the PRISM set -> leave precip NaN (don't borrow a
                       # distant point's rainfall).


def match_watersheds_to_prism(cent: pd.DataFrame, pts: pd.DataFrame):
    """Match each watershed to its PRISM point by the GAGE coordinate, accepting
    only matches within PRISM_TOL_DEG. Watersheds not in the PRISM set stay
    unmatched (precip NaN) rather than borrowing a distant point."""
    plon, plat = pts["lon"].values, pts["lat"].values
    matched_pt, dist = [], []
    for r in cent.itertuples(index=False):
        if pd.isna(r.LNG_GAGE) or pd.isna(r.LAT_GAGE):
            matched_pt.append(None); dist.append(np.nan); continue
        d2 = (plon - r.LNG_GAGE) ** 2 + (plat - r.LAT_GAGE) ** 2
        j = int(np.argmin(d2))
        d = float(np.sqrt(d2[j]))
        if d <= PRISM_TOL_DEG:
            matched_pt.append(pts["pt"].iat[j]); dist.append(d)
        else:
            matched_pt.append(None); dist.append(d)   # keep dist for reporting
    out = cent[["GAGE_ID"]].copy()
    out["prism_pt"] = matched_pt
    out["prism_match_deg"] = dist
    return out


def event_precip(series, pt, ig_date):
    """(ppt_pre_365, ppt_post_90, ppt_mean_annual) for one event."""
    if pt is None or pt not in series:
        return np.nan, np.nan, np.nan
    months, ppt = series[pt]
    igm = np.datetime64(pd.Timestamp(ig_date), "M")
    pre  = ppt[(months >= igm - np.timedelta64(12, "M")) & (months < igm)]
    post = ppt[(months >= igm) & (months <= igm + np.timedelta64(2, "M"))]
    ann  = ppt.sum() / (len(months) / 12.0) if len(months) else np.nan
    ppt_pre  = pre.sum()  if len(pre)  else np.nan
    ppt_post = post.sum() if len(post) else np.nan
    return ppt_pre, ppt_post, ann


# ============================================================================
def main():
    print("=" * 78)
    print("STEP 6: MERGE -> FINAL MODELING TABLE")
    print("=" * 78)
    print(f"Project root: {BASE_DIR}")

    # ---- spine: events with a usable target -------------------------------
    tg = pd.read_csv(CLEAN / "targets.csv", dtype={"GAGE_ID": str})
    tg["ig_date"] = pd.to_datetime(tg["ig_date"])
    spine = tg[tg["has_turb_target"] | tg["has_doc_target"]].copy()
    print(f"\nSpine (events with a usable target): {len(spine):,} rows, "
          f"{spine['GAGE_ID'].nunique():,} watersheds")

    # ---- 1) burn severity --------------------------------------------------
    sev = pd.read_csv(CLEAN / "burn_severity.csv", dtype={"GAGE_ID": str})
    m = spine.merge(sev, on=["GAGE_ID", "fire_year"], how="left")
    n_no_sev = m["pct_burned_any"].isna().sum()
    print(f"Joined burn severity: {n_no_sev:,} events without a severity match")

    # ---- 2) GAGES-II features ---------------------------------------------
    feats = load_gages_features(set(spine["GAGE_ID"]))
    m = m.merge(feats, on="GAGE_ID", how="left")

    # ---- 3) PRISM precipitation -------------------------------------------
    pts, series = load_prism_points()
    cent = feats[["GAGE_ID", "LONG_CENT", "LAT_CENT",
                  "LNG_GAGE", "LAT_GAGE"]].drop_duplicates("GAGE_ID")
    wp = match_watersheds_to_prism(cent, pts)
    m = m.merge(wp, on="GAGE_ID", how="left")

    print("\nComputing event-specific precipitation...")
    pre, post, ann = [], [], []
    for r in m.itertuples(index=False):
        a, b, c = event_precip(series, r.prism_pt, r.ig_date)
        pre.append(a); post.append(b); ann.append(c)
    m["ppt_pre_365"] = pre
    m["ppt_post_90"] = post
    m["ppt_mean_annual"] = ann

    m.to_csv(OUT_CSV, index=False)

    # ============================ REPORT ===================================
    feat_cols = [c for cols in GAGES_FEATURES.values() for c in cols]
    sev_cols  = ["pct_unburned_low", "pct_low", "pct_moderate", "pct_high",
                 "pct_burned_any", "sev_mean_burned"]
    ppt_cols  = ["ppt_pre_365", "ppt_post_90", "ppt_mean_annual"]

    print("\n" + "=" * 78)
    print("RESULTS")
    print("=" * 78)
    print(f"Modeling table: {len(m):,} rows x {m.shape[1]} columns -> {OUT_CSV.name}")

    # PRISM unique vs shared (among watersheds matched within tolerance)
    vc = wp["prism_pt"].value_counts()
    shared = vc[vc > 1]
    n_match = wp["prism_pt"].notna().sum()
    n_unmatch = wp["prism_pt"].isna().sum()
    md = wp.loc[wp["prism_pt"].notna(), "prism_match_deg"]
    print(f"\nPRISM match (gage coord, tolerance {PRISM_TOL_DEG} deg):")
    print(f"  matched within tolerance : {n_match:,} watersheds")
    print(f"  NOT in PRISM set (NaN)   : {n_unmatch:,} watersheds  <- precip left blank")
    if len(md):
        print(f"  matched distance (deg) median/max: {md.median():.5f} / {md.max():.5f}")
    print(f"  watersheds -> UNIQUE PRISM point : {(vc == 1).sum():,}")
    print(f"  watersheds -> SHARED PRISM point : {int(shared.sum()) if len(shared) else 0:,} "
          f"(across {len(shared):,} shared points)")

    # missingness on key blocks
    print("\nMissingness (fraction NaN) on key feature blocks:")
    for label, cols in [("severity", sev_cols), ("precip", ppt_cols),
                        ("gages", feat_cols)]:
        cols = [c for c in cols if c in m.columns]
        worst = m[cols].isna().mean().sort_values(ascending=False)
        top = worst.head(3)
        print(f"  {label:9s}: worst -> "
              + ", ".join(f"{k}={v:.0%}" for k, v in top.items()))

    # final modelable N per target (clean window + target + core features present)
    core = [c for c in ["pct_burned_any", "ppt_post_90", "SLOPE_PCT",
                        "DRAIN_SQKM", "KFACT_UP"] if c in m.columns]
    core_noppt = [c for c in core if c != "ppt_post_90"]
    ok_core   = m[core].notna().all(axis=1)
    ok_noppt  = m[core_noppt].notna().all(axis=1)
    for tgt in ["turb", "doc"]:
        base = m[f"has_{tgt}_target"] & m["clean_window"]
        with_ppt = m[base & ok_core]
        no_ppt   = m[base & ok_noppt]
        lost_ws = no_ppt["GAGE_ID"].nunique() - with_ppt["GAGE_ID"].nunique()
        print(f"\n{tgt.upper()} modelable (clean window + core features): "
              f"{len(with_ppt):,} rows across {with_ppt['GAGE_ID'].nunique():,} watersheds")
        print(f"   (without the precip requirement: "
              f"{no_ppt['GAGE_ID'].nunique():,} watersheds -> "
              f"{lost_ws:,} lost to missing PRISM precip)")
    print("=" * 78)


if __name__ == "__main__":
    main()
