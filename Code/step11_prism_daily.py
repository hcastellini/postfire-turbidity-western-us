"""
STEP 11 of the redesign  (Phase 1: data acquisition)
====================================================
DAILY PRISM climate -- EXPORT locations, then INGEST what you download.

Plain-language summary
----------------------
The first model used monthly precip; the redesign needs DAILY precip + temperature
so we can build antecedent-rainfall windows (1/3/7/14/30-day) -- the features that
actually drive storm-triggered turbidity. You already know how to pull PRISM time
series, so this script does two jobs:

  MODE = "export"  (runs when no daily files are present yet)
     Writes data/prism_locations.csv -- the GAGE coordinate of every burned
     watershed (the same coordinate your monthly PRISM matched to exactly). Pull
     DAILY ppt, tmin, tmax for these points and drop the CSV(s) into
     'Raw Data/PRISM Daily/'.

  MODE = "ingest"  (runs once those files exist)
     Parses the daily PRISM CSVs (same 'PRISM Time Series Data' format, header row
     'Name,Longitude,Latitude,...'), matches each point back to its watershed by
     coordinate, and writes data/climate_daily.csv (STAID, date, ppt, tmin, tmax).

MODE = "auto" picks export/ingest based on whether 'Raw Data/PRISM Daily/' has CSVs.
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd

# ============================================================================
# CONFIG
# ============================================================================
MODE = "auto"                 # "export" | "ingest" | "auto"
MATCH_TOL_DEG = 0.02          # coordinate match tolerance (~2 km), as in Step 6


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


BASE_DIR   = find_base_dir()
CLEAN      = BASE_DIR / "data"
GCSV       = CLEAN / "gagesii"
DAILY_DIR  = BASE_DIR / "data" / "raw" / "PRISM Daily"
LOC_CSV    = CLEAN / "prism_locations.csv"
LOC_NEW_CSV = CLEAN / "prism_locations_new.csv"
OUT_CSV    = CLEAN / "climate_daily.csv"


# ---------------------------------------------------------------------------
def gage_coords_for_burned() -> pd.DataFrame:
    """GAGE_ID + gage lat/long for every burned watershed."""
    ev = pd.read_csv(CLEAN / "fire_watershed_events.csv", dtype={"GAGE_ID": str})
    gids = set(ev["GAGE_ID"].dropna().str.strip())
    bid = pd.read_csv(GCSV / "conterm_basinid.txt", dtype={"STAID": str},
                      usecols=["STAID", "STANAME", "STATE", "LAT_GAGE", "LNG_GAGE"])
    bid["STAID"] = bid["STAID"].str.strip()
    b = bid[bid["STAID"].isin(gids)].copy()
    b["LAT_GAGE"] = pd.to_numeric(b["LAT_GAGE"], errors="coerce")
    b["LNG_GAGE"] = pd.to_numeric(b["LNG_GAGE"], errors="coerce")
    return b, len(gids)


# ---------------------------------------------------------------------------
def export_locations():
    b, n_gids = gage_coords_for_burned()
    miss = b["LAT_GAGE"].isna().sum()
    out = pd.DataFrame({
        "location_id": b["STAID"],
        "latitude":   b["LAT_GAGE"].round(6),
        "longitude":  b["LNG_GAGE"].round(6),
        "name":       b["STANAME"],
        "state":      b["STATE"],
    }).dropna(subset=["latitude", "longitude"])
    out.to_csv(LOC_CSV, index=False)

    # delta: only the watersheds we don't already have daily climate for
    existing = set()
    clim = CLEAN / "climate_daily.csv"
    if clim.exists():
        existing = set(pd.read_csv(clim, usecols=["STAID"], dtype=str)["STAID"]
                       .dropna().str.strip())
    new = out[~out["location_id"].isin(existing)]
    new.to_csv(LOC_NEW_CSV, index=False)

    print("=" * 74)
    print("STEP 11 (EXPORT MODE): PRISM daily locations")
    print("=" * 74)
    print(f"Burned watersheds: {n_gids}   |   with gage coords: {len(out)}"
          + (f"   |   missing coords: {miss}" if miss else ""))
    print(f"Already have daily climate for : {len(out) - len(new)}")
    print(f"NEW points to download         : {len(new)}")
    print(f"Wrote -> {LOC_CSV}  (all)  and  {LOC_NEW_CSV.name}  (delta)\n")
    print("NEXT (your part):")
    print(f"  1. Pull DAILY PRISM for the {len(new)} NEW points in "
          f"{LOC_NEW_CSV.name}")
    print("     -- variables: ppt, tmin, tmax ; daily ; 2004-01-01 .. 2024-12-31.")
    print("     (If you'd rather just redo everything, use prism_locations.csv.)")
    print("  2. Save the downloaded CSV(s) into (alongside the existing ones):")
    print(f"       {DAILY_DIR}")
    print("  3. Re-run this script -- it switches to INGEST mode and rebuilds")
    print("     climate_daily.csv from ALL daily files.")
    print("\nFirst few NEW locations:")
    print(new.head(5).to_string(index=False))
    print("=" * 74)


# ---------------------------------------------------------------------------
def read_prism_daily_file(path: Path) -> pd.DataFrame:
    """Parse one daily PRISM 'time series' CSV (skips the metadata preamble)."""
    hdr = 0
    with open(path, encoding="latin-1") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Name,Longitude"):
                hdr = i
                break
    df = pd.read_csv(path, skiprows=hdr, encoding="latin-1")
    ren = {"Longitude": "lon", "Latitude": "lat", "Date": "date"}
    for c in df.columns:                       # variable columns vary by download
        cl = c.lower()
        if cl.startswith("ppt"):
            ren[c] = "ppt"
        elif cl.startswith("tmin"):
            ren[c] = "tmin"
        elif cl.startswith("tmax"):
            ren[c] = "tmax"
        elif cl.startswith("tmean"):
            ren[c] = "tmean"
    df = df.rename(columns=ren)
    keep = [c for c in ["lon", "lat", "date", "ppt", "tmin", "tmax", "tmean"]
            if c in df.columns]
    return df[keep].dropna(subset=["lon", "lat", "date"])


def ingest_daily():
    files = sorted(DAILY_DIR.glob("*.csv"))
    print("=" * 74)
    print("STEP 11 (INGEST MODE): building climate_daily.csv")
    print("=" * 74)
    print(f"Found {len(files)} daily PRISM file(s) in {DAILY_DIR}")

    frames = [read_prism_daily_file(f) for f in files]
    allp = pd.concat(frames, ignore_index=True)
    for c in ["lon", "lat", "ppt", "tmin", "tmax", "tmean"]:
        if c in allp.columns:
            allp[c] = pd.to_numeric(allp[c], errors="coerce")
    allp["date"] = pd.to_datetime(allp["date"], errors="coerce")
    allp = allp.dropna(subset=["lon", "lat", "date"])
    allp["pt"] = allp["lon"].round(4).astype(str) + "_" + allp["lat"].round(4).astype(str)
    print(f"  parsed {len(allp):,} point-days across {allp['pt'].nunique():,} points")

    # match each PRISM point to a burned-watershed gage coordinate
    b, _ = gage_coords_for_burned()
    b = b.dropna(subset=["LAT_GAGE", "LNG_GAGE"])
    glon, glat, gid = b["LNG_GAGE"].values, b["LAT_GAGE"].values, b["STAID"].values
    pts = allp.drop_duplicates("pt")[["pt", "lon", "lat"]]
    pt2gid, pt2d = {}, {}
    for r in pts.itertuples(index=False):
        d2 = (glon - r.lon) ** 2 + (glat - r.lat) ** 2
        j = int(np.argmin(d2)); d = float(np.sqrt(d2[j]))
        pt2gid[r.pt] = gid[j] if d <= MATCH_TOL_DEG else None
        pt2d[r.pt] = d
    allp["STAID"] = allp["pt"].map(pt2gid)
    matched_pts = sum(v is not None for v in pt2gid.values())
    print(f"  points matched to a watershed (<= {MATCH_TOL_DEG} deg): "
          f"{matched_pts}/{len(pts)}")

    out = allp.dropna(subset=["STAID"]).copy()
    cols = ["STAID", "date"] + [c for c in ["ppt", "tmin", "tmax", "tmean"]
                                if c in out.columns]
    out = out[cols].drop_duplicates(subset=["STAID", "date"])
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(OUT_CSV, index=False)

    print("\nRESULTS")
    print(f"  watersheds with daily climate: {out['STAID'].nunique():,}")
    print(f"  total point-days             : {len(out):,}")
    print(f"  date span                    : {out['date'].min()} .. {out['date'].max()}")
    print(f"  variables                    : {[c for c in cols if c not in ('STAID','date')]}")
    print(f"Saved -> {OUT_CSV}")
    print("=" * 74)


# ============================================================================
def main():
    have_daily = DAILY_DIR.is_dir() and any(DAILY_DIR.glob("*.csv"))
    mode = MODE if MODE != "auto" else ("ingest" if have_daily else "export")
    if mode == "export":
        export_locations()
    else:
        ingest_daily()


if __name__ == "__main__":
    main()
