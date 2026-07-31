"""
STEP 8 of the redesign  (Phase 1: data acquisition)
===================================================
FETCH USGS daily mean DISCHARGE for every burned-watershed gage.

Plain-language summary
----------------------
Discharge (streamflow) is the dominant driver of turbidity/sediment transport and
was the biggest predictor MISSING from our first model. This script reads the gage
IDs of every watershed that had a fire (from Step 3's fire_watershed_events.csv) and
downloads daily mean discharge (USGS parameter 00060, statistic 00003 = mean) from
the NWIS web service, 2004-2024, into one tidy table.

Output: data/discharge_daily.csv   (columns: STAID, date, discharge_cfs)

IMPORTANT
---------
* Needs internet + the USGS `dataretrieval` package:  pip install dataretrieval
  (Colab: !pip install dataretrieval)
* Defaults to a 5-site TEST run so you can confirm it works before the full pull.
  Set LIMIT_SITES = 0 to fetch all gages.
"""

import time
from pathlib import Path
from _repo import ROOT as _ROOT

import pandas as pd

try:
    from dataretrieval import nwis
except ImportError:
    raise SystemExit("Missing 'dataretrieval'. Install:  pip install dataretrieval")

# ============================================================================
# CONFIG
# ============================================================================
START, END   = "2004-01-01", "2024-12-31"
LIMIT_SITES  = 0 # >0 = test on this many gages first; set 0 for ALL
PAUSE_SEC    = 0.2    # be polite to the NWIS service between calls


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
OUT_CSV  = CLEAN / "discharge_daily.csv"


def fetch_one(staid: str) -> pd.DataFrame:
    """Return tidy [STAID, date, discharge_cfs] for one gage, or empty df."""
    out = nwis.get_dv(sites=staid, parameterCd="00060", statCd="00003",
                      start=START, end=END)
    df = out[0] if isinstance(out, tuple) else out       # handle both API shapes
    if df is None or len(df) == 0:
        return pd.DataFrame()
    # daily-mean discharge column is like "00060_Mean"; skip the "_cd" flag column
    val_cols = [c for c in df.columns
                if c.startswith("00060") and not c.endswith("_cd")]
    if not val_cols:
        return pd.DataFrame()
    s = pd.to_numeric(df[val_cols[0]], errors="coerce")
    res = pd.DataFrame({
        "STAID": staid,
        "date": pd.to_datetime(df.index).tz_localize(None).normalize(),
        "discharge_cfs": s.values,
    })
    return res.dropna(subset=["discharge_cfs"])


def main():
    print("=" * 74)
    print("STEP 8: FETCH USGS DAILY DISCHARGE")
    print("=" * 74)
    print(f"Project root: {BASE_DIR}")

    ev = pd.read_csv(CLEAN / "fire_watershed_events.csv", dtype={"GAGE_ID": str})
    sites = sorted(ev["GAGE_ID"].dropna().str.strip().unique())
    if LIMIT_SITES and LIMIT_SITES > 0:
        print(f"[TEST MODE] LIMIT_SITES={LIMIT_SITES} -> fetching only the first "
              f"{LIMIT_SITES} of {len(sites)} gages. Set LIMIT_SITES=0 for all.")
        sites = sites[:LIMIT_SITES]
    print(f"Fetching daily discharge for {len(sites)} gage(s), {START}..{END}\n")

    parts, ok, empty, failed = [], 0, 0, 0
    for i, staid in enumerate(sites, 1):
        try:
            d = fetch_one(staid)
            if len(d):
                parts.append(d); ok += 1
                tag = f"{len(d):,} days  {d['date'].min().date()}..{d['date'].max().date()}"
            else:
                empty += 1; tag = "no discharge record"
        except Exception as ex:
            failed += 1; tag = f"ERROR {type(ex).__name__}: {str(ex)[:60]}"
        print(f"  [{i:>3}/{len(sites)}] {staid}: {tag}")
        time.sleep(PAUSE_SEC)

    if not parts:
        print("\nNo discharge data returned. Check internet / dataretrieval.")
        return
    allq = pd.concat(parts, ignore_index=True)
    allq["date"] = allq["date"].dt.strftime("%Y-%m-%d")
    allq.to_csv(OUT_CSV, index=False)

    print("\n" + "=" * 74)
    print("RESULTS")
    print("=" * 74)
    print(f"gages with discharge : {ok}   |   no record: {empty}   |   errors: {failed}")
    print(f"total daily rows     : {len(allq):,}")
    print(f"date span            : {allq['date'].min()} .. {allq['date'].max()}")
    print(f"Saved -> {OUT_CSV}")
    if LIMIT_SITES and LIMIT_SITES > 0:
        print("\n[TEST MODE] Looks good? Set LIMIT_SITES=0 and re-run for all gages.")
    print("=" * 74)


if __name__ == "__main__":
    main()
