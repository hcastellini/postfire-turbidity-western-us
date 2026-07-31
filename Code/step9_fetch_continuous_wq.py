"""
STEP 9 of the redesign  (Phase 1: data acquisition)
===================================================
FETCH USGS continuous (daily-value) TURBIDITY and fDOM for burned watersheds.

Plain-language summary
----------------------
Grab samples are sparse and noisy. Many USGS gages also run in-situ sensors that
report DAILY turbidity and fluorescent dissolved organic matter (fDOM, a DOC proxy).
Pulling these turns a handful of grab samples into thousands of daily observations
per site -- the main lever for a stronger, more general model.

  * Turbidity : USGS parameter 63680  (formazin nephelometric units, FNU)
  * fDOM      : USGS parameter 32295  (quinine sulfate equiv., ug/L QSE) = DOC proxy

The KEY OUTPUT is the coverage report: how many of your burned watersheds actually
have continuous turbidity / fDOM. Files:
  data/continuous_turbidity_daily.csv   (STAID, date, turbidity_fnu)
  data/fdom_daily.csv                   (STAID, date, fdom_qse)

Needs internet + `dataretrieval`.  Defaults to a small TEST batch first.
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
START, END  = "2004-01-01", "2024-12-31"
LIMIT_SITES = 0# >0 = test on this many gages first; set 0 for ALL
CHUNK       = 40      # gages per NWIS request (avoid over-long URLs)
PAUSE_SEC   = 0.3

PCODES = {"63680": ("turbidity_fnu", "FNU"),
          "32295": ("fdom_qse", "QSE ug/L")}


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


def value_col(df, pcode):
    """Pick the daily value column for a pcode, preferring the Mean statistic."""
    cands = [c for c in df.columns if pcode in c and not c.endswith("_cd")]
    if not cands:
        return None
    mean = [c for c in cands if "Mean" in c or c.endswith("_00003")]
    return (mean or cands)[0]


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def main():
    print("=" * 74)
    print("STEP 9: FETCH CONTINUOUS TURBIDITY + fDOM")
    print("=" * 74)
    print(f"Project root: {BASE_DIR}")

    ev = pd.read_csv(CLEAN / "fire_watershed_events.csv", dtype={"GAGE_ID": str})
    sites = sorted(ev["GAGE_ID"].dropna().str.strip().unique())
    n_all = len(sites)
    if LIMIT_SITES and LIMIT_SITES > 0:
        print(f"[TEST MODE] LIMIT_SITES={LIMIT_SITES} of {n_all} gages. Set 0 for all.")
        sites = sites[:LIMIT_SITES]
    print(f"Querying {len(sites)} gage(s) for {list(PCODES)} , {START}..{END}\n")

    store = {pc: [] for pc in PCODES}
    for ci, chunk in enumerate(chunks(sites, CHUNK), 1):
        try:
            out = nwis.get_dv(sites=chunk, parameterCd=list(PCODES),
                              start=START, end=END)
            df = out[0] if isinstance(out, tuple) else out
        except Exception as ex:
            print(f"  chunk {ci}: ERROR {type(ex).__name__}: {str(ex)[:60]}")
            time.sleep(PAUSE_SEC); continue
        if df is None or len(df) == 0:
            print(f"  chunk {ci}: no continuous data for these {len(chunk)} gages")
            time.sleep(PAUSE_SEC); continue

        d = df.reset_index()
        dtcol = "datetime" if "datetime" in d.columns else d.columns[0]
        got = []
        for pc, (label, _unit) in PCODES.items():
            vc = value_col(d, pc)
            if vc is None:
                continue
            sub = d[["site_no", dtcol, vc]].copy()
            sub.columns = ["STAID", "date", label]
            sub[label] = pd.to_numeric(sub[label], errors="coerce")
            sub = sub.dropna(subset=[label])
            if len(sub):
                store[pc].append(sub)
                got.append(f"{label}:{sub['STAID'].nunique()} site(s)")
        print(f"  chunk {ci} ({len(chunk)} gages): "
              + (", ".join(got) if got else "no turbidity/fDOM"))
        time.sleep(PAUSE_SEC)

    # ---- assemble + save ---------------------------------------------------
    print("\n" + "=" * 74)
    print("RESULTS  (coverage = the sample-size unlock)")
    print("=" * 74)
    summary = {}
    outfiles = {"63680": CLEAN / "continuous_turbidity_daily.csv",
                "32295": CLEAN / "fdom_daily.csv"}
    for pc, (label, unit) in PCODES.items():
        if store[pc]:
            allp = pd.concat(store[pc], ignore_index=True)
            allp["date"] = pd.to_datetime(allp["date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
            allp = allp.drop_duplicates(subset=["STAID", "date"])
            allp.to_csv(outfiles[pc], index=False)
            nS = allp["STAID"].nunique()
            summary[label] = (nS, len(allp))
            print(f"{label:16s}({unit}): {nS} watershed(s), {len(allp):,} daily rows "
                  f"-> {outfiles[pc].name}")
        else:
            summary[label] = (0, 0)
            print(f"{label:16s}({unit}): 0 watersheds have this sensor")

    tset = LIMIT_SITES if (LIMIT_SITES and LIMIT_SITES > 0) else n_all
    print(f"\nOut of {tset} gages queried:")
    print(f"  continuous TURBIDITY : {summary['turbidity_fnu'][0]}")
    print(f"  continuous fDOM(DOC) : {summary['fdom_qse'][0]}")
    if LIMIT_SITES and LIMIT_SITES > 0:
        print("\n[TEST MODE] Looks reasonable? Set LIMIT_SITES=0 and re-run for all gages.")
    print("=" * 74)


if __name__ == "__main__":
    main()
