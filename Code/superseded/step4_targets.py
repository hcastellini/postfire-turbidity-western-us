"""
STEP 4 of the wildfire water-quality ML pipeline  (your original "Step 3")
==========================================================================
Compute the TARGET VARIABLES: post-fire peak minus pre-fire baseline, for both
turbidity and DOC, at each watershed-fire event.

Plain-language summary
----------------------
For every watershed-fire event from Step 3 (fire_watershed_events.csv):
  * PRE-FIRE BASELINE = mean of the outlet gage's measurements in the 365 days
    BEFORE ignition.
  * POST-FIRE PEAK    = max of the outlet gage's measurements in the 0-90 days
    AFTER ignition.
  * TARGET (delta)    = peak - baseline.
Done separately for turbidity and DOC.

Key rules (the science, made explicit)
--------------------------------------
* Usable sampling: an event yields a target ONLY if it has >= MIN_BASELINE_OBS
  measurements in the pre-window AND >= MIN_POST_OBS in the post-window.
* Overlapping fires: we flag prior_fire_within_365 (pollutes the baseline) and
  next_fire_within_90 (pollutes the peak). clean_window = neither. All events
  are written, but the report shows the clean-only N -- the honest sample.
* Turbidity units: peak(NTU) - baseline(FNU) is meaningless, so per watershed we
  keep only its DOMINANT turbidity unit family and flag any mixed-unit site.
  DOC is already all mg/L.

Output: data/targets.csv  (one row per watershed-fire event)
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd

# ============================================================================
# CONFIG
# ============================================================================
BASELINE_DAYS   = 365   # length of the pre-fire baseline window
POST_DAYS       = 90    # length of the post-fire peak window
MIN_BASELINE_OBS = 3    # need at least this many pre-fire measurements
MIN_POST_OBS     = 1    # need at least this many post-fire measurements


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


BASE_DIR = find_base_dir()
CLEAN    = BASE_DIR / "data"
OUT_CSV  = CLEAN / "targets.csv"


# ---------------------------------------------------------------------------
def load_events() -> pd.DataFrame:
    ev = pd.read_csv(CLEAN / "fire_watershed_events.csv", dtype={"GAGE_ID": str})
    ev["ig_date"] = pd.to_datetime(ev["ig_date"])
    print(f"Loaded {len(ev):,} watershed-fire events "
          f"across {ev['GAGE_ID'].nunique():,} watersheds.")
    return ev


def load_param_series(fname, burned, is_turbidity):
    """Load one WQ table, restrict to burned watersheds, enforce one turbidity
    unit per site, and return {staid: (dates[np], values[np])} plus mixed set."""
    cols = ["usgs_staid", "date", "value"] + (["unit_std"] if is_turbidity else [])
    df = pd.read_csv(CLEAN / fname, usecols=cols, dtype={"usgs_staid": str})
    df = df[df["usgs_staid"].isin(burned)].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "value"])

    mixed = set()
    if is_turbidity:
        # dominant unit per site; keep only rows in that unit
        nun = df.groupby("usgs_staid")["unit_std"].nunique()
        mixed = set(nun[nun > 1].index)
        dom = (df.groupby("usgs_staid")["unit_std"]
                 .agg(lambda s: s.value_counts().index[0]).rename("dom_unit"))
        df = df.merge(dom, on="usgs_staid")
        df = df[df["unit_std"] == df["dom_unit"]]

    series = {}
    for staid, g in df.groupby("usgs_staid"):
        g = g.sort_values("date")
        series[staid] = (g["date"].values.astype("datetime64[ns]"),
                         g["value"].values.astype(float))
    print(f"  {fname}: {len(series):,} burned watersheds have data"
          + (f"  ({len(mixed):,} had mixed turbidity units -> forced to dominant)"
             if is_turbidity else ""))
    return series, mixed


def window_stats(series, staid, ig_date):
    """Return (baseline_mean, peak_max, n_pre, n_post) for one event."""
    if staid not in series:
        return np.nan, np.nan, 0, 0
    dates, vals = series[staid]
    d0 = np.datetime64(ig_date)
    pre_lo = d0 - np.timedelta64(BASELINE_DAYS, "D")
    post_hi = d0 + np.timedelta64(POST_DAYS, "D")

    pre  = vals[(dates >= pre_lo) & (dates < d0)]
    post = vals[(dates >= d0) & (dates <= post_hi)]
    n_pre, n_post = len(pre), len(post)

    if n_pre >= MIN_BASELINE_OBS and n_post >= MIN_POST_OBS:
        return float(pre.mean()), float(post.max()), n_pre, n_post
    return np.nan, np.nan, n_pre, n_post


def overlap_flags(ev: pd.DataFrame) -> pd.DataFrame:
    """For each event, is there ANOTHER fire in the same watershed within the
    baseline window before, or the peak window after? Sorts by (GAGE_ID,
    ig_date) and writes flags positionally so rows stay aligned."""
    ev = ev.sort_values(["GAGE_ID", "ig_date"]).reset_index(drop=True)
    prior = np.zeros(len(ev), dtype=bool)
    nxt   = np.zeros(len(ev), dtype=bool)
    for _, grp in ev.groupby("GAGE_ID"):
        idx   = grp.index.values          # positions into the reset-index ev
        dates = grp["ig_date"].values
        for j, d in enumerate(dates):
            others = np.delete(dates, j)
            prior[idx[j]] = ((others >= d - np.timedelta64(BASELINE_DAYS, "D"))
                             & (others < d)).any()
            nxt[idx[j]]   = ((others > d)
                             & (others <= d + np.timedelta64(POST_DAYS, "D"))).any()
    ev["prior_fire_within_365"] = prior
    ev["next_fire_within_90"]   = nxt
    return ev


# ============================================================================
def main():
    print("=" * 78)
    print("STEP 4: PRE-FIRE BASELINE vs POST-FIRE PEAK  ->  TARGETS")
    print("=" * 78)
    print(f"Project root: {BASE_DIR}")
    print(f"Windows: baseline={BASELINE_DAYS}d (>= {MIN_BASELINE_OBS} obs), "
          f"peak={POST_DAYS}d (>= {MIN_POST_OBS} obs)")

    ev = load_events()
    burned = set(ev["GAGE_ID"])

    print("\nLoading water-quality series for burned watersheds...")
    turb_series, turb_mixed = load_param_series("turbidity_all.csv", burned, True)
    doc_series,  _          = load_param_series("doc_all.csv",       burned, False)

    # add overlap flags (this also sorts by GAGE_ID, ig_date)
    ev = overlap_flags(ev)
    ev["clean_window"] = ~(ev["prior_fire_within_365"] | ev["next_fire_within_90"])

    # ---- compute windows per event ----------------------------------------
    print("\nComputing baseline/peak for each event...")
    rows = []
    for r in ev.itertuples(index=False):
        tb, tp, tnpre, tnpost = window_stats(turb_series, r.GAGE_ID, r.ig_date)
        db, dp, dnpre, dnpost = window_stats(doc_series,  r.GAGE_ID, r.ig_date)
        rows.append({
            "turb_baseline": tb, "turb_peak": tp,
            "turb_delta": (tp - tb) if pd.notna(tp) else np.nan,
            "turb_n_pre": tnpre, "turb_n_post": tnpost,
            "turb_unit_mixed": r.GAGE_ID in turb_mixed,
            "doc_baseline": db, "doc_peak": dp,
            "doc_delta": (dp - db) if pd.notna(dp) else np.nan,
            "doc_n_pre": dnpre, "doc_n_post": dnpost,
        })
    tg = pd.concat([ev.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    tg["has_turb_target"] = tg["turb_delta"].notna()
    tg["has_doc_target"]  = tg["doc_delta"].notna()
    tg.to_csv(OUT_CSV, index=False)

    # ============================ REPORT ===================================
    def report(param):
        d = tg[tg[f"has_{param}_target"]]
        dc = d[d["clean_window"]]
        print(f"\n--- {param.upper()} target ---")
        print(f"  events with a usable target       : {len(d):,}  "
              f"across {d['GAGE_ID'].nunique():,} watersheds")
        print(f"  ...with a CLEAN window (no overlap): {len(dc):,}  "
              f"across {dc['GAGE_ID'].nunique():,} watersheds   <-- modeling N")
        col = f"{param}_delta"
        if len(dc):
            v = dc[col]
            print(f"  delta ({col}) min/median/max      : "
                  f"{v.min():.3g} / {v.median():.3g} / {v.max():.3g}")
            print(f"  increases (delta>0) / decreases   : "
                  f"{(v > 0).sum():,} / {(v <= 0).sum():,}")

    print("\n" + "=" * 78)
    print("RESULTS")
    print("=" * 78)
    print(f"Total events                 : {len(tg):,}")
    print(f"Clean-window events          : {tg['clean_window'].sum():,}")
    report("turb")
    report("doc")
    print(f"\nSaved -> {OUT_CSV}")
    print("NOTE: rows with has_turb_target/has_doc_target = False lack enough "
          "pre/post sampling; they stay in the file but won't be modeled.")
    print("=" * 78)


if __name__ == "__main__":
    main()
