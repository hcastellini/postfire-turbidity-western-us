"""
STEP 3c of the redesign  (Phase 1: lock in the chosen scope)
============================================================
Apply the chosen scope -- outlet sites (any size) + interior sites in basins
smaller than AREA_CAP -- and make the scoped set the canonical working set that
all downstream fetches (discharge, PRISM, continuous, severity) will target.

Writes:
  data/site_watershed_map_final.csv    (the kept site -> watershed links)
  data/fire_watershed_events.csv       (OVERWRITTEN with the scoped set;
                                              original saved as *_outletonly.csv)

Also reports how many NEW watersheds need a daily-PRISM download (delta beyond
the 267 you already have) so your re-download stays proportional.
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import pandas as pd

# ============================================================================
AREA_CAP = 1000.0     # interior sites kept only in basins smaller than this (km2)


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


def existing_staids(fname, col="STAID"):
    p = CLEAN / fname
    if not p.exists():
        return set()
    return set(pd.read_csv(p, usecols=[col], dtype=str)[col].dropna().str.strip())


def main():
    print("=" * 74)
    print(f"STEP 3c: FINALIZE SCOPE  (outlet sites + interior basins < {AREA_CAP:.0f} km2)")
    print("=" * 74)

    m = pd.read_csv(CLEAN / "site_watershed_map.csv",
                    dtype={"GAGE_ID": str, "site_id": str})
    keep = m[m["is_outlet"] | (m["basin_area_km2"] < AREA_CAP)].copy()
    keep.to_csv(CLEAN / "site_watershed_map_final.csv", index=False)
    working = set(keep["GAGE_ID"])
    print(f"Site links kept: {len(keep):,}  "
          f"({keep['is_outlet'].sum():,} outlet, {(~keep['is_outlet']).sum():,} interior)")
    print(f"Working watersheds: {len(working):,}")

    # scope the expanded fire events to the working watersheds
    ev = pd.read_csv(CLEAN / "fire_watershed_events_expanded.csv",
                     dtype={"GAGE_ID": str})
    scoped = ev[ev["GAGE_ID"].isin(working)].copy()

    # preserve the original outlet-only events once, then overwrite the canonical file
    canon = CLEAN / "fire_watershed_events.csv"
    backup = CLEAN / "fire_watershed_events_outletonly.csv"
    if canon.exists() and not backup.exists():
        canon.rename(backup)
        print(f"Backed up original events -> {backup.name}")
    scoped.to_csv(canon, index=False)

    # ---- report -----------------------------------------------------------
    burned = scoped.drop_duplicates("GAGE_ID")
    print("\n" + "=" * 74)
    print("RESULTS")
    print("=" * 74)
    print(f"Scoped watershed-fire events : {len(scoped):,}  -> {canon.name}")
    print(f"Burned watersheds (working)  : {burned['GAGE_ID'].nunique():,}")
    print(f"  with TURBIDITY data        : {int(burned['has_turbidity'].sum()):,}")
    print(f"  with DOC data              : {int(burned['has_doc'].sum()):,}")

    # deltas are computed against BURNED watersheds only -- those are the only
    # ones any fetch (discharge/PRISM/continuous) or the model ever uses. (The
    # full 'working' site-set includes many watersheds that never burned.)
    burned_ids = set(scoped["GAGE_ID"])
    have_climate   = existing_staids("climate_daily.csv")
    have_discharge = existing_staids("discharge_daily.csv")
    new_prism = burned_ids - have_climate
    new_dis   = burned_ids - have_discharge
    print("\nRe-fetch deltas (BURNED watersheds not yet downloaded):")
    print(f"  burned watersheds total            : {len(burned_ids):,}")
    print(f"  NEW watersheds needing daily PRISM : {len(new_prism):,}  "
          f"(you already have {len(have_climate & burned_ids):,})")
    print(f"  NEW watersheds needing discharge   : {len(new_dis):,}  (auto, Step 8)")
    print("\nNEXT (in order):")
    print("  1. Re-run Step 11 export -> re-download daily PRISM for the new points.")
    print("  2. Re-run Step 8 (discharge) and Step 9 (continuous) -- both auto-target")
    print("     the new fire_watershed_events.csv.")
    print("  3. Re-run Step 5 (burn severity) for the new burned watershed-years.")
    print("  4. Then Step 13 (features) + Steps 14/15 (models).")
    print("=" * 74)


if __name__ == "__main__":
    main()
