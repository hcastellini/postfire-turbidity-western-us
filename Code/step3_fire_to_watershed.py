"""
STEP 3 (re-ordered) of the wildfire water-quality ML pipeline
=============================================================
FIRE -> WATERSHED point-in-polygon join.
(This was "Step 4a" in the original plan. We run it before the windowing step
 because the pre-/post-fire windows in the next step are defined RELATIVE to a
 fire's ignition date, which only this join can supply.)

Plain-language summary
----------------------
1. Load the two cleaned water-quality tables (Step 2) and collect the set of
   USGS outlet-gage IDs that carry turbidity / DOC.
2. Load the GAGES-II watershed boundary polygons and keep only those whose
   GAGE_ID has water-quality data (the "outlet-gage linkage").
        WHY the outlet gage is the *preferred* unit, not just convenient:
        the gage sits at the watershed outlet, so its water integrates
        discharge + turbidity + DOC from the ENTIRE upstream burned area.
        A pre-vs-post change there reflects the whole watershed's fire response.
3. Load the MTBS fire IGNITION POINTS, keep wildfires 2005-2024, reproject them
   into the boundaries' Albers CRS, and do a point-in-polygon spatial join.
4. Emit one row per watershed-fire event and REPORT how many turbidity / DOC
   watersheds actually had a fire.

Output: data/fire_watershed_events.csv
    columns: GAGE_ID, has_turbidity, has_doc, event_id, incid_name,
             incid_type, ig_date, fire_year, burnbndac_acres, region

Needs geopandas. In Colab it's preinstalled; locally:  pip install geopandas
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import pandas as pd

try:
    import geopandas as gpd
except ImportError:
    raise SystemExit("geopandas is required.  Install it with:  pip install geopandas")

# ============================================================================
# CONFIG
# ============================================================================
YEAR_MIN, YEAR_MAX = 2005, 2024
KEEP_INCID_TYPES = {"Wildfire"}   # MTBS types to keep (see printed breakdown)
BUFFER_KM = 0.0                   # 0 = strict point-in-polygon. Increase (e.g.
                                  # 2.0) to also catch fires igniting just
                                  # outside a watershed if the post-fire N is
                                  # too small.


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


BASE_DIR  = find_base_dir()
CLEAN     = BASE_DIR / "data"
BND_DIR   = BASE_DIR / "data" / "raw" / "GAGES-II Boundary"
FOD_SHP   = CLEAN / "unzipped" / "MTBS" / "FODpoints" / "mtbs_FODpoints_DD.shp"
OUT_CSV   = CLEAN / "fire_watershed_events.csv"


# ---------------------------------------------------------------------------
def load_wq_staids():
    """Return (turbidity staid set, DOC staid set) from the Step 2 tables."""
    def staids(name):
        df = pd.read_csv(CLEAN / name, usecols=["usgs_staid"], dtype=str)
        return set(df["usgs_staid"].dropna().str.strip())
    turb = staids("turbidity_all.csv")
    doc  = staids("doc_all.csv")
    print(f"WQ outlet-gage IDs -> turbidity: {len(turb):,} | DOC: {len(doc):,}")
    return turb, doc


def load_boundaries(target: set) -> gpd.GeoDataFrame:
    """Load all GAGES-II boundary shapefiles, keep only target GAGE_IDs."""
    shps = sorted(BND_DIR.glob("*.shp"))
    print(f"\nLoading {len(shps)} boundary shapefile(s)...")
    parts = []
    for shp in shps:
        g = gpd.read_file(shp)
        g["GAGE_ID"] = g["GAGE_ID"].astype(str).str.strip()
        g["region"]  = shp.stem.replace("bas_", "")
        g = g[g["GAGE_ID"].isin(target)]
        if len(g):
            print(f"  {shp.name:28s} -> {len(g):>4d} target watershed(s)")
        parts.append(g[["GAGE_ID", "region", "geometry"]])
    polys = pd.concat(parts, ignore_index=True)
    polys = gpd.GeoDataFrame(polys, geometry="geometry", crs=parts[0].crs)
    polys = polys.drop_duplicates(subset="GAGE_ID").reset_index(drop=True)
    print(f"Total target watershed polygons: {len(polys):,}   CRS: {polys.crs.name}")
    return polys


def load_fires(target_crs) -> gpd.GeoDataFrame:
    """Load MTBS ignition points, filter to wildfires in-range, reproject."""
    print(f"\nLoading fire ignition points: {FOD_SHP.name}")
    fires = gpd.read_file(FOD_SHP)
    print(f"  raw fire records: {len(fires):,}   CRS: {fires.crs.name if fires.crs else '??'}")

    # incid_type breakdown BEFORE filtering, so you can see what we drop
    print("  incid_type breakdown:")
    print(fires["incid_type"].value_counts(dropna=False).to_string())

    fires["ig_date"] = pd.to_datetime(fires["ig_date"], errors="coerce")
    fires["fire_year"] = fires["ig_date"].dt.year
    n_baddate = fires["ig_date"].isna().sum()

    keep = (
        fires["incid_type"].isin(KEEP_INCID_TYPES)
        & fires["ig_date"].notna()
        & fires["fire_year"].between(YEAR_MIN, YEAR_MAX)
    )
    fires = fires[keep].copy()
    print(f"  dropped {n_baddate:,} records with unparseable ig_date")
    print(f"  kept {len(fires):,} wildfires in {YEAR_MIN}-{YEAR_MAX}")

    fires = fires.to_crs(target_crs)   # into Albers (meters) for the join
    return fires


# ============================================================================
def main():
    print("=" * 78)
    print("STEP 3: FIRE -> WATERSHED POINT-IN-POLYGON JOIN")
    print("=" * 78)
    print(f"Project root: {BASE_DIR}")

    turb_ids, doc_ids = load_wq_staids()
    target = turb_ids | doc_ids

    polys = load_boundaries(target)
    n_turb_ws = polys["GAGE_ID"].isin(turb_ids).sum()
    n_doc_ws  = polys["GAGE_ID"].isin(doc_ids).sum()
    print(f"  ...of which have turbidity: {n_turb_ws:,} | DOC: {n_doc_ws:,}")

    fires = load_fires(polys.crs)

    # optional buffer to catch fires igniting just outside a watershed
    join_polys = polys
    if BUFFER_KM > 0:
        join_polys = polys.copy()
        join_polys["geometry"] = polys.geometry.buffer(BUFFER_KM * 1000.0)
        print(f"\nApplied {BUFFER_KM} km buffer to watershed polygons before join.")

    # ---- the spatial join (point within polygon) ---------------------------
    print("\nRunning point-in-polygon spatial join...")
    try:
        joined = gpd.sjoin(fires, join_polys, predicate="within", how="inner")
    except TypeError:  # older geopandas
        joined = gpd.sjoin(fires, join_polys, op="within", how="inner")

    events = pd.DataFrame({
        "GAGE_ID":        joined["GAGE_ID"].values,
        "event_id":       joined["event_id"].values,
        "incid_name":     joined["incid_name"].values,
        "incid_type":     joined["incid_type"].values,
        "ig_date":        pd.to_datetime(joined["ig_date"].values).strftime("%Y-%m-%d"),
        "fire_year":      joined["fire_year"].values.astype(int),
        "burnbndac_acres": pd.to_numeric(joined["burnbndac"], errors="coerce").values,
        "region":         joined["region"].values,
    })
    events["has_turbidity"] = events["GAGE_ID"].isin(turb_ids)
    events["has_doc"]       = events["GAGE_ID"].isin(doc_ids)
    events = (events.drop_duplicates(subset=["GAGE_ID", "event_id"])
                    .sort_values(["GAGE_ID", "ig_date"])
                    .reset_index(drop=True))
    events.to_csv(OUT_CSV, index=False)

    # ======================= REPORT (the key numbers) =======================
    burned_ws       = set(events["GAGE_ID"])
    burned_turb     = burned_ws & turb_ids
    burned_doc      = burned_ws & doc_ids
    fires_per_ws    = events.groupby("GAGE_ID").size()

    print("\n" + "=" * 78)
    print("RESULTS  (2005-2024 wildfires, outlet-gage linkage)")
    print("=" * 78)
    print(f"Watershed-fire events written : {len(events):,}  -> {OUT_CSV.name}")
    print(f"Distinct watersheds that burned: {len(burned_ws):,}")
    print(f"  ...with TURBIDITY data       : {len(burned_turb):,}   "
          f"(out of {n_turb_ws:,} turbidity watersheds)")
    print(f"  ...with DOC data             : {len(burned_doc):,}   "
          f"(out of {n_doc_ws:,} DOC watersheds)")
    print(f"  ...with BOTH                 : {len(burned_turb & burned_doc):,}")
    print(f"\nFires per burned watershed: min={fires_per_ws.min()}, "
          f"median={int(fires_per_ws.median())}, max={fires_per_ws.max()}")
    print("Fires by year:")
    print(events["fire_year"].value_counts().sort_index().to_string())

    print("\n>>> THIS IS THE NUMBER THAT DECIDES THE STATION-METADATA QUESTION:")
    print(f">>> {len(burned_turb):,} turbidity + {len(burned_doc):,} DOC watersheds had a fire.")
    print(">>> (Step 4 will shrink this further to those with usable pre/post sampling.)")
    print("=" * 78)


if __name__ == "__main__":
    main()
