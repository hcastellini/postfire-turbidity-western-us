"""
STEP 3b of the redesign  (Phase 1: re-link fires to the EXPANDED watershed set)
==============================================================================
Re-run the fire -> watershed point-in-polygon join, but against every watershed
that now has a water-quality site (from step10's site_watershed_map.csv), not just
the outlet-gage set. This tells us the NEW modeling ceiling before we commit to
re-fetching discharge/PRISM/severity for the larger set.

Writes a NEW file (does not overwrite the original fire_watershed_events.csv):
  data/fire_watershed_events_expanded.csv
Columns: GAGE_ID, event_id, incid_name, ig_date, fire_year, burnbndac_acres,
         has_turbidity, has_doc, has_outlet_site, basin_area_km2,
         n_turb_sites, n_doc_sites

The report breaks burned watersheds down by outlet-vs-interior and basin size, so
we can jointly choose a scope (all / bounded by basin size / outlet-only) before
the heavier data pulls.
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import pandas as pd

try:
    import geopandas as gpd
except ImportError:
    raise SystemExit("geopandas required.  Install:  pip install geopandas")

# ============================================================================
YEAR_MIN, YEAR_MAX = 2005, 2024
KEEP_INCID_TYPES = {"Wildfire"}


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
BND_DIR  = BASE_DIR / "data" / "raw" / "GAGES-II Boundary"
FOD_SHP  = CLEAN / "unzipped" / "MTBS" / "FODpoints" / "mtbs_FODpoints_DD.shp"
OUT_CSV  = CLEAN / "fire_watershed_events_expanded.csv"


def watershed_table() -> pd.DataFrame:
    """Per-GAGE_ID: site counts by parameter, outlet flag, basin area."""
    m = pd.read_csv(CLEAN / "site_watershed_map.csv",
                    dtype={"GAGE_ID": str, "site_id": str})
    turb = set(pd.read_csv(CLEAN / "turbidity_all.csv",
                           usecols=["site_id"], dtype=str)["site_id"])
    doc = set(pd.read_csv(CLEAN / "doc_all.csv",
                          usecols=["site_id"], dtype=str)["site_id"])
    m["is_turb"] = m["site_id"].isin(turb)
    m["is_doc"] = m["site_id"].isin(doc)
    agg = m.groupby("GAGE_ID").agg(
        n_turb_sites=("is_turb", "sum"),
        n_doc_sites=("is_doc", "sum"),
        has_outlet_site=("is_outlet", "any"),
        basin_area_km2=("basin_area_km2", "first"),
    ).reset_index()
    agg["has_turbidity"] = agg["n_turb_sites"] > 0
    agg["has_doc"] = agg["n_doc_sites"] > 0
    return agg


def load_boundaries(target: set) -> gpd.GeoDataFrame:
    parts = []
    for shp in sorted(BND_DIR.glob("*.shp")):
        g = gpd.read_file(shp)
        g["GAGE_ID"] = g["GAGE_ID"].astype(str).str.strip()
        g = g[g["GAGE_ID"].isin(target)]
        if len(g):
            parts.append(g[["GAGE_ID", "geometry"]])
    polys = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True),
                             geometry="geometry", crs=parts[0].crs)
    return polys.drop_duplicates("GAGE_ID").reset_index(drop=True)


def load_fires(crs) -> gpd.GeoDataFrame:
    f = gpd.read_file(FOD_SHP)
    f["ig_date"] = pd.to_datetime(f["ig_date"], errors="coerce")
    f["fire_year"] = f["ig_date"].dt.year
    f = f[f["incid_type"].isin(KEEP_INCID_TYPES) & f["ig_date"].notna()
          & f["fire_year"].between(YEAR_MIN, YEAR_MAX)].copy()
    return f.to_crs(crs)


def bucket(area):
    if area < 100:      return "<100"
    if area < 1000:     return "100-1k"
    if area < 10000:    return "1k-10k"
    return ">10k"


def main():
    print("=" * 74)
    print("STEP 3b: FIRE -> WATERSHED on the EXPANDED site set")
    print("=" * 74)
    print(f"Project root: {BASE_DIR}")

    ws = watershed_table()
    target = set(ws["GAGE_ID"])
    print(f"Watersheds with any WQ site: {len(target):,}  "
          f"(turbidity {ws['has_turbidity'].sum():,} | DOC {ws['has_doc'].sum():,})")

    polys = load_boundaries(target)
    print(f"Boundary polygons loaded: {len(polys):,}   CRS: {polys.crs.name}")
    fires = load_fires(polys.crs)
    print(f"Wildfires {YEAR_MIN}-{YEAR_MAX}: {len(fires):,}")

    try:
        j = gpd.sjoin(fires, polys, predicate="within", how="inner")
    except TypeError:
        j = gpd.sjoin(fires, polys, op="within", how="inner")

    ev = pd.DataFrame({
        "GAGE_ID": j["GAGE_ID"].values,
        "event_id": j["event_id"].values,
        "incid_name": j["incid_name"].values,
        "ig_date": pd.to_datetime(j["ig_date"].values).strftime("%Y-%m-%d"),
        "fire_year": j["fire_year"].values.astype(int),
        "burnbndac_acres": pd.to_numeric(j["burnbndac"], errors="coerce").values,
    }).drop_duplicates(["GAGE_ID", "event_id"])
    ev = ev.merge(ws, on="GAGE_ID", how="left")
    ev.to_csv(OUT_CSV, index=False)

    # ---- report -----------------------------------------------------------
    burned = ev.drop_duplicates("GAGE_ID")
    bt = burned[burned["has_turbidity"]]
    bd = burned[burned["has_doc"]]
    print("\n" + "=" * 74)
    print("RESULTS  (expanded burned watersheds)")
    print("=" * 74)
    print(f"Watershed-fire events : {len(ev):,}  -> {OUT_CSV.name}")
    print(f"Burned watersheds     : {len(burned):,}")
    print(f"  with TURBIDITY data : {len(bt):,}   (was 219 outlet-only)")
    print(f"  with DOC data       : {len(bd):,}   (was 147 outlet-only)")
    print(f"  with an OUTLET site : {burned['has_outlet_site'].sum():,}  "
          f"(clean, whole-basin) | interior-only: {(~burned['has_outlet_site']).sum():,}")
    print("\nBurned watersheds by basin size (smaller = interior site more "
          "representative):")
    burned = burned.copy()
    burned["bucket"] = burned["basin_area_km2"].map(bucket)
    tab = burned.groupby("bucket").agg(
        watersheds=("GAGE_ID", "nunique"),
        with_turb=("has_turbidity", "sum"),
        with_doc=("has_doc", "sum"),
    ).reindex(["<100", "100-1k", "1k-10k", ">10k"])
    print(tab.to_string())
    print("=" * 74)


if __name__ == "__main__":
    main()
