"""
STEP 12 of the redesign  (optional: vegetation recovery)
========================================================
NDVI (greenness) per watershed from MODIS MOD13Q1 via Google Earth Engine.

Why: after fire, NDVI drops (canopy/ground-cover loss) and recovers over years.
Two payoffs:
  1. Mechanism -- if the turbidity-spike RECOVERY (Step 17) tracks NDVI recovery,
     the fire effect is tied directly to vegetation regrowth.
  2. A disturbance metric -- NDVI drop reflects the ACTUAL denuded, erodible state,
     which may relate to the spike response better than MTBS % burned did.

Two modes (auto-selected):
  EXPORT (local; needs geopandas) -- filter GAGES-II boundaries to the continuous-
    turbidity sites, simplify, write data/ndvi_basins.geojson for GEE.
  FETCH (Colab; needs earthengine-api) -- basin-average NDVI, 16-day, 2004-2024
    -> data/ndvi_ts.csv (GAGE_ID, date, ndvi).

CAVEAT: basin-average NDVI dilutes small burns (like % burned). Clearest at the
substantially-burned sites; a burned-area mask would sharpen it (future work).

GEE setup (once, in Colab):
    import ee; ee.Authenticate(); ee.Initialize(project="YOUR_GCP_PROJECT")
"""

import json
import os
from pathlib import Path
from _repo import ROOT as _ROOT

import pandas as pd

# ============================================================================
# SET THIS to your Earth Engine / Google Cloud project id (from ee.Initialize),
# e.g. "wildfire-project-502019". Needed because `!python` runs in a separate
# process that doesn't inherit the notebook's ee session.
EE_PROJECT = ""
MODE = "auto"                 # "export" | "fetch" | "auto"
SITES = "continuous"          # "continuous" (default) | "all"
SIMPLIFY_M = 300              # polygon simplification tolerance (meters)
MODIS = "MODIS/061/MOD13Q1"   # 16-day, 250 m NDVI
START, END = "2004-01-01", "2025-01-01"


def find_base_dir() -> Path:
    for c in [Path.cwd(), Path.cwd().parent,
              _ROOT, _ROOT,
              _ROOT]:
        if c and (c / "data").is_dir():
            return c
    raise SystemExit("Could not find project root containing 'Clean Data'.")


BASE = find_base_dir()
CLEAN = BASE / "data"
BND = BASE / "data" / "raw" / "GAGES-II Boundary"
GEOJSON = CLEAN / "ndvi_basins.geojson"
OUT_CSV = CLEAN / "ndvi_ts.csv"


def target_gage_ids() -> set:
    if SITES == "continuous" and (CLEAN / "continuous_turbidity_daily.csv").exists():
        s = pd.read_csv(CLEAN / "continuous_turbidity_daily.csv", dtype={"STAID": str})
        return set(s["STAID"].dropna().str.strip())
    ev = pd.read_csv(CLEAN / "fire_watershed_events.csv", dtype={"GAGE_ID": str})
    return set(ev["GAGE_ID"].dropna().str.strip())


# ---------------------------------------------------------------------------
def export_basins():
    import geopandas as gpd
    target = target_gage_ids()
    parts = []
    for shp in sorted(BND.glob("*.shp")):
        g = gpd.read_file(shp)
        g["GAGE_ID"] = g["GAGE_ID"].astype(str).str.strip()
        g = g[g["GAGE_ID"].isin(target)]
        if len(g):
            parts.append(g[["GAGE_ID", "geometry"]])
    polys = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True),
                             geometry="geometry", crs=parts[0].crs)
    polys = polys.drop_duplicates("GAGE_ID").reset_index(drop=True)
    polys["geometry"] = polys.geometry.simplify(SIMPLIFY_M)   # in Albers meters
    polys = polys.to_crs(4326)
    polys.to_file(GEOJSON, driver="GeoJSON")

    print("=" * 74)
    print("STEP 12 (EXPORT): watershed polygons for NDVI")
    print("=" * 74)
    print(f"Target sites ({SITES}): {len(target)}  |  polygons written: {len(polys)}")
    print(f"Wrote -> {GEOJSON}\n")
    print("NEXT (in Colab):")
    print("  1. pip install earthengine-api geemap")
    print("  2. import ee; ee.Authenticate(); ee.Initialize(project='YOUR_GCP_PROJECT')")
    print(f"  3. upload {GEOJSON.name} (and this script), then run it -> ndvi_ts.csv")
    print("=" * 74)


# ---------------------------------------------------------------------------
def _ensure_ee(ee):
    """Initialize Earth Engine, reusing an existing session if present."""
    try:
        ee.Number(1).getInfo()          # already initialized (e.g. in-notebook)?
        return
    except Exception:
        pass
    proj = EE_PROJECT or os.environ.get("EARTHENGINE_PROJECT", "")
    try:
        ee.Initialize(project=proj) if proj else ee.Initialize()
    except Exception:
        raise SystemExit(
            "Earth Engine isn't initialized in this process. Two fixes:\n"
            "  (A) set EE_PROJECT = 'wildfire-project-502019' at the top of this\n"
            "      file, re-upload it, and re-run;  OR\n"
            "  (B) run it IN the notebook (shares your authenticated session):\n"
            "        import step12_fetch_ndvi as s12; s12.fetch_ndvi()")


def fetch_ndvi():
    import ee
    _ensure_ee(ee)

    gj = json.load(open(GEOJSON))
    feats = [ee.Feature(ee.Geometry(f["geometry"]),
                        {"GAGE_ID": f["properties"]["GAGE_ID"]})
             for f in gj["features"]]
    fc = ee.FeatureCollection(feats)
    print(f"STEP 12 (FETCH): {len(feats)} basins, MODIS NDVI {START}..{END}")

    col = ee.ImageCollection(MODIS).select("NDVI").filterDate(START, END)

    def reduce_img(img):
        d = img.date().format("YYYY-MM-dd")
        return (img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=250)
                   .map(lambda f: f.set("date", d)))

    rows = []
    for yr in range(int(START[:4]), int(END[:4])):
        yc = col.filterDate(f"{yr}-01-01", f"{yr+1}-01-01")
        info = yc.map(reduce_img).flatten().getInfo()
        for f in info["features"]:
            p = f["properties"]
            mean = p.get("mean")
            if mean is not None:
                rows.append((p["GAGE_ID"], p["date"], mean * 0.0001))  # MODIS scale
        print(f"  {yr}: {len(rows):,} basin-composites so far")

    df = pd.DataFrame(rows, columns=["GAGE_ID", "date", "ndvi"]).dropna()
    df = df.drop_duplicates(["GAGE_ID", "date"]).sort_values(["GAGE_ID", "date"])
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(df):,} rows, {df['GAGE_ID'].nunique()} basins -> {OUT_CSV}")
    print("Re-run Step 13 to add NDVI features; then the recovery analysis (Step 18).")


# ============================================================================
def main():
    have_ee = False
    try:
        import ee  # noqa
        have_ee = True
    except ImportError:
        pass
    mode = MODE
    if mode == "auto":
        mode = "fetch" if (have_ee and GEOJSON.exists()) else "export"
    export_basins() if mode == "export" else fetch_ndvi()


if __name__ == "__main__":
    main()
