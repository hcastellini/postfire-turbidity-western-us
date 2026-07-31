"""
STEP 10 of the redesign  (Phase 1: data acquisition)
====================================================
EXPAND the site -> watershed linkage using WQP station coordinates.

Plain-language summary
----------------------
So far a monitoring site only links to a watershed if its ID *is* a GAGES-II outlet
gage (~219 turbidity / ~147 DOC watersheds). Many measurements sit at non-USGS or
interior sites we currently drop because we had no coordinates. This step ingests the
WQP STATION metadata (site id + lat/long) you download, then point-in-polygon joins
every turbidity/DOC site into the GAGES-II watershed that contains it (the smallest
containing basin), flagging is_outlet vs interior. This is the main lever for DOC.

Two modes (auto-selected):
  INSTRUCT  (no station files yet) -> tells you exactly what to download.
  INGEST    (files present)        -> builds data/site_watershed_map.csv
            (site_id, lat, lon, GAGE_ID, basin_area_km2, is_outlet, source)

Needs geopandas (already used in Step 3).
"""

import zipfile
from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
except ImportError:
    raise SystemExit("geopandas required.  Install:  pip install geopandas")

# ============================================================================
# CONFIG
# ============================================================================
MODE = "auto"                 # "instruct" | "ingest" | "auto"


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


BASE_DIR    = find_base_dir()
CLEAN       = BASE_DIR / "data"
BND_DIR     = BASE_DIR / "data" / "raw" / "GAGES-II Boundary"
STATION_DIR = BASE_DIR / "data" / "raw" / "WQP Stations"
OUT_CSV     = CLEAN / "site_watershed_map.csv"


def wq_sites() -> pd.DataFrame:
    """All distinct turbidity+DOC site ids from Step 2, with usgs_staid."""
    frames = []
    for f in ["turbidity_all.csv", "doc_all.csv"]:
        d = pd.read_csv(CLEAN / f, usecols=["site_id", "usgs_staid"],
                        dtype=str)
        d["param"] = "turb" if "turb" in f else "doc"
        frames.append(d)
    s = pd.concat(frames, ignore_index=True)
    return s


# ---------------------------------------------------------------------------
def instruct():
    s = wq_sites()
    n_sites = s["site_id"].nunique()
    n_usgs = s.loc[s["usgs_staid"].notna(), "site_id"].nunique()
    print("=" * 74)
    print("STEP 10 (INSTRUCT MODE): download WQP station coordinates")
    print("=" * 74)
    print(f"Distinct water-quality sites in your data : {n_sites:,}")
    print(f"  ...USGS-prefixed (can outlet-match)     : {n_usgs:,}")
    print(f"  ...need coordinates to place spatially  : {n_sites - n_usgs:,}")
    print("\nDO THIS:")
    print("  1. Go back to the Water Quality Portal with the SAME query you used for")
    print("     turbidity and organic carbon (same 11 states / characteristics), but")
    print("     download the 'Site Data Only' (Station) result instead of Results.")
    print("  2. That file has MonitoringLocationIdentifier + Latitude/Longitude for")
    print("     every site. Save the CSV(s) into:")
    print(f"       {STATION_DIR}")
    print("  3. Re-run this script -- it will switch to INGEST mode automatically.")
    print("=" * 74)


# ---------------------------------------------------------------------------
def find_col(cols, *needles):
    for c in cols:
        cl = c.lower()
        if all(n in cl for n in needles):
            return c
    return None


def _station_frames():
    """Yield (label, DataFrame) for every station file in STATION_DIR, reading
    .csv directly and .csv members inside .zip archives (no unzip/rename needed)."""
    for f in sorted(STATION_DIR.glob("*.csv")):
        yield f.name, pd.read_csv(f, dtype=str, low_memory=False)
    for z in sorted(STATION_DIR.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if m.lower().endswith(".csv"):
                    with zf.open(m) as fh:
                        yield f"{z.name}:{m}", pd.read_csv(fh, dtype=str, low_memory=False)


def read_stations() -> pd.DataFrame:
    frames = []
    for label, df in _station_frames():
        idc = find_col(df.columns, "monitoringlocationidentifier") or "MonitoringLocationIdentifier"
        latc = (find_col(df.columns, "latitude") or find_col(df.columns, "lat"))
        lonc = (find_col(df.columns, "longitude") or find_col(df.columns, "lon"))
        if not (idc in df.columns and latc and lonc):
            print(f"  [WARN] {label}: missing id/lat/lon columns -> skipped")
            continue
        frames.append(pd.DataFrame({
            "site_id": df[idc].astype(str).str.strip(),
            "lat": pd.to_numeric(df[latc], errors="coerce"),
            "lon": pd.to_numeric(df[lonc], errors="coerce"),
        }))
    st = pd.concat(frames, ignore_index=True).dropna(subset=["lat", "lon"])
    return st.drop_duplicates("site_id")


def load_all_basins() -> gpd.GeoDataFrame:
    parts = []
    for shp in sorted(BND_DIR.glob("*.shp")):
        g = gpd.read_file(shp)
        g["GAGE_ID"] = g["GAGE_ID"].astype(str).str.strip()
        parts.append(g[["GAGE_ID", "geometry"]])
    polys = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True),
                             geometry="geometry", crs=parts[0].crs)
    polys = polys.drop_duplicates("GAGE_ID").reset_index(drop=True)
    polys["basin_area_km2"] = polys.geometry.area / 1e6      # CRS is Albers (m)
    return polys


def ingest():
    print("=" * 74)
    print("STEP 10 (INGEST MODE): building site_watershed_map.csv")
    print("=" * 74)
    st = read_stations()
    print(f"Station coordinates loaded: {len(st):,} sites")

    wq = wq_sites()
    wq_ids = set(wq["site_id"])
    st = st[st["site_id"].isin(wq_ids)].copy()          # only sites we actually use
    print(f"  ...of which are in your turbidity/DOC data: {len(st):,}")

    polys = load_all_basins()
    print(f"GAGES-II basins loaded: {len(polys):,}   CRS: {polys.crs.name}")

    sites = gpd.GeoDataFrame(
        st, geometry=gpd.points_from_xy(st["lon"], st["lat"]), crs="EPSG:4326"
    ).to_crs(polys.crs)

    try:
        j = gpd.sjoin(sites, polys, predicate="within", how="inner")
    except TypeError:
        j = gpd.sjoin(sites, polys, op="within", how="inner")

    # a site can fall in nested basins -> keep the SMALLEST containing basin
    j = j.reset_index(names="sidx") if "sidx" not in j.columns else j
    if "sidx" not in j.columns:            # older geopandas reset_index name
        j = j.rename(columns={"index": "sidx"})
    best = j.loc[j.groupby("sidx")["basin_area_km2"].idxmin()].copy()

    out = best[["site_id", "lat", "lon", "GAGE_ID", "basin_area_km2"]].copy()
    # is_outlet: the site's own USGS id equals the basin's gage id
    usgs = out["site_id"].str.upper().str.startswith("USGS-")
    out["site_usgs"] = np.where(usgs, out["site_id"].str.split("-", n=1).str[1], None)
    out["is_outlet"] = out["site_usgs"] == out["GAGE_ID"]
    out = out.drop(columns="site_usgs")
    out.to_csv(OUT_CSV, index=False)

    # ---- coverage report vs outlet-only baseline --------------------------
    wq_turb = set(wq.loc[wq["param"] == "turb", "site_id"])
    wq_doc  = set(wq.loc[wq["param"] == "doc", "site_id"])
    m = out.set_index("site_id")["GAGE_ID"]
    turb_ws = set(m[m.index.isin(wq_turb)])
    doc_ws  = set(m[m.index.isin(wq_doc)])

    print("\n" + "=" * 74)
    print("RESULTS  (site -> watershed expansion)")
    print("=" * 74)
    print(f"Sites placed into a watershed : {len(out):,}  "
          f"({out['is_outlet'].sum():,} outlet, {(~out['is_outlet']).sum():,} interior)")
    print(f"Watersheds with a TURBIDITY site : {len(turb_ws):,}  (was ~219 outlet-only)")
    print(f"Watersheds with a DOC site       : {len(doc_ws):,}  (was ~147 outlet-only)")
    print(f"Saved -> {OUT_CSV}")
    print("\nNOTE: interior sites reflect a sub-basin, not the whole outlet-integrated")
    print("watershed -- we keep an is_outlet flag so the model can weight/gate them.")
    print("To turn newly-covered watersheds into fire EVENTS, we re-run Step 3 with")
    print("this expanded site set (next).")
    print("=" * 74)


# ============================================================================
def main():
    have = STATION_DIR.is_dir() and (any(STATION_DIR.glob("*.csv"))
                                     or any(STATION_DIR.glob("*.zip")))
    mode = MODE if MODE != "auto" else ("ingest" if have else "instruct")
    instruct() if mode == "instruct" else ingest()


if __name__ == "__main__":
    main()
