"""
STEP 5 of the wildfire water-quality ML pipeline  (your original "Step 4b")
==========================================================================
BURN-SEVERITY ZONAL STATISTICS from the MTBS thematic rasters.

Plain-language summary
----------------------
For each watershed-year that has a fire in our modeling set, clip that year's
MTBS burn-severity raster to the watershed polygon and count pixels by class,
producing the burn-severity features:
    % of watershed area that is unburned-low / low / moderate / high.

MTBS thematic class encoding (verified from the raster metadata):
    0 = Background/No Data (unburned, no fire)      <-- stays in the denominator!
    1 = Unburned/Underburned to Low
    2 = Low        3 = Moderate       4 = High
    5 = Increased Greenness            6 = Non-Processing Mask

Why the denominator matters
---------------------------
"% of the WATERSHED in each class" means dividing by ALL pixels inside the
polygon (including class 0 = unburned). We clip with a sentinel fill (255) for
pixels OUTSIDE the polygon so we never confuse "outside watershed" with the
raster's own 0 = background. Getting this wrong would silently switch the
denominator to burned-area-only.

Efficiency (your point #9)
--------------------------
We process ONLY watershed-years that had a fire, and open each annual raster
exactly once (grouped by year).

Limitation
----------
Severity is computed per watershed-YEAR, so if two fires hit one watershed in
the same year the stats reflect their combined burn. For clean-window events
this is almost always a single fire. Also, ignition-point flagging can miss a
fire that burned IN from outside -- but the zonal stats here are the source of
truth for severity of whatever burned area DID fall inside the polygon.

Output: data/burn_severity.csv   (one row per GAGE_ID x fire_year)

Needs rasterio + geopandas.  Colab: !pip install rasterio geopandas
Locally (conda): conda install -c conda-forge rasterio geopandas
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds
except ImportError as e:
    raise SystemExit(f"Missing library ({e.name}). "
                     f"Install:  pip install rasterio geopandas")

# ============================================================================
# CONFIG
# ============================================================================
SENTINEL = 255          # fill for pixels OUTSIDE the polygon (not a valid class)
CLASS_LABELS = {
    0: "background", 1: "unburned_low", 2: "low",
    3: "moderate", 4: "high", 5: "incr_green", 6: "nonproc",
}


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
BND_DIR  = BASE_DIR / "data" / "raw" / "GAGES-II Boundary"
RAS_DIR  = CLEAN / "unzipped" / "MTBS" / "rasters"
OUT_CSV  = CLEAN / "burn_severity.csv"


# ---------------------------------------------------------------------------
def load_modeling_pairs():
    """(GAGE_ID, fire_year) pairs we need severity for. Redesign: source these
    from the scoped fire_watershed_events.csv (every burned watershed-year in the
    577-watershed working set). Falls back to the old targets.csv if events are
    absent."""
    events = CLEAN / "fire_watershed_events.csv"
    if events.exists():
        ev = pd.read_csv(events, dtype={"GAGE_ID": str})
        pairs = ev[["GAGE_ID", "fire_year"]].drop_duplicates().reset_index(drop=True)
        src = events.name
    else:
        tg = pd.read_csv(CLEAN / "targets.csv", dtype={"GAGE_ID": str})
        need = tg[tg["has_turb_target"] | tg["has_doc_target"]].copy()
        pairs = need[["GAGE_ID", "fire_year"]].drop_duplicates().reset_index(drop=True)
        src = "targets.csv"
    print(f"Watershed-years needing severity ({src}): {len(pairs):,} "
          f"({pairs['GAGE_ID'].nunique():,} watersheds, "
          f"years {int(pairs['fire_year'].min())}-{int(pairs['fire_year'].max())})")
    return pairs


def load_boundaries(gage_ids: set) -> gpd.GeoDataFrame:
    parts = []
    for shp in sorted(BND_DIR.glob("*.shp")):
        g = gpd.read_file(shp)
        g["GAGE_ID"] = g["GAGE_ID"].astype(str).str.strip()
        g = g[g["GAGE_ID"].isin(gage_ids)]
        if len(g):
            parts.append(g[["GAGE_ID", "geometry"]])
    polys = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True),
                             geometry="geometry", crs=parts[0].crs)
    polys = polys.drop_duplicates(subset="GAGE_ID").reset_index(drop=True)
    print(f"Loaded {len(polys):,} watershed polygons   CRS: {polys.crs.name}")
    return polys


def zonal_counts(src, geom):
    """Clip raster to geom, return (class_counts[0..6], total_pixels).

    We read the RAW pixel window (no source-nodata masking) so that class 0
    (Background/No Data = unburned) is retained as watershed area, then keep
    only pixels geometrically inside the polygon. If we let rasterio mask the
    source nodata (0), the unburned area would vanish from the denominator and
    every fraction would be computed against burned-area-only (the earlier bug).
    """
    minx, miny, maxx, maxy = geom.bounds
    window = from_bounds(minx, miny, maxx, maxy,
                         src.transform).round_offsets().round_lengths()
    # raw read; pixels outside the raster's extent become SENTINEL
    arr = src.read(1, window=window, boundless=True, fill_value=SENTINEL)
    wt = src.window_transform(window)
    # True where a pixel centre lies inside the polygon
    inside_geom = geometry_mask([geom], out_shape=arr.shape,
                                transform=wt, invert=True)
    valid = inside_geom & (arr != SENTINEL)      # inside polygon AND has coverage
    total = int(valid.sum())
    if total == 0:
        return np.zeros(7, dtype=np.int64), 0
    counts = np.bincount(arr[valid].astype(np.int64), minlength=7)[:7]
    return counts, total


# ============================================================================
def main():
    print("=" * 78)
    print("STEP 5: BURN-SEVERITY ZONAL STATISTICS")
    print("=" * 78)
    print(f"Project root: {BASE_DIR}")

    pairs = load_modeling_pairs()
    polys = load_boundaries(set(pairs["GAGE_ID"]))
    geom_by_gid = dict(zip(polys["GAGE_ID"], polys.geometry))

    rows = []
    zero_burn = 0                      # QC: fire flagged but no burned pixels inside
    px_area_km2 = None
    debug_done = False                 # print one raw class histogram to verify

    for year, grp in pairs.groupby("fire_year"):
        rpath = RAS_DIR / f"mtbs_CONUS_{year}.tif"
        if not rpath.exists():
            print(f"  [WARN] missing raster for {year}: {rpath.name} -> skipped")
            continue
        with rasterio.open(rpath) as src:
            if px_area_km2 is None:
                px_area_km2 = abs(src.res[0] * src.res[1]) / 1e6
                print(f"  [info] raster nodata={src.nodata}, dtype={src.dtypes[0]}, "
                      f"CRS={src.crs.to_string() if src.crs else '??'}")
            # reproject the needed polygons into the raster CRS (once per year)
            sub = polys[polys["GAGE_ID"].isin(grp["GAGE_ID"])].to_crs(src.crs)
            gmap = dict(zip(sub["GAGE_ID"], sub.geometry))
            done = 0
            for gid in grp["GAGE_ID"]:
                try:
                    counts, total = zonal_counts(src, gmap[gid])
                except Exception as ex:
                    print(f"    [WARN] {gid} {year}: {ex} -> skipped")
                    continue
                if total == 0:
                    continue
                if not debug_done:
                    hist = {CLASS_LABELS[k]: int(counts[k]) for k in range(7)}
                    print(f"  [verify] first watershed {gid} {year}: total_px={total:,}, "
                          f"class counts={hist}")
                    print(f"           background(0) should be the LARGE majority now.")
                    debug_done = True
                burned14 = int(counts[1] + counts[2] + counts[3] + counts[4])
                burned_any = int(counts[1:6].sum())
                sev_mean = ((1*counts[1] + 2*counts[2] + 3*counts[3] + 4*counts[4])
                            / burned14) if burned14 > 0 else 0.0
                if burned_any == 0:
                    zero_burn += 1
                rows.append({
                    "GAGE_ID": gid, "fire_year": int(year),
                    "ws_area_km2": round(total * px_area_km2, 2),
                    # PRIMARY features: fraction of WATERSHED area in each class
                    "pct_unburned_low": counts[1] / total,
                    "pct_low":          counts[2] / total,
                    "pct_moderate":     counts[3] / total,
                    "pct_high":         counts[4] / total,
                    "pct_incr_green":   counts[5] / total,
                    "pct_burned_any":   burned_any / total,
                    # severity composition (independent of fire size)
                    "high_frac_of_burned": (counts[4] / burned14) if burned14 else 0.0,
                    "sev_mean_burned":  sev_mean,
                })
                done += 1
            print(f"  {year}: {done:>3d} watershed(s) processed")

    sev = pd.DataFrame(rows)
    sev.to_csv(OUT_CSV, index=False)

    # ============================ REPORT ===================================
    print("\n" + "=" * 78)
    print("RESULTS")
    print("=" * 78)
    print(f"Watershed-year severity rows written: {len(sev):,}  -> {OUT_CSV.name}")
    print(f"Distinct watersheds: {sev['GAGE_ID'].nunique():,}")
    print(f"[QC] rows with a fire but 0 burned pixels inside polygon: {zero_burn:,}")
    if zero_burn > 0.2 * max(len(sev), 1):
        print("     ^ LARGE -> suspect a CRS mismatch between raster and polygons!")
    if len(sev):
        for c in ["pct_burned_any", "pct_high", "pct_moderate", "sev_mean_burned"]:
            v = sev[c]
            print(f"  {c:20s} min/median/max: {v.min():.3g} / {v.median():.3g} / {v.max():.3g}")
    print("=" * 78)


if __name__ == "__main__":
    main()
