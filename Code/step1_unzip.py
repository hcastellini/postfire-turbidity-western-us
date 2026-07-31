"""
STEP 1 of the wildfire water-quality ML pipeline
================================================
BULK-UNZIP all raw archives into an organized, clean folder tree.

Plain-language summary
----------------------
Your `Raw Data/` folder holds several kinds of archives. This script unpacks
them into `data/unzipped/` so every later step reads tidy, predictable
files instead of reaching inside zips.

It handles four archive types:
  1. WPQ Turbidity/*.zip      -> each holds a file literally named
                                 `resultphyschem.csv`. We rename it per state to
                                 `{STATE}_turbidity.csv` so they don't collide.
  2. WPQ Organic Carbon/*.zip -> same idea -> `{STATE}_carbon.csv`.
  3. GAGES-II .../spreadsheets-in-csv-format.zip -> we pull out only the
     CONUS `conterm_*.txt` characteristic tables (+ the variable dictionary),
     skipping the Alaska/Hawaii/Puerto-Rico (`AKHIPR_*`) tables we don't need.
  4. MTBS Fire Occurrence/*.zip ->
       - mtbs_fod_pts_data.zip     -> the fire IGNITION-POINTS shapefile
                                      (all 6 sidecar files: .shp/.shx/.dbf/...).
       - mtbs_CONUS_YYYY.zip x20   -> the annual thematic burn-severity RASTERS
                                      (.tif + .xml).

Design notes
------------
* Standard library ONLY (zipfile / pathlib / shutil) so it runs on your local
  bare Python 3.8 AND in Google Colab with no pip installs.
* Re-runnable: already-extracted files are skipped unless FORCE = True.
* Lots of prints so you can see exactly what happened.

NOTE ON THE RASTERS: the 20 MTBS rasters are ~85 MB each (~1.7 GB total). Later
steps only actually READ the rasters for watershed-years that had a fire, but
per your "unzip everything" instruction this script extracts them all by
default. Set EXTRACT_MTBS_RASTERS = False to skip that (Step 4 can extract the
handful it needs on demand).
"""

import os
import sys
import shutil
import zipfile
from pathlib import Path
from _repo import ROOT as _ROOT

# ============================================================================
# CONFIG  -- the only part you should need to touch
# ============================================================================
# Where the project lives. Auto-detected below, but you can hard-set it.
# For Colab, this is typically the WILDFIRE_ROOT env var.
FORCE = False                    # True = re-extract even if outputs already exist
EXTRACT_MTBS_RASTERS = True      # False = skip the ~1.7 GB of annual rasters


def find_base_dir() -> Path:
    """Locate the project root (the folder that contains 'Raw Data')."""
    candidates = []
    # 1) Google Colab default mount
    candidates.append(_ROOT)
    # 2) One level up from this script (Code/ -> project root)
    try:
        candidates.append(Path(__file__).resolve().parents[1])
    except NameError:
        pass  # __file__ undefined when pasted into a notebook cell
    # 3) Current working dir and its parent
    candidates.append(Path.cwd())
    candidates.append(Path.cwd().parent)
    # 4) Known local path (harmless if it doesn't exist)
    candidates.append(_ROOT)

    for c in candidates:
        if c and (c / "data" / "raw").is_dir():
            return c
    raise SystemExit(
        "ERROR: could not find the project root (a folder containing 'Raw Data').\n"
        "Set BASE_DIR manually at the top of find_base_dir()."
    )


BASE_DIR  = find_base_dir()
RAW_DIR   = BASE_DIR / "data" / "raw"
OUT_DIR   = BASE_DIR / "data" / "unzipped"

# Sub-destinations for each data type
DEST = {
    "turbidity": OUT_DIR / "WPQ_turbidity",
    "carbon":    OUT_DIR / "WPQ_carbon",
    "gages":     OUT_DIR / "GAGES_csv",
    "fod":       OUT_DIR / "MTBS" / "FODpoints",
    "rasters":   OUT_DIR / "MTBS" / "rasters",
}

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def human(nbytes: int) -> str:
    """Bytes -> human-readable size string."""
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024 or unit == "GB":
            return f"{nbytes:,.1f} {unit}"
        nbytes /= 1024.0


def extract_member(zf: zipfile.ZipFile, member: str, target: Path) -> int:
    """Extract one archive member to an exact target path. Returns bytes written."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return target.stat().st_size


def state_code_from_name(filename: str, token: str) -> str:
    """'AZturbidity.zip' + token 'turbidity' -> 'AZ'. Case-insensitive."""
    stem = Path(filename).stem                      # e.g. 'AZturbidity'
    low  = stem.lower()
    idx  = low.find(token.lower())
    code = stem[:idx] if idx > 0 else stem
    return code.strip().upper()


# ---------------------------------------------------------------------------
# 1 & 2) Water-quality zips (turbidity, carbon)
# ---------------------------------------------------------------------------
def unzip_water_quality(src_folder: Path, token: str, kind_key: str) -> list:
    """Extract the single resultphyschem.csv from each state zip and rename it."""
    dest = DEST[kind_key]
    dest.mkdir(parents=True, exist_ok=True)
    zips = sorted(src_folder.glob("*.zip"))
    print(f"\n--- {kind_key.upper()}: found {len(zips)} state zip(s) in '{src_folder.name}' ---")

    states_done = []
    for z in zips:
        state = state_code_from_name(z.name, token)
        out_csv = dest / f"{state}_{kind_key}.csv"

        if out_csv.exists() and not FORCE:
            print(f"  [skip] {state}: {out_csv.name} already exists "
                  f"({human(out_csv.stat().st_size)})")
            states_done.append(state)
            continue

        with zipfile.ZipFile(z) as zf:
            # Find the CSV member (robust to any exact filename)
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            if not csv_members:
                print(f"  [WARN] {state}: NO .csv inside {z.name} -> skipped")
                continue
            if len(csv_members) > 1:
                print(f"  [WARN] {state}: {len(csv_members)} CSVs inside {z.name}, "
                      f"using first: {csv_members[0]}")
            size = extract_member(zf, csv_members[0], out_csv)
        print(f"  [ok]   {state}: {csv_members[0]} -> {out_csv.name} ({human(size)})")
        states_done.append(state)

    print(f"  => states extracted: {sorted(set(states_done))}")
    return sorted(set(states_done))


# ---------------------------------------------------------------------------
# 3) GAGES-II characteristics CSV zip (keep CONUS 'conterm_*' tables only)
# ---------------------------------------------------------------------------
def unzip_gages_csv() -> list:
    dest = DEST["gages"]
    dest.mkdir(parents=True, exist_ok=True)
    matches = list((RAW_DIR / "GAGES-II Basin Characteristics").glob("*csv-format*.zip"))
    print(f"\n--- GAGES-II characteristics: found {len(matches)} csv zip(s) ---")
    if not matches:
        print("  [WARN] no 'spreadsheets-in-csv-format.zip' found -> skipped")
        return []

    written = []
    with zipfile.ZipFile(matches[0]) as zf:
        for m in zf.namelist():
            base = Path(m).name
            keep = base.startswith("conterm_") or base == "variable_descriptions.txt"
            if not keep:
                continue  # skip AKHIPR_* and anything else
            out = dest / base
            if out.exists() and not FORCE:
                written.append(base)
                continue
            size = extract_member(zf, m, out)
            written.append(base)
            print(f"  [ok]   {base} ({human(size)})")
    print(f"  => {len(written)} CONUS tables in {dest}")
    return written


# ---------------------------------------------------------------------------
# 4a) MTBS fire ignition-points shapefile (all sidecar files)
# ---------------------------------------------------------------------------
def unzip_fod_points() -> bool:
    dest = DEST["fod"]
    dest.mkdir(parents=True, exist_ok=True)
    fod_zip = RAW_DIR / "MTBS Fire Occurrence" / "mtbs_fod_pts_data.zip"
    print(f"\n--- MTBS fire ignition points ---")
    if not fod_zip.exists():
        print(f"  [WARN] {fod_zip.name} not found -> skipped")
        return False

    with zipfile.ZipFile(fod_zip) as zf:
        for m in zf.namelist():
            base = Path(m).name
            if not base:
                continue
            out = dest / base
            if out.exists() and not FORCE:
                print(f"  [skip] {base} already exists")
                continue
            size = extract_member(zf, m, out)
            print(f"  [ok]   {base} ({human(size)})")
    have_shp = (dest / "mtbs_FODpoints_DD.shp").exists()
    print(f"  => shapefile present: {have_shp}")
    return have_shp


# ---------------------------------------------------------------------------
# 4b) MTBS annual thematic burn-severity rasters (.tif + .xml)
# ---------------------------------------------------------------------------
def unzip_mtbs_rasters() -> list:
    dest = DEST["rasters"]
    src  = RAW_DIR / "MTBS Fire Occurrence"
    year_zips = sorted(src.glob("mtbs_CONUS_*.zip"))
    print(f"\n--- MTBS annual burn-severity rasters ---")
    if not EXTRACT_MTBS_RASTERS:
        print(f"  [skip] EXTRACT_MTBS_RASTERS = False "
              f"({len(year_zips)} yearly rasters left zipped; Step 4 can extract on demand)")
        return []

    dest.mkdir(parents=True, exist_ok=True)
    print(f"  found {len(year_zips)} yearly raster zip(s) -- this is the large one (~1.7 GB)")
    years_done, total = [], 0
    for z in year_zips:
        with zipfile.ZipFile(z) as zf:
            tifs = [m for m in zf.namelist() if m.lower().endswith(".tif")]
            xmls = [m for m in zf.namelist() if m.lower().endswith(".xml")]
            for m in tifs + xmls:
                out = dest / Path(m).name
                if out.exists() and not FORCE:
                    continue
                total += extract_member(zf, m, out)
        yr = "".join(ch for ch in z.stem if ch.isdigit())[-4:]
        years_done.append(yr)
        print(f"  [ok]   {z.name} -> {len(tifs)} tif + {len(xmls)} xml")
    print(f"  => {len(years_done)} years, "
          f"years {min(years_done) if years_done else '-'}-"
          f"{max(years_done) if years_done else '-'}, "
          f"~{human(total)} newly written")
    return years_done


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 70)
    print("STEP 1: BULK UNZIP")
    print("=" * 70)
    print(f"Project root : {BASE_DIR}")
    print(f"Reading from : {RAW_DIR}")
    print(f"Writing to   : {OUT_DIR}")
    print(f"FORCE re-extract: {FORCE}   |   Extract rasters: {EXTRACT_MTBS_RASTERS}")

    turb_states  = unzip_water_quality(RAW_DIR / "WPQ Turbidity",       "turbidity", "turbidity")
    carb_states  = unzip_water_quality(RAW_DIR / "WPQ Organic Carbon",  "carbon",    "carbon")
    gages_tables = unzip_gages_csv()
    have_fod     = unzip_fod_points()
    raster_years = unzip_mtbs_rasters()

    # ---- final summary + sanity checks -------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Turbidity states ({len(turb_states)}): {turb_states}")
    print(f"Carbon    states ({len(carb_states)}): {carb_states}")
    only_turb = sorted(set(turb_states) - set(carb_states))
    only_carb = sorted(set(carb_states) - set(turb_states))
    if only_turb:
        print(f"  [note] states with turbidity but NO carbon: {only_turb}")
    if only_carb:
        print(f"  [note] states with carbon but NO turbidity: {only_carb}")
    if not only_turb and not only_carb:
        print("  [good] turbidity and carbon cover the SAME states.")
    print(f"GAGES-II CONUS tables extracted: {len(gages_tables)}")
    print(f"MTBS ignition-points shapefile ready: {have_fod}")
    print(f"MTBS raster years extracted: {len(raster_years)}"
          + ("" if EXTRACT_MTBS_RASTERS else "  (skipped by config)"))

    # total footprint of the clean folder
    total = sum(f.stat().st_size for f in OUT_DIR.rglob("*") if f.is_file())
    print(f"\nTotal size of data/unzipped: {human(total)}")
    print("STEP 1 DONE.")


if __name__ == "__main__":
    main()
