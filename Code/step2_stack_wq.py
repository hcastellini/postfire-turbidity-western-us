"""
STEP 2 of the wildfire water-quality ML pipeline
================================================
STACK + CLEAN the water-quality measurements into two tidy long tables:
    data/turbidity_all.csv
    data/doc_all.csv

Plain-language summary
----------------------
Step 1 gave us 11 turbidity CSVs and 11 carbon CSVs, each in the raw 81-column
Water Quality Portal (WQP) "resultphyschem" format. This script:

  1. Reads each file, keeping only the columns we need.
  2. Keeps only the right measurement:
        - turbidity : CharacteristicName == "Turbidity"
        - DOC       : CharacteristicName == "Organic carbon"
                      AND ResultSampleFractionText == "Dissolved"
       (That fraction filter is what makes it DISSOLVED organic carbon rather
        than total or particulate carbon.)
  3. Standardizes the sample date and drops rows whose date won't parse.
  4. Filters to valid units and standardizes them
        - turbidity : nephelometric family (NTU, FNU, NTRU, ...) kept as-is;
                      we DO NOT convert between families (not physically valid).
        - DOC       : mg/L kept; ug/L converted to mg/L (/1000); others dropped.
  5. Drops physically impossible values (non-numeric, negative, absurd outliers).
  6. Derives `usgs_staid` from the site id ("USGS-09471000" -> "09471000"),
     the key that will later join to the GAGES-II watersheds.

Output columns (both tables identical shape):
    parameter, site_id, usgs_staid, site_name, date, value,
    unit_raw, unit_std, source_state, provider, act_lat, act_lon

Runs on pandas only (Colab or your local conda `base`).
"""

import glob
from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd

# ============================================================================
# CONFIG
# ============================================================================
# Physically-plausible bounds (generous on purpose -- we only want to kill
# obvious errors, not real post-fire spikes).
TURB_MIN, TURB_MAX = 0.0, 100_000.0     # NTU-family. Post-fire debris flows can
                                        # reach tens of thousands; >100k = error.
DOC_MIN,  DOC_MAX  = 0.0, 1_000.0       # mg/L. Natural+post-fire rarely >~100;
                                        # >1000 almost certainly a units mistake.

# Accepted turbidity units (normalized: uppercased, spaces stripped).
# Grouped into families for the standardized label; values are NOT converted.
TURB_UNIT_FAMILY = {
    "NTU": "NTU", "NTRU": "NTU", "NTMU": "NTU",          # nephelometric
    "FNU": "FNU", "FNRU": "FNU",                          # formazin nephelometric
    "FTU": "FTU", "FAU": "FTU", "FBU": "FTU",             # formazin
    "JTU": "JTU",                                         # Jackson
}

# Accepted DOC units (normalized). ug/L is converted to mg/L.
DOC_UNIT_TO_MGL = {
    "MG/L": 1.0, "MG/LASC": 1.0, "MG/LAS C": 1.0, "MG/L AS C": 1.0,
    "UG/L": 0.001, "UG/LASC": 0.001,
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


BASE_DIR  = find_base_dir()
UNZIP_DIR = BASE_DIR / "data" / "unzipped"
OUT_DIR   = BASE_DIR / "data"

# Raw WQP columns we keep -> short names we use downstream
COLMAP = {
    "MonitoringLocationIdentifier":      "site_id",
    "MonitoringLocationName":            "site_name",
    "ActivityStartDate":                 "date",
    "CharacteristicName":                "characteristic",
    "ResultMeasureValue":                "value",
    "ResultMeasure/MeasureUnitCode":     "unit_raw",
    "ResultSampleFractionText":          "fraction",
    "ActivityLocation/LatitudeMeasure":  "act_lat",
    "ActivityLocation/LongitudeMeasure": "act_lon",
    "ProviderName":                      "provider",
}
WANTED = set(COLMAP.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def norm_unit(u: str) -> str:
    """Uppercase + strip all whitespace, so 'mg/l' and 'MG/L ' -> 'MG/L'."""
    if not isinstance(u, str):
        return ""
    return "".join(u.split()).upper()


def usgs_staid(site_id: str):
    """'USGS-09471000' -> '09471000' (string, leading zeros kept). Else None."""
    if isinstance(site_id, str) and site_id.upper().startswith("USGS-"):
        return site_id.split("-", 1)[1].strip()
    return None


def read_wq_csv(path: Path) -> pd.DataFrame:
    """Read one WQP file keeping only WANTED columns; robust to encoding."""
    read_kwargs = dict(usecols=lambda c: c in WANTED, dtype=str, low_memory=False)
    try:
        df = pd.read_csv(path, encoding="utf-8", **read_kwargs)
    except (UnicodeDecodeError, Exception):
        df = pd.read_csv(path, encoding="latin-1", **read_kwargs)
    df = df.rename(columns=COLMAP)
    # Guarantee every expected column exists even if a file lacked one
    for short in COLMAP.values():
        if short not in df.columns:
            df[short] = np.nan
    return df


def state_from_filename(path: Path) -> str:
    """'AZ_turbidity.csv' -> 'AZ'."""
    return path.name.split("_", 1)[0].upper()


def coerce_values(s: pd.Series):
    """Return (numeric series, n_censored) where censored = contains '<' or '>'."""
    censored = s.fillna("").str.contains(r"[<>]", regex=True).sum()
    num = pd.to_numeric(s, errors="coerce")
    return num, int(censored)


# ---------------------------------------------------------------------------
# Per-parameter cleaning
# ---------------------------------------------------------------------------
def clean_one_file(path: Path, parameter: str) -> dict:
    """Load + clean a single state file. Returns dict with df and a funnel dict."""
    state = state_from_filename(path)
    df = read_wq_csv(path)
    funnel = {"state": state, "read": len(df)}

    # 1) keep the right characteristic (+ fraction for DOC)
    char = df["characteristic"].fillna("").str.strip().str.lower()
    if parameter == "turbidity":
        df = df[char == "turbidity"].copy()
    else:  # doc
        frac = df["fraction"].fillna("").str.strip().str.lower()
        df = df[(char == "organic carbon") & (frac == "dissolved")].copy()
    funnel["characteristic"] = len(df)

    # 2) parse date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"].notna()].copy()
    funnel["valid_date"] = len(df)

    # 3) units
    df["unit_norm"] = df["unit_raw"].map(norm_unit)
    if parameter == "turbidity":
        df = df[df["unit_norm"].isin(TURB_UNIT_FAMILY)].copy()
        df["unit_std"] = df["unit_norm"].map(TURB_UNIT_FAMILY)
        unit_factor = 1.0
    else:
        df = df[df["unit_norm"].isin(DOC_UNIT_TO_MGL)].copy()
        df["unit_std"] = "mg/L"
        unit_factor = df["unit_norm"].map(DOC_UNIT_TO_MGL)
    funnel["valid_unit"] = len(df)

    # 4) numeric value (track below-detection "<" values we lose)
    num, n_censored = coerce_values(df["value"])
    df["value"] = num * unit_factor          # unit_factor==1.0 for turbidity
    funnel["censored_dropped"] = n_censored
    df = df[df["value"].notna()].copy()
    funnel["numeric_value"] = len(df)

    # 5) physical bounds
    lo, hi = (TURB_MIN, TURB_MAX) if parameter == "turbidity" else (DOC_MIN, DOC_MAX)
    before = len(df)
    df = df[(df["value"] >= lo) & (df["value"] <= hi)].copy()
    funnel["in_bounds"] = len(df)
    funnel["out_of_bounds_dropped"] = before - len(df)

    # 6) finalize columns
    df["parameter"]    = parameter
    df["usgs_staid"]   = df["site_id"].map(usgs_staid)
    df["source_state"] = state
    df["date"]         = df["date"].dt.strftime("%Y-%m-%d")

    out_cols = ["parameter", "site_id", "usgs_staid", "site_name", "date",
                "value", "unit_raw", "unit_std", "source_state",
                "provider", "act_lat", "act_lon"]
    df = df[out_cols]
    funnel["final"] = len(df)
    return {"df": df, "funnel": funnel}


def process_parameter(parameter: str, folder: Path, out_path: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    print("\n" + "=" * 78)
    print(f"{parameter.upper()}: {len(files)} state file(s) from {folder}")
    print("=" * 78)
    header = (f"{'state':6s}{'read':>10s}{'charac':>9s}{'date':>8s}"
              f"{'unit':>8s}{'numeric':>9s}{'inbnds':>8s}{'<cens>':>8s}{'oob':>6s}")
    print(header)
    print("-" * len(header))

    parts = []
    for f in files:
        r = clean_one_file(f, parameter)
        fn = r["funnel"]
        print(f"{fn['state']:6s}{fn['read']:>10,d}{fn['characteristic']:>9,d}"
              f"{fn['valid_date']:>8,d}{fn['valid_unit']:>8,d}"
              f"{fn['numeric_value']:>9,d}{fn['in_bounds']:>8,d}"
              f"{fn['censored_dropped']:>8,d}{fn['out_of_bounds_dropped']:>6,d}")
        parts.append(r["df"])

    allrows = pd.concat(parts, ignore_index=True)
    # drop exact duplicate measurements (same site/date/value/unit)
    before = len(allrows)
    allrows = allrows.drop_duplicates(
        subset=["parameter", "site_id", "date", "value", "unit_raw"]
    ).reset_index(drop=True)
    dropped_dups = before - len(allrows)

    allrows.to_csv(out_path, index=False)

    # ---- report --------------------------------------------------------
    n_sites = allrows["site_id"].nunique()
    n_usgs  = allrows.loc[allrows["usgs_staid"].notna(), "usgs_staid"].nunique()
    n_nonusgs = allrows.loc[allrows["usgs_staid"].isna(), "site_id"].nunique()
    print("-" * len(header))
    print(f"TOTAL rows kept        : {len(allrows):,}  (dropped {dropped_dups:,} exact dup rows)")
    print(f"Unique sites           : {n_sites:,}")
    print(f"  ...that are USGS-###  : {n_usgs:,}  (these can join to GAGES-II)")
    print(f"  ...non-USGS (no STAID): {n_nonusgs:,}  (will not join to a watershed)")
    print(f"Date range             : {allrows['date'].min()}  ->  {allrows['date'].max()}")
    v = allrows["value"]
    unit_lbl = allrows["unit_std"].mode().iat[0] if len(allrows) else "?"
    print(f"Value ({unit_lbl})  min/median/max: "
          f"{v.min():.3g} / {v.median():.3g} / {v.max():.3g}")
    print("Units kept (unit_raw -> count):")
    print(allrows["unit_raw"].value_counts().head(12).to_string())
    print(f"Saved -> {out_path}")
    return allrows


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 78)
    print("STEP 2: STACK + CLEAN WATER QUALITY")
    print("=" * 78)
    print(f"Project root: {BASE_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    turb = process_parameter("turbidity",
                             UNZIP_DIR / "WPQ_turbidity",
                             OUT_DIR / "turbidity_all.csv")
    doc  = process_parameter("doc",
                             UNZIP_DIR / "WPQ_carbon",
                             OUT_DIR / "doc_all.csv")

    print("\n" + "=" * 78)
    print("STEP 2 DONE.")
    print(f"  turbidity_all.csv : {len(turb):,} rows, "
          f"{turb['usgs_staid'].notna().sum():,} rows on USGS sites")
    print(f"  doc_all.csv       : {len(doc):,} rows, "
          f"{doc['usgs_staid'].notna().sum():,} rows on USGS sites")
    print("=" * 78)


if __name__ == "__main__":
    main()
