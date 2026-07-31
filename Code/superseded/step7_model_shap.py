"""
STEP 7 of the wildfire water-quality ML pipeline  (your original "Step 6")
==========================================================================
RANDOM FOREST per target, LEAVE-ONE-WATERSHED-OUT cross-validation,
R2 / RMSE (+ robust metrics), and SHAP feature-importance plots.

Plain-language summary
----------------------
For each target (turbidity delta, DOC delta):
  1. Build the feature matrix: burn severity + precipitation + watershed
     characteristics + fire size.
  2. Evaluate with LEAVE-ONE-WATERSHED-OUT CV: hold out every event of one
     watershed at a time, so the model is never tested on a watershed it saw in
     training (prevents leakage from watersheds with many fires).
  3. Report R2, RMSE and robust metrics (MAE, median AE, Spearman) on the pooled
     out-of-fold predictions, vs a naive predict-the-mean baseline.
  4. Fit a final RF on all rows and produce SHAP beeswarm + bar plots.

Honest notes for a SMALL sample
-------------------------------
* N is small (turb ~67 rows/45 watersheds, DOC ~35/22). A NEGATIVE leave-one-out
  R2 is a real possible outcome (weak signal / small N), not a bug.
* Turbidity delta has an extreme outlier, so SIGNED_LOG models it as
  sign(x)*log1p(|x|) (per-target flag; DOC stays raw). Metrics are always
  reported in the original units.
* Imputation happens INSIDE each CV fold (Pipeline) to avoid leakage.

Outputs (results/):
  {tgt}_shap_beeswarm.png, {tgt}_shap_bar.png, {tgt}_pred_vs_actual.png,
  oof_predictions_{tgt}.csv, model_metrics.txt

Needs: scikit-learn, shap, matplotlib.  Colab: !pip install shap
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")               # headless: save PNGs, don't try to display
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import (r2_score, mean_squared_error,
                             mean_absolute_error, median_absolute_error)

try:
    import shap
except ImportError:
    raise SystemExit("shap is required.  Install:  pip install shap")

# ============================================================================
# CONFIG
# ============================================================================
SIGNED_LOG = {"turb": True, "doc": False}   # per-target: model sign(x)*log1p(|x|)
                            # for turbidity (extreme outliers) but keep DOC raw
                            # (range ~ -6..+10). Metrics still reported in
                            # original units.
RF_PARAMS = dict(n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                 random_state=42, n_jobs=-1)

# Feature set: "trimmed" (curated ~12, better at small N) or "full" (all below).
FEATURE_SET = "trimmed"

SEV_FEATURES = ["pct_unburned_low", "pct_low", "pct_moderate", "pct_high",
                "pct_incr_green", "pct_burned_any", "high_frac_of_burned",
                "sev_mean_burned", "ws_area_km2"]
PPT_FEATURES = ["ppt_pre_365", "ppt_post_90", "ppt_mean_annual"]
FIRE_FEATURES = ["burnbndac_acres"]
GAGES_FEATURES = [
    "DRAIN_SQKM", "BAS_COMPACTNESS", "ELEV_MEAN_M_BASIN", "ELEV_STD_M_BASIN",
    "SLOPE_PCT", "RRMEAN", "ASPECT_NORTHNESS", "ASPECT_EASTNESS",
    "KFACT_UP", "PERMAVE", "AWCAVE", "CLAYAVE", "SILTAVE", "SANDAVE",
    "ROCKDEPAVE", "OMAVE", "BDAVE", "HGA", "HGB", "HGC", "HGD",
    "PPTAVG_BASIN", "T_AVG_BASIN", "SNOW_PCT_PRECIP", "PET", "PRECIP_SEAS_IND",
    "BFI_AVE", "TOPWET", "STREAMS_KM_SQ_KM", "RUNAVE7100",
    "FORESTNLCD06", "EVERGRNLCD06", "SHRUBNLCD06", "GRASSNLCD06", "BARRENNLCD06",
]
ALL_FEATURES = SEV_FEATURES + PPT_FEATURES + FIRE_FEATURES + GAGES_FEATURES

# Curated 12-feature set: one or two per physical driver (severity extent+intensity,
# fire size, post/antecedent precip, basin size, steepness, erodibility, fuel,
# climate). Lower variance than 48 features at N=35-67.
TRIMMED_FEATURES = [
    "pct_high", "pct_moderate", "pct_burned_any", "sev_mean_burned",
    "burnbndac_acres", "ppt_post_90", "ppt_pre_365",
    "DRAIN_SQKM", "SLOPE_PCT", "KFACT_UP", "FORESTNLCD06", "PPTAVG_BASIN",
]


# In Colab you can upload JUST modeling_table.csv and point here, e.g.
#   MODELING_CSV = "/content/modeling_table.csv"
MODELING_CSV = None


def find_modeling_csv() -> Path:
    """Locate modeling_table.csv. Unlike earlier steps, Step 7 only needs this
    one file, so it works from a bare CSV upload (Colab) OR the full project."""
    if MODELING_CSV:
        p = Path(MODELING_CSV)
        if p.exists():
            return p
    cands = [
        _ROOT / "data" / "modeling_table.csv",
        Path("/content/modeling_table.csv"),
    ]
    try:
        cands.append(Path(__file__).resolve().parents[1] / "data" / "modeling_table.csv")
    except NameError:
        pass
    cands += [Path.cwd() / "data" / "modeling_table.csv",
              Path.cwd() / "modeling_table.csv",
              _ROOT / "data" / "modeling_table.csv"]
    for c in cands:
        if c.exists():
            return c
    raise SystemExit("Could not find modeling_table.csv. Set MODELING_CSV at the top.")


MODELING = find_modeling_csv()
# Write Outputs next to the project 'Clean Data' if present, else beside the CSV.
OUT_DIR = (MODELING.parent.parent / "results"
           if MODELING.parent.name == "data" else MODELING.parent / "results")


# ---------------------------------------------------------------------------
def fwd(y, use_log):
    return np.sign(y) * np.log1p(np.abs(y)) if use_log else y


def inv(z, use_log):
    return np.sign(z) * np.expm1(np.abs(z)) if use_log else z


def compute_metrics(y, p) -> dict:
    """All in ORIGINAL target units."""
    return {
        "n": len(y),
        "R2": r2_score(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": mean_absolute_error(y, p),
        "MedAE": median_absolute_error(y, p),
        "Spearman": float(pd.Series(y).corr(pd.Series(p), method="spearman")),
        "RMSE_mean_baseline": float(np.sqrt(((y - y.mean()) ** 2).mean())),
    }


def prep(df, target) -> tuple:
    """Return (X, y, groups) for a target: clean window + usable target +
    precip present (unmatched-PRISM watersheds already dropped by this filter)."""
    sel = (df[f"has_{target}_target"] & df["clean_window"]
           & df["ppt_post_90"].notna())
    d = df[sel].copy()
    base = TRIMMED_FEATURES if FEATURE_SET == "trimmed" else ALL_FEATURES
    feats = [c for c in base if c in d.columns]
    X = d[feats]
    y = d[f"{target}_delta"].astype(float)
    groups = d["GAGE_ID"]
    return X, y, groups, feats, d


def run_target(df, target, label, out_lines):
    print("\n" + "=" * 78)
    print(f"TARGET: {label}  ({target}_delta)")
    print("=" * 78)
    X, y, groups, feats, d = prep(df, target)
    use_log = SIGNED_LOG.get(target, False)
    n_ws = groups.nunique()
    print(f"Rows: {len(X):,}   Watersheds (CV folds): {n_ws:,}   Features: {len(feats)}")
    print(f"  target transform: {'signed-log' if use_log else 'raw'}   "
          f"feature set: {FEATURE_SET}")
    if n_ws < 5:
        print("  [WARN] very few watersheds -- CV will be unstable.")
    print(f"  feature:sample ratio = {len(feats)}:{len(X)} "
          f"(high -> rely on SHAP, not raw R2, for interpretation)")

    # ---- leave-one-watershed-out CV --------------------------------------
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(**RF_PARAMS)),
    ])
    logo = LeaveOneGroupOut()
    oof_fwd = cross_val_predict(pipe, X, fwd(y, use_log), groups=groups, cv=logo, n_jobs=-1)
    oof = inv(oof_fwd, use_log)
    m = compute_metrics(y.values, oof)

    print("\nLeave-one-watershed-out performance (pooled out-of-fold):")
    for k in ["n", "R2", "RMSE", "MAE", "MedAE", "Spearman", "RMSE_mean_baseline"]:
        print(f"  {k:20s}: {m[k]:.4g}")
    beats = m["RMSE"] < m["RMSE_mean_baseline"]
    print(f"  -> RF {'BEATS' if beats else 'does NOT beat'} the predict-the-mean baseline.")
    out_lines.append(f"[{label}] n={m['n']} R2={m['R2']:.3f} RMSE={m['RMSE']:.3g} "
                     f"MAE={m['MAE']:.3g} Spearman={m['Spearman']:.3f} "
                     f"beats_baseline={beats}")

    # save OOF predictions
    oof_df = d[["GAGE_ID", "event_id", "fire_year", f"{target}_delta"]].copy()
    oof_df["predicted"] = oof
    oof_df.to_csv(OUT_DIR / f"oof_predictions_{target}.csv", index=False)

    # predicted vs actual plot
    plt.figure(figsize=(5, 5))
    plt.scatter(y, oof, alpha=0.7, edgecolor="k", linewidth=0.3)
    lims = [min(y.min(), oof.min()), max(y.max(), oof.max())]
    plt.plot(lims, lims, "r--", lw=1)
    plt.xlabel(f"actual {target}_delta"); plt.ylabel("predicted (out-of-fold)")
    plt.title(f"{label}: LOWO-CV predicted vs actual")
    plt.tight_layout(); plt.savefig(OUT_DIR / f"{target}_pred_vs_actual.png", dpi=140)
    plt.close()

    # ---- final model on ALL rows + SHAP ----------------------------------
    imp = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imp.fit_transform(X), columns=feats, index=X.index)
    rf = RandomForestRegressor(**RF_PARAMS).fit(X_imp, fwd(y, use_log))

    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(X_imp)

    shap.summary_plot(sv, X_imp, show=False, max_display=15)
    plt.title(f"{label}: SHAP (impact on prediction)")
    plt.tight_layout(); plt.savefig(OUT_DIR / f"{target}_shap_beeswarm.png", dpi=140)
    plt.close()

    shap.summary_plot(sv, X_imp, plot_type="bar", show=False, max_display=15)
    plt.title(f"{label}: SHAP feature importance")
    plt.tight_layout(); plt.savefig(OUT_DIR / f"{target}_shap_bar.png", dpi=140)
    plt.close()

    # top features by mean|SHAP|
    imp_rank = (pd.Series(np.abs(sv).mean(axis=0), index=feats)
                .sort_values(ascending=False))
    print("\nTop 10 features by mean|SHAP|:")
    print(imp_rank.head(10).to_string())
    out_lines.append(f"[{label}] top features: "
                     + ", ".join(imp_rank.head(5).index))


# ============================================================================
def main():
    print("=" * 78)
    print("STEP 7: RANDOM FOREST + LEAVE-ONE-WATERSHED-OUT CV + SHAP")
    print("=" * 78)
    print(f"Modeling table: {MODELING}")
    print(f"Outputs dir   : {OUT_DIR}   SIGNED_LOG={SIGNED_LOG}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MODELING, dtype={"GAGE_ID": str})

    out_lines = []
    run_target(df, "turb", "Peak turbidity change", out_lines)
    run_target(df, "doc",  "Peak DOC change",       out_lines)

    (OUT_DIR / "model_metrics.txt").write_text("\n".join(out_lines) + "\n")
    print("\n" + "=" * 78)
    print("STEP 7 DONE. Outputs written to:", OUT_DIR)
    print("  *_pred_vs_actual.png, *_shap_beeswarm.png, *_shap_bar.png,")
    print("  oof_predictions_*.csv, model_metrics.txt")
    print("=" * 78)


if __name__ == "__main__":
    main()
