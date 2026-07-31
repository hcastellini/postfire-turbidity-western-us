"""
STEP 15 of the redesign  (Phase 3: the HEADLINE model)
======================================================
CROSS-WATERSHED Random Forest: predict turbidity / DOC at genuinely unseen
watersheds. This is the transferability test the reference paper could not do
(it had 4 gages in 2 rivers); ours spans hundreds of western-US watersheds.

Plain-language summary
----------------------
Target = the measured constituent (turbidity FNU / DOC mg/L). Features = the daily
drivers (discharge, antecedent precip, temperature, season) + fire signal
(days_since_fire, post_fire, burn severity) + static watershed traits. We evaluate
with GROUPED cross-validation by watershed (GroupKFold) so no watershed appears in
both train and test -- the honest "predict an ungauged basin" test. We report
R2 (= NSE), RMSE, MAE, PBIAS, Spearman on pooled out-of-fold predictions, versus a
predict-the-mean baseline, then fit a final model and produce SHAP plots. The burn
severity + days_since_fire SHAP values are the quantified post-fire signal.

Why GroupKFold and not literal leave-ONE-out: with hundreds of watersheds and 100k+
rows, leaving out one watershed at a time = hundreds of forest fits (hours).
GroupKFold(10) holds out ~1/10 of the watersheds each fold -- same no-leakage
guarantee, tractable, more stable metrics.

Outputs (results/): modelB_metrics.txt, modelB_oof_{target}.csv,
  modelB_{target}_shap_beeswarm.png / _shap_bar.png / _pred_vs_actual.png

Needs scikit-learn, shap, matplotlib.  Run in Colab (!pip install shap).
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

try:
    import shap
except ImportError:
    raise SystemExit("shap required.  Install:  pip install shap")

# ============================================================================
# CONFIG
# ============================================================================
TARGETS     = ["turbidity", "doc"]         # fdom is too recent -> Model A only
LOG_TARGET  = {"turbidity": True, "doc": True}   # skewed positives -> model log1p
N_SPLITS    = 5      # grouped folds; 5 = ~55 watersheds held out each, plenty
SHAP_SAMPLE = 800    # SHAP is interpretation-only; small sample so it can't hang
# Cap rows per watershed: balances influence across watersheds (a few continuous
# sites otherwise dominate) AND cuts runtime. This is the ONLY accuracy-relevant
# knob. 400 = the balanced/honest transferability estimate (recommended headline).
# Set 0 to train+evaluate on EVERY row (max data, but the metric is dominated by
# the ~44 heavily-monitored watersheds; slower).
MAX_ROWS_PER_WS = 400
# Full-accuracy forest: UNBOUNDED depth (no cap on model capacity). Speed comes
# from N_SPLITS and the row cap, not from weakening the model.
RF_PARAMS   = dict(n_estimators=200, min_samples_leaf=5, max_features="sqrt",
                   random_state=42, n_jobs=-1)

# columns that are keys / target / would leak, not features
DROP_COLS = {"GAGE_ID", "site_id", "date", "value", "fire_year",
             "fire_ig_date", "source"}


def find_modeling_dir() -> Path:
    for c in [_ROOT / "data",
              _ROOT,
              (Path(__file__).resolve().parents[1] / "data"
               if "__file__" in globals() else None),
              Path.cwd() / "data", Path.cwd(),
              _ROOT / "data"]:
        if c and (c / "observation_features_turbidity.csv.gz").exists():
            return c
    raise SystemExit("Could not find observation_features_turbidity.csv.gz.")


CLEAN   = find_modeling_dir()
OUT_DIR = (CLEAN.parent / "results") if CLEAN.name == "data" else CLEAN / "results"


def load_obs(name) -> pd.DataFrame:
    df = pd.read_csv(CLEAN / f"observation_features_{name}.csv.gz",
                     dtype={"GAGE_ID": str, "site_id": str})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["is_continuous"] = (df["source"] == "continuous").astype(int)
    return df


def feature_cols(df) -> list:
    feats = []
    for c in df.columns:
        if c in DROP_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feats.append(c)
    return feats


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "n": len(y),
        "R2_NSE": r2_score(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": mean_absolute_error(y, p),
        "PBIAS_%": float(100 * (p - y).sum() / (y.sum() + 1e-9)),
        "Spearman": float(pd.Series(y).corr(pd.Series(p), method="spearman")),
        "RMSE_mean_baseline": float(np.sqrt(((y - y.mean()) ** 2).mean())),
    }


def run_target(name, out_lines):
    print("\n" + "=" * 74)
    print(f"MODEL B (cross-watershed): {name}")
    print("=" * 74)
    df = load_obs(name)
    n_full = len(df)
    if MAX_ROWS_PER_WS:
        df = (df.sample(frac=1, random_state=0)
                .groupby("GAGE_ID", sort=False).head(MAX_ROWS_PER_WS)
                .reset_index(drop=True))
    feats = feature_cols(df)
    X, y, groups = df[feats], df["value"].astype(float), df["GAGE_ID"]
    n_ws = groups.nunique()
    log = LOG_TARGET[name]
    print(f"rows: {len(df):,} (from {n_full:,}; cap {MAX_ROWS_PER_WS}/watershed)   "
          f"watersheds: {n_ws:,}   features: {len(feats)}   log-target: {log}")

    n_splits = min(N_SPLITS, n_ws)
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("rf", RandomForestRegressor(**RF_PARAMS))])
    yt = np.log1p(y) if log else y
    print(f"Running GroupKFold({n_splits}) cross-val predict "
          f"(watersheds held out per fold)...")
    oof_t = cross_val_predict(pipe, X, yt, groups=groups,
                              cv=GroupKFold(n_splits=n_splits), n_jobs=1)
    oof = np.expm1(oof_t) if log else oof_t
    oof = np.clip(oof, 0, None)

    # Evaluate in the MODELED space (log1p for skewed targets) as the primary
    # skill metric -- original-units R2 is meaningless for a variable spanning
    # 0..1e5 (a few extreme values dominate). Report original-units RMSE/MAE/PBIAS
    # too, since those are interpretable. Spearman is identical in both spaces.
    yv, pv = y.values, np.clip(oof, 0, None)
    if log:
        ys, ps, space = np.log1p(yv), np.log1p(pv), "log1p"
    else:
        ys, ps, space = yv, pv, "linear"
    m_model = metrics(ys, ps)          # R2/NSE + Spearman in the modeled space
    m_orig  = metrics(yv, pv)          # RMSE/MAE/PBIAS in original units
    r2, spear = m_model["R2_NSE"], m_model["Spearman"]
    beats = r2 > 0

    print("\nGrouped-CV performance (pooled out-of-fold):")
    print(f"  R2 / NSE ({space} space) : {r2:.3f}   <- primary skill metric")
    print(f"  Spearman rank corr       : {spear:.3f}")
    print(f"  RMSE (original units)    : {m_orig['RMSE']:.4g}")
    print(f"  MAE  (original units)    : {m_orig['MAE']:.4g}")
    print(f"  PBIAS %                  : {m_orig['PBIAS_%']:.3g}")
    print(f"  R2 (original units)      : {m_orig['R2_NSE']:.3f}  (tail-dominated; context only)")
    print(f"  -> RF {'BEATS' if beats else 'does NOT beat'} predict-the-mean "
          f"(R2>0 in {space} space).")
    out_lines.append(f"[{name}] n={len(yv)} watersheds={n_ws} "
                     f"R2_{space}={r2:.3f} Spearman={spear:.3f} "
                     f"RMSE_orig={m_orig['RMSE']:.3g} beats_baseline={beats}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oo = df[["GAGE_ID", "site_id", "date", "value"]].copy()
    oo["predicted"] = oof
    oo.to_csv(OUT_DIR / f"modelB_oof_{name}.csv", index=False)

    # pred vs actual (log-log; values span orders of magnitude)
    plt.figure(figsize=(5, 5))
    plt.scatter(y + 1, oof + 1, s=4, alpha=0.15, edgecolor="none")
    lim = [1, max(y.max(), oof.max()) + 1]
    plt.plot(lim, lim, "r--", lw=1)
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel(f"actual {name}+1"); plt.ylabel("predicted+1 (out-of-fold)")
    plt.title(f"Model B {name}: grouped-CV fit  (R2 {space}={r2:.2f}, "
              f"Spearman={spear:.2f})")
    plt.tight_layout(); plt.savefig(_ROOT / "figures" / "diagnostics" / f"modelB_{name}_pred_vs_actual.png", dpi=140)
    plt.close()

    # ---- final model on ALL rows -----------------------------------------
    imp = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imp.fit_transform(X), columns=feats, index=X.index)
    rf = RandomForestRegressor(**RF_PARAMS).fit(X_imp, yt)

    # INSTANT feature ranking from the fitted forest -- always prints, no SHAP wait.
    # This is the guaranteed answer to "does the fire signal matter?".
    fi = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)
    print("\nTop 15 features by RF importance "
          "(fire signal = days_since_fire / post_fire / pct_high / sev_mean_burned):")
    print(fi.head(15).to_string())
    out_lines.append(f"[{name}] top: " + ", ".join(fi.head(6).index))

    # SHAP plots (publication-quality) -- small sample + GUARDED so a slowdown can
    # neither block nor crash the run; metrics/OOF/importances are already done.
    try:
        samp = X_imp.sample(min(SHAP_SAMPLE, len(X_imp)), random_state=0)
        sv = shap.TreeExplainer(rf).shap_values(samp)
        for kind, fn in [(None, "beeswarm"), ("bar", "bar")]:
            shap.summary_plot(sv, samp, plot_type=kind, show=False, max_display=18)
            plt.title(f"Model B {name}: SHAP ({fn})")
            plt.tight_layout()
            plt.savefig(_ROOT / "figures" / "diagnostics" / f"modelB_{name}_shap_{fn}.png", dpi=140)
            plt.close()
        print(f"  SHAP plots saved ({len(samp):,}-row sample).")
    except Exception as ex:
        print(f"  [SHAP skipped: {type(ex).__name__}] -- the RF-importance ranking "
              f"above already answers the fire-signal question.")


def main():
    print("=" * 74)
    print("STEP 15: CROSS-WATERSHED MODEL B  (headline transferability)")
    print("=" * 74)
    print(f"Clean dir : {CLEAN}\nOutputs   : {OUT_DIR}")
    out_lines = []
    for name in TARGETS:
        if (CLEAN / f"observation_features_{name}.csv.gz").exists():
            run_target(name, out_lines)
        else:
            print(f"\n[skip] observation_features_{name}.csv.gz not found")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (_ROOT / "results" / "modelB_metrics.txt").write_text("\n".join(out_lines) + "\n")
    print("\n" + "=" * 74)
    print("STEP 15 DONE. Outputs in:", OUT_DIR)
    print("=" * 74)


if __name__ == "__main__":
    main()
