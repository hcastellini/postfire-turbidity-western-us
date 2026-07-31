"""
STEP 19 of the redesign  (make fire PREDICTIVELY matter)
========================================================
The level models (Model B) showed fire ranks low for predicting turbidity
*levels*, because the fire signal lives in the extremes. So here we predict the
EXTREMES directly: a gradient-boosting classifier for "is this a post-fire-style
turbidity SPIKE day?", evaluated leave-watersheds-out.

Two questions:
  1. Can we predict spike days at UNSEEN watersheds? (ROC-AUC / PR-AUC vs base rate)
  2. Does ADDING the fire features (days_since_fire, severity, ...) improve the
     model over a setting+flow-only model? If yes -> fire predictively matters.

Also reports permutation importance -- we expect days_since_fire + setting
(elevation/aridity/slope) near the top, matching the Step 14-18 story.

Model: HistGradientBoostingClassifier (sklearn's XGBoost-style GBM; fast, native
NaN handling) -- the "expand beyond Random Forest" step.

Input: observation_features_turbidity.csv.gz (continuous sites).
Outputs (results/): step19_spike_importance.png, step19_metrics.txt
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.inspection import permutation_importance

# baseline (defines the "spike" label) uses flow/weather only, as in Steps 14/17
DYNAMIC = ["discharge_cfs", "Q_ma3", "Q_ma7", "Q_anom", "log_Q",
           "ppt", "cum_ppt_1", "cum_ppt_3", "cum_ppt_7", "cum_ppt_14", "cum_ppt_30",
           "tmean", "tmean_ma3", "tmean_ma7", "tmax", "month", "doy_sin", "doy_cos"]
FIRE_FEATS = ["days_since_fire", "post_fire", "burnbndac_acres",
              "pct_unburned_low", "pct_low", "pct_moderate", "pct_high",
              "pct_incr_green", "pct_burned_any", "sev_mean_burned",
              "high_frac_of_burned"]
DROP = {"GAGE_ID", "site_id", "date", "value", "source", "fire_year",
        "fire_ig_date", "spike", "is_base"}
RECOVER_DAYS, MIN_BASE = 730, 100
RF_BASE = dict(n_estimators=150, min_samples_leaf=5, max_features="sqrt",
               random_state=42, n_jobs=-1)


def find_clean() -> Path:
    for c in [Path.cwd() / "data", Path.cwd(),
              _ROOT / "data", _ROOT,
              _ROOT / "data"]:
        if c and (c / "observation_features_turbidity.csv.gz").exists():
            return c
    raise SystemExit("Need observation_features_turbidity.csv.gz.")


CLEAN = find_clean()
OUT = (CLEAN.parent / "results") if CLEAN.name == "data" else CLEAN / "results"


def label_spikes(df):
    """Per-site flow/weather baseline -> flag days above the site's 95th-pct residual."""
    feats = [c for c in DYNAMIC if c in df.columns]
    parts = []
    for gid, g in df.groupby("GAGE_ID"):
        g = g.reset_index(drop=True)
        is_base = (g["post_fire"] == 0) | (g["days_since_fire"] > RECOVER_DAYS)
        if is_base.sum() < MIN_BASE:
            continue
        y = np.log1p(g["value"].clip(lower=0))
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("rf", RandomForestRegressor(**RF_BASE))])
        pipe.fit(g.loc[is_base, feats], y[is_base])
        resid = y - pipe.predict(g[feats])
        g["spike"] = (resid > resid[is_base].quantile(0.95)).astype(int)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def cv_auc(X, y, groups, tag):
    clf = HistGradientBoostingClassifier(random_state=42, max_iter=300,
                                          learning_rate=0.06)
    cv = GroupKFold(n_splits=5)
    proba = cross_val_predict(clf, X, y, groups=groups, cv=cv,
                              method="predict_proba", n_jobs=1)[:, 1]
    auc = roc_auc_score(y, proba)
    ap = average_precision_score(y, proba)
    print(f"  {tag:16s}  ROC-AUC={auc:.3f}  PR-AUC={ap:.3f}")
    return auc, ap


def main():
    print("=" * 74)
    print("STEP 19: GRADIENT-BOOSTING SPIKE CLASSIFIER (does fire predict spikes?)")
    print("=" * 74)
    df = pd.read_csv(CLEAN / "observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str})
    df = df[df["source"] == "continuous"].copy()
    df["days_since_fire"] = pd.to_numeric(df["days_since_fire"], errors="coerce")
    df = label_spikes(df)

    groups = df["GAGE_ID"]
    feats_all = [c for c in df.columns
                 if c not in DROP and pd.api.types.is_numeric_dtype(df[c])]
    feats_nofire = [c for c in feats_all if c not in FIRE_FEATS]
    y = df["spike"].values
    base_rate = y.mean()
    print(f"rows: {len(df):,}  watersheds: {groups.nunique()}  "
          f"spike base rate: {base_rate:.1%}\n")

    print("Leave-watersheds-out prediction of spike days (AUC 0.5 = no skill):")
    auc_no, ap_no = cv_auc(df[feats_nofire], y, groups, "setting+flow")
    auc_full, ap_full = cv_auc(df[feats_all], y, groups, "+ FIRE feats")
    lift = auc_full - auc_no
    print(f"\n  Adding fire features changes ROC-AUC by {lift:+.3f}  "
          f"-> fire {'IMPROVES' if lift > 0.005 else 'does NOT improve'} spike prediction.")

    # permutation importance on the full model
    clf = HistGradientBoostingClassifier(random_state=42, max_iter=300,
                                          learning_rate=0.06).fit(df[feats_all], y)
    samp = df.sample(min(4000, len(df)), random_state=0)
    pi = permutation_importance(clf, samp[feats_all], samp["spike"], n_repeats=5,
                                random_state=0, scoring="roc_auc", n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=feats_all).sort_values(ascending=False)
    print("\nTop 12 features (permutation importance, drop in AUC when shuffled):")
    print(imp.head(12).to_string())

    OUT.mkdir(parents=True, exist_ok=True)
    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(6.5, 5))
    plt.barh(top.index, top.values,
             color=["#c0392b" if f in FIRE_FEATS else "#2c7fb8" for f in top.index])
    plt.xlabel("permutation importance (AUC drop)")
    plt.title("What predicts a post-fire turbidity spike?\n(red = fire features)")
    plt.tight_layout(); plt.savefig(_ROOT / "figures" / "diagnostics" / "step19_spike_importance.png", dpi=140); plt.close()

    lines = [f"spike base rate={base_rate:.3f}",
             f"AUC setting+flow={auc_no:.3f} PR={ap_no:.3f}",
             f"AUC +fire={auc_full:.3f} PR={ap_full:.3f} lift={lift:+.3f}",
             "top: " + ", ".join(imp.head(6).index)]
    (_ROOT / "results" / "step19_metrics.txt").write_text("\n".join(lines) + "\n")
    print("\nSaved -> step19_spike_importance.png, step19_metrics.txt")
    print("=" * 74)


if __name__ == "__main__":
    main()
