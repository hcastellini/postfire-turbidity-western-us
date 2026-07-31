"""Regenerate Fig 5 (ROC + importance) and Fig 6 (predictions vs events) using
HistGradientBoosting -- the SAME classifier as Step 19, so AUCs match the paper
(0.56 -> 0.71). numpy-array-safe plotting."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.experimental import enable_hist_gradient_boosting  # noqa
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.inspection import permutation_importance

plt.rcParams.update({"savefig.dpi": 200, "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 9})
BASE = _ROOT; CLEAN, OUT = BASE/"data", BASE/"figures"/"paper"
DYNAMIC = ["discharge_cfs","Q_ma3","Q_ma7","Q_anom","log_Q","ppt","cum_ppt_1","cum_ppt_3","cum_ppt_7",
           "cum_ppt_14","cum_ppt_30","tmean","tmean_ma3","tmean_ma7","tmax","month","doy_sin","doy_cos"]
FIRE = ["days_since_fire","post_fire","burnbndac_acres","pct_unburned_low","pct_low","pct_moderate",
        "pct_high","pct_incr_green","pct_burned_any","sev_mean_burned"]
FIRERED, FLOWBLUE = "#c0392b", "#2c7fb8"
# Tidy publication codes (defined in the Explanatory Variables table). Keep identical
# to Code/make_paper_figures.py::CODES and Code/make_tables.py::CODES.
CODES = {
    "discharge_cfs": "Q_Mean", "Q_ma3": "Q_MA3", "Q_ma7": "Q_MA7", "Q_anom": "Q_Anom",
    "log_Q": "Q_Log", "ppt": "PPT", "cum_ppt_1": "CUM1_Ppt", "cum_ppt_3": "CUM3_Ppt",
    "cum_ppt_7": "CUM7_Ppt", "cum_ppt_14": "CUM14_Ppt", "cum_ppt_30": "CUM30_Ppt",
    "tmean": "Tmean", "tmean_ma3": "Tmean_MA3", "tmean_ma7": "Tmean_MA7", "tmax": "Tmax",
    "month": "Month", "doy_sin": "DOY_Sin", "doy_cos": "DOY_Cos",
    "days_since_fire": "Days_Since_Fire", "post_fire": "Post_Fire", "burnbndac_acres": "Fire_Size",
    "pct_unburned_low": "Pct_UnburnedLow", "pct_low": "Pct_Low", "pct_moderate": "Pct_Mod",
    "pct_high": "Pct_High", "pct_incr_green": "Pct_IncrGreen", "pct_burned_any": "Pct_Burn",
    "sev_mean_burned": "Sev_Mean", "basin_area_km2": "Basin_Area", "DRAIN_SQKM": "Drain_Area",
    "ELEV_MEAN_M_BASIN": "Elev_Mean", "RRMEAN": "Relief_Ratio", "SLOPE_PCT": "Slope_Pct",
    "AWCAVE": "Soil_AWC", "PERMAVE": "Soil_Perm", "CLAYAVE": "Clay_Pct", "SANDAVE": "Sand_Pct",
    "KFACT_UP": "K_Factor", "PPTAVG_BASIN": "PPT_Avg", "T_AVG_BASIN": "Temp_Avg",
    "SNOW_PCT_PRECIP": "Snow_Pct", "BFI_AVE": "BFI", "TOPWET": "Topo_Wet",
    "FORESTNLCD06": "Forest_Pct", "SHRUBNLCD06": "Shrub_Pct", "GRASSNLCD06": "Grass_Pct",
    "is_outlet": "Is_Outlet",
}
def vcode(f): return CODES.get(f, f)
def HGB(): return HistGradientBoostingClassifier(random_state=42, max_iter=300, learning_rate=0.06)

df = pd.read_csv(CLEAN/"observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str})
df["days_since_fire"] = pd.to_numeric(df["days_since_fire"], errors="coerce")
sp = df[df["source"] == "continuous"].copy()

feats = [c for c in DYNAMIC if c in sp.columns]; parts = []
for gid, g in sp.groupby("GAGE_ID"):
    g = g.reset_index(drop=True); base = (g["post_fire"] == 0) | (g["days_since_fire"] > 730)
    if base.sum() < 100: continue
    y = np.log1p(g["value"].clip(lower=0))
    p = Pipeline([("i", SimpleImputer(strategy="median")),
                  ("rf", RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1))])
    p.fit(g.loc[base, feats], y[base]); resid = y - p.predict(g[feats])
    g["spike"] = (resid > resid[base].quantile(0.95)).astype(int); parts.append(g)
sp = pd.concat(parts, ignore_index=True)
print(f"{len(sp):,} site-days, {sp['GAGE_ID'].nunique()} sites")

feats_all = [c for c in sp.columns if c not in
             {"GAGE_ID","site_id","date","value","source","fire_year","fire_ig_date","spike"}
             and pd.api.types.is_numeric_dtype(sp[c])]
feats_no = [c for c in feats_all if c not in FIRE]
y, groups = sp["spike"].values, sp["GAGE_ID"].values

def cv(feats):
    oof = np.full(len(sp), np.nan); grid = np.linspace(0, 1, 100); curves = []
    for tr, te in GroupKFold(5).split(sp[feats], y, groups):
        clf = HGB().fit(sp[feats].iloc[tr], y[tr])
        pr = clf.predict_proba(sp[feats].iloc[te])[:, 1]; oof[te] = pr
        fpr, tpr, _ = roc_curve(y[te], pr); curves.append(np.interp(grid, fpr, tpr))
    return oof, roc_auc_score(y, oof), grid, np.array(curves)
oof_n, auc_n, grid, cn = cv(feats_no)
oof_f, auc_f, _, cf = cv(feats_all)
ap_n, ap_f = average_precision_score(y, oof_n), average_precision_score(y, oof_f)
print(f"AUC setting+flow={auc_n:.3f}  +fire={auc_f:.3f}  lift={auc_f-auc_n:+.3f} | "
      f"PR-AUC {ap_n:.3f}->{ap_f:.3f}")
pd.DataFrame({"metric": ["auc_setting_flow", "auc_plus_fire", "auc_lift",
                         "prauc_setting_flow", "prauc_plus_fire"],
             "value": [auc_n, auc_f, auc_f-auc_n, ap_n, ap_f]}).to_csv(_ROOT/"results"/"classifier_stats.csv", index=False)

# ---- Fig 5 (3 panels: ROC, PR, importance)
base_rate = float(y.mean())
fig, (a1, aP, a2) = plt.subplots(1, 3, figsize=(17, 5))
for c, curves, auc, labtxt in [(FLOWBLUE, cn, auc_n, "Setting + Flow"), (FIRERED, cf, auc_f, "+ Fire Features")]:
    m, sd = curves.mean(0), curves.std(0)
    a1.plot(grid, m, color=c, lw=2, label=f"{labtxt}: AUC={auc:.2f}")
    a1.fill_between(grid, np.clip(m-sd,0,1), np.clip(m+sd,0,1), color=c, alpha=0.2)
a1.plot([0,1],[0,1],"k--",lw=1,label="Chance (AUC 0.5)"); a1.set_xlabel("False-Positive Rate"); a1.set_ylabel("True-Positive Rate")
a1.set_title("(a) Spike-Day ROC — Leave-Watersheds-Out\n(Band = CV-Fold Spread)"); a1.legend(loc="lower right")
# (b) precision-recall (base rate ~0.12 -> ROC overstates; PR is the honest view)
for c, oof, labtxt in [(FLOWBLUE, oof_n, "Setting + Flow"), (FIRERED, oof_f, "+ Fire Features")]:
    prec, rec, _ = precision_recall_curve(y, oof)
    m = rec >= 0.01  # crop the noisy sub-1%-recall tail for a clean curve
    aP.plot(rec[m], prec[m], color=c, lw=2, label=f"{labtxt}: AP={average_precision_score(y, oof):.2f}")
aP.axhline(base_rate, color="k", ls="--", lw=1, label=f"No Skill ({base_rate:.2f})")
aP.set_xlabel("Recall"); aP.set_ylabel("Precision"); aP.set_ylim(0, 1)
aP.set_title("(b) Spike-Day Precision–Recall"); aP.legend(loc="upper right")
from matplotlib.patches import Patch
clf = HGB().fit(sp[feats_all], y); s = sp.sample(min(4000, len(sp)), random_state=0)
pi = permutation_importance(clf, s[feats_all], s["spike"], n_repeats=5, random_state=0, scoring="roc_auc", n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=feats_all).sort_values().tail(12)
a2.barh([vcode(f) for f in imp.index], imp.values, color=[FIRERED if f in FIRE else FLOWBLUE for f in imp.index])
a2.set_xlabel("Permutation Importance (AUC Drop)"); a2.set_title("(c) Feature Importance for Spike Days")
a2.legend(handles=[Patch(color=FLOWBLUE, label="Watershed Setting & Flow"),
                   Patch(color=FIRERED, label="Fire Features")], loc="lower right", fontsize=9, framealpha=0.9)
fig.tight_layout(); fig.savefig(OUT/"fig5_roc_importance.png"); plt.close(fig); print("fig5 ok")
# Fig 6 is rendered by fix_fig6_v2.py (worked-example gage); not regenerated here.
