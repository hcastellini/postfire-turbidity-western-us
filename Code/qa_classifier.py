"""QA classifier sensitivity -> results/QA only.
 2.1 PR-AUC alongside ROC-AUC (setting+flow vs +fire)
 2.4 days_since_fire shuffle test (permute fire dates across gages -> does the lift survive?)
Uses RandomForest (fast, parallel) for the RELATIVE comparisons; absolute AUCs differ from
the paper's HistGradientBoosting (ROC 0.57/0.71, PR 0.159/0.250 in classifier_stats.csv /
step19_metrics.txt) but the lift / nested / shuffle contrasts are what these checks need.
Spike labels merged from cached spike_predictions.csv (paper's definition).
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = _ROOT
CLEAN, QA = BASE/"data", BASE/"results"/"QA"
FIRE = ["days_since_fire", "post_fire", "burnbndac_acres", "pct_unburned_low", "pct_low",
        "pct_moderate", "pct_high", "pct_incr_green", "pct_burned_any", "sev_mean_burned"]
def RF(): return Pipeline([("i", SimpleImputer(strategy="median")),
                           ("c", RandomForestClassifier(n_estimators=250, min_samples_leaf=5,
                                 max_features="sqrt", random_state=42, n_jobs=-1))])

df = pd.read_csv(CLEAN/"observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str})
df["days_since_fire"] = pd.to_numeric(df["days_since_fire"], errors="coerce")
df["date"] = pd.to_datetime(df["date"])
df = df[df["source"] == "continuous"].copy()
sp = pd.read_csv(QA.parent/"spike_predictions.csv", dtype={"GAGE_ID": str})
sp["date"] = pd.to_datetime(sp["date"])
df = df.merge(sp[["GAGE_ID", "date", "spike"]], on=["GAGE_ID", "date"], how="inner")
print(f"{len(df):,} rows, {df.GAGE_ID.nunique()} gages, spike rate {df.spike.mean():.3f}")

feats_all = [c for c in df.columns if c not in
             {"GAGE_ID", "site_id", "date", "value", "source", "fire_year", "fire_ig_date",
              "spike"} and pd.api.types.is_numeric_dtype(df[c])]
feats_no = [c for c in feats_all if c not in FIRE]
y = df["spike"].values


def oof(feats, group):
    g = df[group].values; o = np.full(len(df), np.nan)
    for tr, te in GroupKFold(min(5, len(np.unique(g)))).split(df[feats], y, g):
        o[te] = RF().fit(df[feats].iloc[tr], y[tr]).predict_proba(df[feats].iloc[te])[:, 1]
    return roc_auc_score(y, o), average_precision_score(y, o)


print("\n=== 2.1 ROC-AUC + PR-AUC  [RandomForest; paper HGB ref: ROC 0.57/0.71, PR 0.159/0.250] ===")
res = {}
for grp in ["GAGE_ID"]:
    rn, pn = oof(feats_no, grp); rf, pf = oof(feats_all, grp)
    res[grp] = (rn, pn, rf, pf)
    print(f"[group={grp:13s}] setting+flow ROC={rn:.3f} PR={pn:.3f} | +fire ROC={rf:.3f} PR={pf:.3f} "
          f"| lift ROC=+{rf-rn:.3f} PR=+{pf-pn:.3f}", flush=True)

# ---- 2.4 shuffle: permute ignition dates across gages (single split) ----
ev = pd.read_csv(CLEAN/"fire_watershed_events.csv", dtype={"GAGE_ID": str})
ev["ig_date"] = pd.to_datetime(ev["ig_date"], errors="coerce")
ig = ev.groupby("GAGE_ID")["ig_date"].min()
tr, te = next(GroupKFold(5).split(df[feats_all], y, df["GAGE_ID"].values))
def sauc(frame): return roc_auc_score(y[te], RF().fit(frame[feats_all].iloc[tr], y[tr]).predict_proba(frame[feats_all].iloc[te])[:, 1])
real_rf = sauc(df)
real_rn = roc_auc_score(y[te], RF().fit(df[feats_no].iloc[tr], y[tr]).predict_proba(df[feats_no].iloc[te])[:, 1])
gages = df.GAGE_ID.unique(); rng = np.random.default_rng(0); nulls = []
for i in range(8):
    perm = dict(zip(gages, rng.permutation([ig.get(g, pd.NaT) for g in gages])))
    ds = (df["date"] - df["GAGE_ID"].map(perm)).dt.days
    d2 = df.copy(); d2["days_since_fire"] = ds; d2["post_fire"] = ((ds >= 0) & (ds <= 730)).astype(int)
    nulls.append(sauc(d2)); print(f"  shuffle {i+1}: AUC={nulls[-1]:.3f}", flush=True)
nulls = np.array(nulls)
print(f"\n=== 2.4 days_since_fire shuffle (single split) ===")
print(f"real +fire AUC={real_rf:.3f}  no-fire AUC={real_rn:.3f}  shuffled mean={nulls.mean():.3f} max={nulls.max():.3f}")
print(f"-> real lift +{real_rf-real_rn:.3f} vs shuffled lift +{nulls.mean()-real_rn:.3f}")
pd.DataFrame({"shuffle_auc": nulls}).to_csv(QA/"shuffle_null.csv", index=False)
pd.DataFrame([(k,)+v for k, v in res.items()], columns=["group", "roc_no", "pr_no", "roc_fire", "pr_fire"]).to_csv(QA/"classifier_qa.csv", index=False)
print("wrote classifier_qa.csv, shuffle_null.csv")
