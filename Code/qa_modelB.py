"""QA 1.1 / 1.4 / 2.6 — Model B sensitivity, all written to results/QA only.
Replicates step15 (400-row cap, log1p, RF 200 trees, GroupKFold 5) and runs:
  full (group=GAGE_ID)            <- reproduce headline
  no-fire (group=GAGE_ID)         <- with/without-fire contrast (1.4)
  flow-only (group=GAGE_ID)       <- naive reference (2.6)
  site-median oracle              <- between-site ceiling (2.6 context)
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict

BASE = _ROOT
CLEAN, QA = BASE/"data", BASE/"results"/"QA"
RF = dict(n_estimators=200, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1)
DROP = {"GAGE_ID", "site_id", "date", "value", "fire_year", "fire_ig_date", "source"}
FIRE = ["days_since_fire", "post_fire", "burnbndac_acres", "pct_unburned_low", "pct_low",
        "pct_moderate", "pct_high", "pct_incr_green", "pct_burned_any", "sev_mean_burned"]
FLOW = ["discharge_cfs", "Q_ma3", "Q_ma7", "Q_anom", "log_Q"]


def r2log_spear(y, p):
    ly, lp = np.log1p(y), np.log1p(np.clip(p, 0, None))
    r2 = 1 - np.sum((ly-lp)**2)/np.sum((ly-ly.mean())**2)
    return r2, float(pd.Series(y).corr(pd.Series(p), method="spearman"))


def run(name):
    df = pd.read_csv(CLEAN/f"observation_features_{name}.csv.gz", dtype={"GAGE_ID": str, "site_id": str})
    df["is_continuous"] = (df["source"] == "continuous").astype(int)
    df = df.sample(frac=1, random_state=0).groupby("GAGE_ID", sort=False).head(400).reset_index(drop=True)
    allfeat = [c for c in df.columns if c not in DROP and c not in ("is_continuous_x",)
               and pd.api.types.is_numeric_dtype(df[c])]
    y = df["value"].astype(float)
    out = []

    def cv(feats, group):
        g = df[group]
        pipe = Pipeline([("i", SimpleImputer(strategy="median")), ("rf", RandomForestRegressor(**RF))])
        oof = cross_val_predict(pipe, df[feats], np.log1p(y), groups=g,
                                cv=GroupKFold(min(5, g.nunique())), n_jobs=1)
        return r2log_spear(y.values, np.expm1(oof))

    for label, feats, grp in [
        ("full (group=GAGE_ID)", allfeat, "GAGE_ID"),
        ("no-fire (group=GAGE_ID)", [f for f in allfeat if f not in FIRE], "GAGE_ID"),
        ("flow-only (group=GAGE_ID)", [f for f in FLOW if f in allfeat], "GAGE_ID"),
    ]:
        r2, sp = cv(feats, grp)
        out.append((name, label, r2, sp))
        print(f"[{name}] {label:32s} R2(log)={r2:.3f}  Spearman={sp:.3f}", flush=True)

    # site-median oracle (uses each site's own median -> between-site ceiling)
    med = df.groupby("GAGE_ID")["value"].transform("median")
    r2o, spo = r2log_spear(y.values, med.values)
    out.append((name, "site-median oracle (ceiling)", r2o, spo))
    print(f"[{name}] {'site-median oracle (ceiling)':32s} R2(log)={r2o:.3f}  Spearman={spo:.3f}", flush=True)
    return out


rows = []
for name in ["turbidity", "doc"]:
    rows += run(name)
pd.DataFrame(rows, columns=["target", "variant", "R2_log", "Spearman"]).to_csv(QA/"modelB_sensitivity.csv", index=False)
print("wrote modelB_sensitivity.csv")
