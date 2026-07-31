"""Regenerate Model B out-of-fold predictions LOCALLY with one consistent pipeline
(mirrors step15 / qa_modelB: 400-row cap, RF 200 trees, GroupKFold(5), log1p) so
the headline R² and the with/without-fire sensitivity come from the SAME run.
Overwrites results/modelB_oof_{turbidity,doc}.csv -> fig2 + Table 3 recompute from it.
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
CLEAN, OUT = BASE/"data", BASE/"results"
RF = dict(n_estimators=200, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1)
DROP = {"GAGE_ID", "site_id", "date", "value", "fire_year", "fire_ig_date", "source"}

for name in ["turbidity", "doc"]:
    df = pd.read_csv(CLEAN/f"observation_features_{name}.csv.gz", dtype={"GAGE_ID": str, "site_id": str})
    df["is_continuous"] = (df["source"] == "continuous").astype(int)
    df = df.sample(frac=1, random_state=0).groupby("GAGE_ID", sort=False).head(400).reset_index(drop=True)
    feats = [c for c in df.columns if c not in DROP and pd.api.types.is_numeric_dtype(df[c])]
    y = df["value"].astype(float)
    pipe = Pipeline([("i", SimpleImputer(strategy="median")), ("rf", RandomForestRegressor(**RF))])
    oof = cross_val_predict(pipe, df[feats], np.log1p(y), groups=df["GAGE_ID"], cv=GroupKFold(5), n_jobs=1)
    pred = np.clip(np.expm1(oof), 0, None)
    out = df[["GAGE_ID", "site_id", "date", "value"]].copy(); out["predicted"] = pred
    out.to_csv(OUT/f"modelB_oof_{name}.csv", index=False)
    ly, lp = np.log1p(y.values), np.log1p(pred)
    r2 = 1 - np.sum((ly-lp)**2)/np.sum((ly-ly.mean())**2)
    sr = pd.Series(y.values).corr(pd.Series(pred), method="spearman")
    print(f"{name}: R2(log)={r2:.3f} Spearman={sr:.3f} n={len(df)}", flush=True)
print("rewrote modelB_oof_turbidity.csv + modelB_oof_doc.csv")
