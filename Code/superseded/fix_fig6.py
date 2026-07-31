"""Render Fig 6 (predictions vs real events) standalone, numpy-array-safe."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold

plt.rcParams.update({"savefig.dpi": 200, "font.size": 11})
BASE = _ROOT
CLEAN, OUT = BASE/"data", BASE/"figures"/"paper"
DYNAMIC = ["discharge_cfs","Q_ma3","Q_ma7","Q_anom","log_Q","ppt","cum_ppt_1","cum_ppt_3",
           "cum_ppt_7","cum_ppt_14","cum_ppt_30","tmean","tmean_ma3","tmean_ma7","tmax",
           "month","doy_sin","doy_cos"]
FIRE = ["days_since_fire","post_fire","burnbndac_acres","pct_unburned_low","pct_low",
        "pct_moderate","pct_high","pct_incr_green","pct_burned_any","sev_mean_burned"]
FIRERED, FLOWBLUE = "#c0392b", "#2c7fb8"

df = pd.read_csv(CLEAN/"observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str})
df["days_since_fire"] = pd.to_numeric(df["days_since_fire"], errors="coerce")
sp = df[df["source"] == "continuous"].copy()

# per-site baseline -> spike flag
feats = [c for c in DYNAMIC if c in sp.columns]
parts = []
for gid, g in sp.groupby("GAGE_ID"):
    g = g.reset_index(drop=True)
    base = (g["post_fire"] == 0) | (g["days_since_fire"] > 730)
    if base.sum() < 100: continue
    y = np.log1p(g["value"].clip(lower=0))
    p = Pipeline([("i", SimpleImputer(strategy="median")),
                  ("rf", RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                               max_features="sqrt", random_state=42, n_jobs=-1))])
    p.fit(g.loc[base, feats], y[base])
    g["spike"] = (y - p.predict(g[feats]) >
                  (y - p.predict(g[feats]))[base].quantile(0.95)).astype(int)
    parts.append(g)
sp = pd.concat(parts, ignore_index=True)
print(f"{len(sp):,} site-days, {sp['GAGE_ID'].nunique()} sites")

# +fire classifier, leave-watersheds-out OOF probabilities
feats_all = [c for c in sp.columns if c not in
             {"GAGE_ID","site_id","date","value","source","fire_year","fire_ig_date","spike"}
             and pd.api.types.is_numeric_dtype(sp[c])]
y, groups = sp["spike"].values, sp["GAGE_ID"].values
oof = np.full(len(sp), np.nan)
for tr, te in GroupKFold(5).split(sp[feats_all], y, groups):
    clf = Pipeline([("i", SimpleImputer(strategy="median")),
                    ("c", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                          max_features="sqrt", random_state=42, n_jobs=-1))])
    clf.fit(sp[feats_all].iloc[tr], y[tr])
    oof[te] = clf.predict_proba(sp[feats_all].iloc[te])[:, 1]
sp["proba"] = oof
sp["date"] = pd.to_datetime(sp["date"])

# pick the site with the most post-fire spike days
cand = sp[(sp["days_since_fire"] >= 0) & (sp["days_since_fire"] <= 365)]
gid = cand.groupby("GAGE_ID")["spike"].sum().idxmax()
g = sp[sp["GAGE_ID"] == gid].sort_values("date")
dates = g["date"].to_numpy(); val = g["value"].to_numpy() + 1
proba = g["proba"].to_numpy(); spk = g["spike"].to_numpy() == 1
gp = g[g["days_since_fire"] >= 0].copy()
gp["fdate"] = gp["date"] - pd.to_timedelta(gp["days_since_fire"], unit="D")
fires = pd.to_datetime(pd.Series(gp["fdate"]).dt.normalize().unique())

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.semilogy(dates, val, color="0.5", lw=0.7, label="observed turbidity")
ax.scatter(dates[spk], val[spk], s=14, color=FIRERED, zorder=3, label="observed spike day")
ax2 = ax.twinx()
ax2.plot(dates, proba, color=FLOWBLUE, lw=1.1, alpha=0.85, label="predicted spike prob. (out-of-fold)")
ax2.set_ylabel("predicted spike probability", color=FLOWBLUE); ax2.set_ylim(0, 1)
for i, fd in enumerate(fires):
    ax.axvline(fd, color="green", ls="--", lw=1.3, label="fire date" if i == 0 else None)
ax.set_ylabel("turbidity + 1 (FNU)"); ax.set_xlabel("date")
ax.set_title(f"Predictions vs. real events — gage {gid}")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.9, fontsize=8)
fig.tight_layout(); fig.savefig(OUT/"fig6_prediction_vs_events.png"); plt.close(fig)
print(f"fig6 ok (gage {gid})")
