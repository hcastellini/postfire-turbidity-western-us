"""Fig 6 v2 — zoomed 'predictions vs real events' around one well-chosen fire.
Real fire dates from fire_watershed_events (not back-computed). Saves an
intermediate CSV so plot tweaks don't require recompute."""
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

plt.rcParams.update({"savefig.dpi": 200, "font.size": 11})
BASE = _ROOT; CLEAN, OUT = BASE/"data", BASE/"figures"/"paper"
PRED = _ROOT/"results"/"spike_predictions.csv"
DYNAMIC = ["discharge_cfs","Q_ma3","Q_ma7","Q_anom","log_Q","ppt","cum_ppt_1","cum_ppt_3","cum_ppt_7",
           "cum_ppt_14","cum_ppt_30","tmean","tmean_ma3","tmean_ma7","tmax","month","doy_sin","doy_cos"]
FIRE = ["days_since_fire","post_fire","burnbndac_acres","pct_unburned_low","pct_low","pct_moderate",
        "pct_high","pct_incr_green","pct_burned_any","sev_mean_burned"]
FIRERED, FLOWBLUE = "#c0392b", "#2c7fb8"

if PRED.exists():
    sp = pd.read_csv(PRED, dtype={"GAGE_ID": str}); sp["date"] = pd.to_datetime(sp["date"])
    print("loaded cached spike_predictions.csv")
else:
    df = pd.read_csv(CLEAN/"observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str})
    df["days_since_fire"] = pd.to_numeric(df["days_since_fire"], errors="coerce")
    sp0 = df[df["source"] == "continuous"].copy()
    feats = [c for c in DYNAMIC if c in sp0.columns]; parts = []
    for gid, g in sp0.groupby("GAGE_ID"):
        g = g.reset_index(drop=True); base = (g["post_fire"] == 0) | (g["days_since_fire"] > 730)
        if base.sum() < 100: continue
        y = np.log1p(g["value"].clip(lower=0))
        p = Pipeline([("i", SimpleImputer(strategy="median")),
                      ("rf", RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1))])
        p.fit(g.loc[base, feats], y[base]); r = y - p.predict(g[feats])
        g["spike"] = (r > r[base].quantile(0.95)).astype(int); parts.append(g)
    sp = pd.concat(parts, ignore_index=True)
    fa = [c for c in sp.columns if c not in {"GAGE_ID","site_id","date","value","source","fire_year","fire_ig_date","spike"}
          and pd.api.types.is_numeric_dtype(sp[c])]
    yv, gr = sp["spike"].values, sp["GAGE_ID"].values; oof = np.full(len(sp), np.nan)
    for tr, te in GroupKFold(5).split(sp[fa], yv, gr):
        clf = HistGradientBoostingClassifier(random_state=42, max_iter=300, learning_rate=0.06).fit(sp[fa].iloc[tr], yv[tr])
        oof[te] = clf.predict_proba(sp[fa].iloc[te])[:, 1]
    sp["proba"] = oof; sp["date"] = pd.to_datetime(sp["date"])
    sp[["GAGE_ID","date","value","spike","days_since_fire","post_fire","proba"]].to_csv(PRED, index=False)
    print(f"computed + cached {len(sp):,} rows")

# real fire dates
ev = pd.read_csv(CLEAN/"fire_watershed_events.csv", dtype={"GAGE_ID": str})
ev["ig_date"] = pd.to_datetime(ev["ig_date"], errors="coerce")

# choose the (gage, fire) with the largest INCREASE in spike rate pre->post
# (a quiet-then-spiky contrast), requiring a real pre-fire baseline to be visible.
best = None
for gid, g in sp.groupby("GAGE_ID"):
    g = g.sort_values("date")
    for ig in ev[ev["GAGE_ID"] == gid]["ig_date"].dropna().unique():
        ig = pd.Timestamp(ig)
        pre = g[(g["date"] >= ig - pd.Timedelta(days=365)) & (g["date"] < ig)]
        post = g[(g["date"] >= ig) & (g["date"] <= ig + pd.Timedelta(days=365))]
        if len(pre) >= 150 and len(post) >= 60 and pre["spike"].mean() < 0.10:
            contrast = post["spike"].mean() - pre["spike"].mean()
            if best is None or contrast > best[0]:
                best = (contrast, gid, ig)
score, gid, ig = best
print(f"selected gage {gid}, fire {ig.date()}: pre->post spike-rate rise = {score:.0%}")
g = sp[sp["GAGE_ID"] == gid].sort_values("date")
w = g[(g["date"] >= ig - pd.Timedelta(days=365)) & (g["date"] <= ig + pd.Timedelta(days=730))]
d = w["date"].to_numpy(); v = w["value"].to_numpy()+1; pr = w["proba"].to_numpy(); sk = w["spike"].to_numpy()==1

fig, ax = plt.subplots(figsize=(10, 4.6))
ax.semilogy(d, v, color="0.55", lw=0.8, label="Observed Turbidity")
ax.scatter(d[sk], v[sk], s=20, color=FIRERED, zorder=3, label="Observed Spike Day")
ax2 = ax.twinx()
ax2.plot(d, pr, color=FLOWBLUE, lw=1.3, alpha=0.85, label="Predicted Spike Prob. (Out-of-Fold)")
ax2.set_ylabel("Predicted Spike Probability", color=FLOWBLUE); ax2.set_ylim(0, 1); ax2.tick_params(axis="y", colors=FLOWBLUE)
ax.axvline(ig, color="green", ls="--", lw=1.6, label="Fire Ignition")
ax.set_ylabel("Turbidity + 1 (FNU)"); ax.set_xlabel("Date")
ax.set_title(f"Predictions vs. Real Events — Gage {gid}, {ig.date()} Fire")
h1,l1 = ax.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, loc="upper left", framealpha=0.9, fontsize=8)
fig.tight_layout(); fig.savefig(BASE/"figures"/"diagnostics"/"fig6_prediction_vs_events.png"); plt.close(fig)
print(f"fig6 ok -> gage {gid}, fire {ig.date()}, {score} post-fire spike days")
