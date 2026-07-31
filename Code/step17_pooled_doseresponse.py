"""
STEP 17 of the redesign  (high-power dose-response for the episodic signal)
==========================================================================
Step 16 correlated 23 site-averages against severity -- too few points to detect
a dose-response. This step instead pools EVERY daily spike across the continuous-
turbidity sites (tens of thousands of days) and asks, with real statistical power:

  1. Is the post-fire "spike" rate higher for MORE-severely-burned fires?  (dose)
  2. Does the spike rate DECAY as the watershed recovers (days since fire)?  (the
     strongest mechanistic signature that fire -- not chance -- causes the spikes)

Method: for each site, fit the flow+weather baseline on its non-fire days, flag any
day whose residual exceeds the site's own 95th-percentile ("spike"). By construction
the baseline spike rate is 5%. Then pool all days and compute spike rates within
burn-severity bins and days-since-fire bins.

Input: observation_features_turbidity.csv.gz (already has value, drivers,
days_since_fire, post_fire, and the attributed fire's severity).
Outputs (results/): step17_pooled_doseresponse.csv,
  step17_spike_by_severity.png, step17_spike_by_recovery.png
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

DYNAMIC_FEATURES = [
    "discharge_cfs", "Q_ma3", "Q_ma7", "Q_anom", "log_Q",
    "ppt", "cum_ppt_1", "cum_ppt_3", "cum_ppt_7", "cum_ppt_14", "cum_ppt_30",
    "tmean", "tmean_ma3", "tmean_ma7", "tmax", "month", "doy_sin", "doy_cos",
]
RECOVER_DAYS = 730
MIN_BASE = 100
RF_PARAMS = dict(n_estimators=150, min_samples_leaf=5, max_features="sqrt",
                 random_state=42, n_jobs=-1)


def find_clean() -> Path:
    for c in [Path.cwd() / "data", Path.cwd(),
              _ROOT / "data", _ROOT,
              _ROOT / "data"]:
        if c and (c / "observation_features_turbidity.csv.gz").exists():
            return c
    raise SystemExit("Could not find observation_features_turbidity.csv.gz.")


CLEAN = find_clean()
OUT = (CLEAN.parent / "results") if CLEAN.name == "data" else CLEAN / "results"


def spike_flags(df, feats):
    """Per-day spike flag from the site's own flow/weather baseline (residual > p95)."""
    y = np.log1p(df["value"].clip(lower=0))
    is_base = (df["post_fire"] == 0) | (df["days_since_fire"] > RECOVER_DAYS)
    if is_base.sum() < MIN_BASE:
        return None
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("rf", RandomForestRegressor(**RF_PARAMS))])
    pipe.fit(df.loc[is_base, feats], y[is_base])
    resid = y - pipe.predict(df[feats])
    p95 = resid[is_base].quantile(0.95)
    out = df[["GAGE_ID", "days_since_fire", "post_fire",
              "pct_high", "pct_burned_any"]].copy()
    out["spike"] = (resid > p95).astype(int)
    out["is_base"] = is_base.values
    return out


def rate_table(sub, bincol, bins, labels):
    sub = sub.copy()
    sub["bin"] = pd.cut(sub[bincol], bins=bins, labels=labels, include_lowest=True)
    g = sub.groupby("bin", observed=True)["spike"].agg(["mean", "size"])
    g.columns = ["spike_rate", "n_days"]
    return g


def main():
    print("=" * 74)
    print("STEP 17: POOLED, HIGH-POWER POST-FIRE DOSE / RECOVERY TEST")
    print("=" * 74)
    df = pd.read_csv(CLEAN / "observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str})
    df = df[df["source"] == "continuous"].copy()
    df["days_since_fire"] = pd.to_numeric(df["days_since_fire"], errors="coerce")
    feats = [c for c in DYNAMIC_FEATURES if c in df.columns]

    parts = []
    for gid, g in df.groupby("GAGE_ID"):
        r = spike_flags(g.reset_index(drop=True), feats)
        if r is not None:
            parts.append(r)
    alld = pd.concat(parts, ignore_index=True)
    print(f"Pooled {len(alld):,} site-days across {alld['GAGE_ID'].nunique()} sites.")

    base = alld[alld["is_base"]]
    post = alld[(alld["post_fire"] == 1) & (alld["days_since_fire"].between(0, 365))]
    print(f"\nBaseline spike rate (non-fire days)     : {base['spike'].mean():.1%} "
          f"(n={len(base):,})  [5% by construction]")
    print(f"Post-fire spike rate (0-365 d)          : {post['spike'].mean():.1%} "
          f"(n={len(post):,})")

    # ---- dose: spike rate by burn severity of the attributed fire ---------
    print("\nDOSE -- post-fire spike rate by % of watershed burned:")
    dose = rate_table(post, "pct_burned_any", [-1e-9, 0.02, 0.10, 1.01],
                      ["<2%", "2-10%", ">10%"])
    print(dose.to_string())

    print("\nDOSE -- post-fire spike rate by % HIGH severity:")
    doseH = rate_table(post, "pct_high", [-1e-9, 0.01, 0.05, 1.01],
                       ["<1%", "1-5%", ">5%"])
    print(doseH.to_string())

    # ---- recovery: spike rate by time since fire --------------------------
    print("\nRECOVERY -- spike rate by days since fire:")
    rec = rate_table(alld[alld["days_since_fire"] >= 0], "days_since_fire",
                     [-1, 30, 90, 180, 365, 730, 1e9],
                     ["0-30", "31-90", "91-180", "181-365", "1-2yr", ">2yr"])
    print(rec.to_string())

    # chi-square: is spike independent of severity bin? (power check)
    try:
        from scipy.stats import chi2_contingency
        tab = pd.crosstab(pd.cut(post["pct_burned_any"], [-1e-9, 0.02, 0.10, 1.01]),
                          post["spike"])
        chi2, p, _, _ = chi2_contingency(tab)
        print(f"\nChi-square (spike vs burn-severity bin): p = {p:.3g}  (n={len(post):,})")
    except Exception:
        p = None

    OUT.mkdir(parents=True, exist_ok=True)
    dose.assign(kind="pct_burned").to_csv(_ROOT / "results" / "step17_pooled_doseresponse.csv")

    # plots
    plt.figure(figsize=(5.5, 4))
    dose["spike_rate"].mul(100).plot(kind="bar", color="#c0392b")
    plt.axhline(5, color="k", ls="--", lw=1, label="baseline 5%")
    plt.ylabel("post-fire spike rate (%)"); plt.xlabel("% of watershed burned")
    plt.title("Post-fire turbidity-spike rate vs burn extent")
    plt.legend(); plt.tight_layout(); plt.xticks(rotation=0)
    plt.savefig(_ROOT / "figures" / "diagnostics" / "step17_spike_by_severity.png", dpi=140); plt.close()

    plt.figure(figsize=(6, 4))
    rec["spike_rate"].mul(100).plot(kind="bar", color="#2c7fb8")
    plt.axhline(5, color="k", ls="--", lw=1, label="baseline 5%")
    plt.ylabel("spike rate (%)"); plt.xlabel("days since fire")
    plt.title("Turbidity-spike rate through post-fire recovery")
    plt.legend(); plt.tight_layout(); plt.xticks(rotation=0)
    plt.savefig(_ROOT / "figures" / "diagnostics" / "step17_spike_by_recovery.png", dpi=140); plt.close()

    print("\nSaved -> step17_pooled_doseresponse.csv, step17_spike_by_severity.png, "
          "step17_spike_by_recovery.png")
    print("Read: does spike rate RISE with burn extent, and DECAY with days since")
    print("fire back toward 5%? Both together = a mechanistically real fire effect.")
    print("=" * 74)


if __name__ == "__main__":
    main()
