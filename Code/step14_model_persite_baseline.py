"""
STEP 14 of the redesign  (Phase 3: isolate the fire effect)
===========================================================
MODEL A -- per-site BASELINE-RESIDUAL (the paper's approach), which directly
tests: after controlling for flow + weather, is turbidity / DOC ELEVATED in the
period right after a fire?

Why this exists
---------------
Model B (Step 15) predicts the turbidity LEVEL well, but its skill comes from
static watershed setting -- the fire features rank low, because between-watershed
baseline differences dominate. Model A removes that baseline: for each well-
monitored site it learns "expected turbidity given flow + weather + season" from
the site's NON-fire ("baseline") days, then predicts the fresh post-fire days.
The residual (observed - expected) IS the fire-attributable effect.

  * baseline days = never-burned-yet rows OR rows > 2 years since the last fire
    (i.e., recovered / normal conditions).
  * response days = 0-365 days after a fire (acute post-fire window); 0-90 too.

For each site we report the baseline model fit and the post-fire residual as an
approximate multiplicative effect (exp of the mean log1p residual). A site with
effect_ratio_1yr = 1.8 means turbidity ran ~80% above the flow/weather baseline
in the year after fire.

Uses the DENSE data only: continuous turbidity sites and continuous fDOM sites
(grab samples are too sparse for a per-site time-series baseline).

Outputs (results/): modelA_persite_{turbidity,fdom}.csv, modelA_effect_summary.png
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
from sklearn.metrics import r2_score

# ============================================================================
# CONFIG
# ============================================================================
# Time-varying drivers ONLY (static traits are constant within a site -> useless
# and would let the model "cheat"; fire features are EXCLUDED so the baseline is
# a pure flow/weather expectation and the fire shows up as the residual).
DYNAMIC_FEATURES = [
    "discharge_cfs", "Q_ma3", "Q_ma7", "Q_anom", "log_Q",
    "ppt", "cum_ppt_1", "cum_ppt_3", "cum_ppt_7", "cum_ppt_14", "cum_ppt_30",
    "tmean", "tmean_ma3", "tmean_ma7", "tmax",
    "month", "doy_sin", "doy_cos",
]
RECOVER_DAYS = 730     # > this many days since fire counts as "baseline/recovered"
RESP_1YR     = 365
RESP_90      = 90
MIN_BASE     = 100     # need this many baseline days to learn the expectation
MIN_RESP     = 20      # need this many acute post-fire days to measure an effect
RF_PARAMS = dict(n_estimators=200, min_samples_leaf=5, max_features="sqrt",
                 random_state=42, n_jobs=-1)

SOURCES = {"turbidity": ("observation_features_turbidity.csv.gz", "continuous"),
           "fdom":      ("observation_features_fdom.csv.gz", None)}


def find_clean() -> Path:
    for c in [_ROOT / "data",
              _ROOT,
              (Path(__file__).resolve().parents[1] / "data"
               if "__file__" in globals() else None),
              Path.cwd() / "data", Path.cwd(),
              _ROOT / "data"]:
        if c and (c / "observation_features_turbidity.csv.gz").exists():
            return c
    raise SystemExit("Could not find observation_features_turbidity.csv.gz.")


CLEAN   = find_clean()
OUT_DIR = (CLEAN.parent / "results") if CLEAN.name == "data" else CLEAN / "results"


def per_site_effect(g: pd.DataFrame, feats: list) -> dict:
    """Fit baseline on non-fire days, measure post-fire residual. None if too sparse."""
    dsf = g["days_since_fire"]
    is_base = (g["post_fire"] == 0) | (dsf > RECOVER_DAYS)
    is_1yr  = (dsf >= 0) & (dsf <= RESP_1YR)
    is_90   = (dsf >= 0) & (dsf <= RESP_90)
    base, r1, r90 = g[is_base], g[is_1yr], g[is_90]
    if len(base) < MIN_BASE or len(r1) < MIN_RESP:
        return None

    y = np.log1p(g["value"].clip(lower=0))
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("rf", RandomForestRegressor(**RF_PARAMS))])
    pipe.fit(base[feats], y[is_base])
    pred = pd.Series(pipe.predict(g[feats]), index=g.index)
    resid = y - pred

    # EPISODIC test: post-fire turbidity spikes are a few storm days, so the
    # median washes them out. Compare the TAILS instead -- how often do post-fire
    # days exceed the site's OWN normal 95th-percentile residual (null freq = 5%),
    # and how big is the post-fire 95th-percentile residual?
    p95_base = float(resid[is_base].quantile(0.95))
    r1 = resid[is_1yr]
    return {
        "n_base": int(is_base.sum()),
        "n_resp_1yr": int(is_1yr.sum()),
        "n_resp_90": int(is_90.sum()),
        "baseline_fit_R2": r2_score(y[is_base], pred[is_base]),  # in-sample
        # central-tendency effect (what we had)
        "effect_ratio_1yr": float(np.exp(r1.median())),
        "effect_ratio_90": float(np.exp(resid[is_90].median())) if is_90.sum() else np.nan,
        # episodic / tail effect (new)
        "exceed_freq_1yr": float((r1 > p95_base).mean()),   # >0.05 => extra spikes
        "peak_effect_1yr": float(np.exp(r1.quantile(0.95))),
        "max_effect_1yr":  float(np.exp(r1.max())),
    }


def run_source(name, fname, source):
    print("\n" + "=" * 74)
    print(f"MODEL A (per-site baseline-residual): {name}")
    print("=" * 74)
    df = pd.read_csv(CLEAN / fname, dtype={"GAGE_ID": str})
    if source:
        df = df[df["source"] == source]
    feats = [c for c in DYNAMIC_FEATURES if c in df.columns]
    df["days_since_fire"] = pd.to_numeric(df["days_since_fire"], errors="coerce")

    rows = []
    for gid, g in df.groupby("GAGE_ID"):
        r = per_site_effect(g.reset_index(drop=True), feats)
        if r:
            r["GAGE_ID"] = gid
            rows.append(r)
    if not rows:
        print("  no site had enough baseline + post-fire data.")
        return None

    res = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / f"modelA_persite_{name}.csv", index=False)

    print(f"usable sites                     : {len(res)}")
    print(f"median baseline-fit R2 (in-sample): {res['baseline_fit_R2'].median():.3f}")
    print("\n-- CENTRAL effect (median day) --")
    print(f"effect_ratio_1yr median          : {res['effect_ratio_1yr'].median():.2f}  "
          f"({(res['effect_ratio_1yr']>1).mean():.0%} of sites >1x)")
    print("\n-- EPISODIC effect (the spike test) --")
    print(f"median post-fire exceedance freq : {res['exceed_freq_1yr'].median():.1%}  "
          f"(null = 5%; >5% => extra spike days)")
    print(f"sites with >10% exceedance       : {(res['exceed_freq_1yr']>0.10).mean():.0%}")
    print(f"peak_effect_1yr (95th pct) median: {res['peak_effect_1yr'].median():.2f}  "
          f"(turbidity on the worst post-fire days vs baseline)")
    print(f"max_effect_1yr median            : {res['max_effect_1yr'].median():.2f}")
    print("  (effect_ratio = observed / flow-weather-expected; >1 = fire elevated it)")
    return res


def main():
    print("=" * 74)
    print("STEP 14: PER-SITE BASELINE-RESIDUAL (fire-effect isolation)")
    print("=" * 74)
    print(f"Clean dir: {CLEAN}\nOutputs  : {OUT_DIR}")

    results = {}
    for name, (fname, source) in SOURCES.items():
        if (CLEAN / fname).exists():
            r = run_source(name, fname, source)
            if r is not None:
                results[name] = r

    # summary figure: distribution of per-site 1-yr effect ratios
    if results:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(6, 4))
        data = [results[k]["effect_ratio_1yr"].values for k in results]
        try:
            plt.boxplot(data, tick_labels=list(results.keys()), showmeans=True)
        except TypeError:                       # matplotlib < 3.9
            plt.boxplot(data, labels=list(results.keys()), showmeans=True)
        plt.axhline(1.0, color="r", ls="--", lw=1, label="no effect (1x)")
        plt.yscale("log"); plt.ylabel("post-fire effect ratio (1 yr)")
        plt.title("Model A: per-site fire effect (obs / flow-weather baseline)")
        plt.legend(); plt.tight_layout()
        plt.savefig(_ROOT / "figures" / "diagnostics" / "modelA_effect_summary.png", dpi=140); plt.close()
        print(f"\nSaved summary -> modelA_effect_summary.png")

    print("\n" + "=" * 74)
    print("STEP 14 DONE. This is the direct test of whether fire elevates")
    print("turbidity/DOC beyond what flow + weather explain.")
    print("=" * 74)


if __name__ == "__main__":
    main()
