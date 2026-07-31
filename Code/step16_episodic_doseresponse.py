"""
STEP 16 of the redesign  (characterize the EPISODIC post-fire turbidity signal)
==============================================================================
Model A (Step 14) showed the post-fire turbidity signal is EPISODIC: extreme
turbidity days become ~2-3x more frequent and larger after fire (median
exceedance 13.4% vs a 5% null; peak day 2.4x baseline), even though the median
day is unchanged. This step asks the mechanistic + predictive question:

    Does the spike response scale with BURN SEVERITY and watershed traits?

For each of the ~23 continuous-turbidity sites it joins the per-site episodic
metrics (from modelA_persite_turbidity.csv) to that site's worst burn (from
burn_severity.csv) and static watershed traits (GAGES-II), then reports Spearman
correlations and the key scatter (post-fire spike frequency vs % high severity).

Runs LOCALLY (pandas + matplotlib only). Download the UPDATED
modelA_persite_turbidity.csv (the episodic re-run) into results/ first.

Outputs (results/): step16_episodic_doseresponse.csv,
  step16_exceedance_vs_severity.png, step16_correlations.png
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_base_dir() -> Path:
    for c in [Path.cwd(), Path.cwd().parent,
              _ROOT,
              _ROOT, _ROOT]:
        if c and (c / "data").is_dir():
            return c
    raise SystemExit("Could not find project root containing 'Clean Data'.")


BASE = find_base_dir()
CLEAN = BASE / "data"
GCSV = CLEAN / "gagesii"
OUT = BASE / "results"

EPISODIC_COLS = ["exceed_freq_1yr", "peak_effect_1yr", "max_effect_1yr"]
PREDICTORS = ["pct_high_pct", "pct_burned_pct", "sev_mean_burned",
              "SLOPE_PCT", "KFACT_UP", "ELEV_MEAN_M_BASIN", "DRAIN_SQKM"]


def find_modelA() -> Path:
    hits = list(OUT.rglob("modelA_persite_turbidity.csv"))
    if not hits:
        raise SystemExit(f"Put the updated modelA_persite_turbidity.csv under {OUT}")
    return max(hits, key=lambda p: p.stat().st_mtime)


def gcol(fname, cols):
    df = pd.read_csv(GCSV / fname, dtype={"STAID": str}, encoding="latin-1",
                     usecols=["STAID"] + cols)
    df["STAID"] = df["STAID"].str.strip()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.rename(columns={"STAID": "GAGE_ID"})


def main():
    print("=" * 74)
    print("STEP 16: DOES THE EPISODIC POST-FIRE SPIKE SCALE WITH SEVERITY?")
    print("=" * 74)
    ma_path = find_modelA()
    ma = pd.read_csv(ma_path, dtype={"GAGE_ID": str})
    print(f"Model A per-site file: {ma_path}")
    if "exceed_freq_1yr" not in ma.columns:
        raise SystemExit("This modelA CSV is the OLD (median-only) version -- "
                         "download the episodic re-run's file into results/.")

    # worst burn each site experienced
    sev = pd.read_csv(CLEAN / "burn_severity.csv", dtype={"GAGE_ID": str})
    dose = sev.groupby("GAGE_ID").agg(
        pct_high_pct=("pct_high", lambda s: s.max() * 100),
        pct_burned_pct=("pct_burned_any", lambda s: s.max() * 100),
        sev_mean_burned=("sev_mean_burned", "max"),
    ).reset_index()

    traits = (gcol("conterm_basinid.txt", ["DRAIN_SQKM"])
              .merge(gcol("conterm_topo.txt", ["SLOPE_PCT", "ELEV_MEAN_M_BASIN"]), on="GAGE_ID")
              .merge(gcol("conterm_soils.txt", ["KFACT_UP"]), on="GAGE_ID"))

    d = ma.merge(dose, on="GAGE_ID", how="left").merge(traits, on="GAGE_ID", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(_ROOT / "results" / "step16_episodic_doseresponse.csv", index=False)
    print(f"Joined {len(d)} sites.\n")

    # ---- Spearman correlations: episodic response vs predictors ------------
    print("Spearman correlations (episodic response vs predictor):")
    print(f"{'predictor':<20}" + "".join(f"{c:>18}" for c in EPISODIC_COLS))
    corr_tab = {}
    for p in PREDICTORS:
        if p not in d.columns:
            continue
        row = []
        for c in EPISODIC_COLS:
            r = d[[p, c]].dropna()
            rho = r[p].corr(r[c], method="spearman") if len(r) > 3 else np.nan
            row.append(rho)
        corr_tab[p] = row
        print(f"{p:<20}" + "".join(f"{v:>18.3f}" for v in row))

    # ---- key scatter: spike frequency vs % high severity ------------------
    sub = d[["pct_high_pct", "exceed_freq_1yr"]].dropna()
    plt.figure(figsize=(6, 5))
    plt.scatter(sub["pct_high_pct"], sub["exceed_freq_1yr"] * 100,
                s=40, edgecolor="k", linewidth=0.4)
    plt.axhline(5, color="r", ls="--", lw=1, label="null (5%)")
    if len(sub) > 3:
        rho = sub["pct_high_pct"].corr(sub["exceed_freq_1yr"], method="spearman")
        plt.title(f"Post-fire turbidity-spike frequency vs burn severity "
                  f"(Spearman={rho:.2f})")
    plt.xlabel("% of watershed burned at HIGH severity")
    plt.ylabel("post-fire exceedance frequency (%)")
    plt.legend(); plt.tight_layout()
    plt.savefig(_ROOT / "figures" / "diagnostics" / "step16_exceedance_vs_severity.png", dpi=140)
    plt.close()

    # ---- correlation bar chart --------------------------------------------
    ct = pd.DataFrame(corr_tab, index=EPISODIC_COLS).T["exceed_freq_1yr"].dropna()
    ct = ct.reindex(ct.abs().sort_values(ascending=True).index)
    plt.figure(figsize=(6, 4))
    plt.barh(ct.index, ct.values)
    plt.axvline(0, color="k", lw=0.8)
    plt.xlabel("Spearman corr with post-fire exceedance frequency")
    plt.title("What predicts a watershed's post-fire spike response?")
    plt.tight_layout()
    plt.savefig(_ROOT / "figures" / "diagnostics" / "step16_correlations.png", dpi=140)
    plt.close()

    print("\nSaved -> step16_episodic_doseresponse.csv, "
          "step16_exceedance_vs_severity.png, step16_correlations.png")
    # data-driven read (no hard-coded conclusion)
    sev_corr = {p: corr_tab[p][0] for p in
                ("pct_high_pct", "pct_burned_pct", "sev_mean_burned") if p in corr_tab}
    strongest = ct.reindex(ct.abs().sort_values(ascending=False).index).index[0]
    print(f"\nStrongest correlate of post-fire spike frequency: {strongest} "
          f"(Spearman {ct[strongest]:+.2f})")
    print("Burn-severity correlations with spike frequency: "
          + ", ".join(f"{k}={v:+.2f}" for k, v in sev_corr.items()))
    print(f"N = {len(d)} sites -- correlations are exploratory and low-power; do NOT")
    print("over-interpret. A near-zero severity correlation here is weak evidence.")
    print("=" * 74)


if __name__ == "__main__":
    main()
