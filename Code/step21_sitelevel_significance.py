"""Site-level (cluster-robust) test of the post-fire spike-rate increase, to answer
the pseudoreplication objection: the pooled 70k-site-day chi-square treats
autocorrelated daily rows as independent. Here the GAGE is the unit of analysis.

For each gage we compute its baseline spike rate (~5% by construction) and its
post-fire spike rate (0-1 yr and 0-2 yr). We then:
  - count how many sites increase (sign / binomial test),
  - run a Wilcoxon signed-rank test on the paired per-site rates,
  - block-bootstrap over SITES for a cluster-robust CI on the mean increase,
  - report the per-site distribution,
and render a per-site dumbbell figure. Writes results/sitelevel_stats.csv.
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, binomtest

BASE = _ROOT
OUT = BASE/"figures"/"paper"
FIRERED, FLOWBLUE = "#c0392b", "#2c7fb8"
rng = np.random.default_rng(0)

sp = pd.read_csv(_ROOT/"results"/"spike_predictions.csv", dtype={"GAGE_ID": str})

# baseline = pre-fire OR recovered (>2 yr post), matching the pipeline's spike construction
is_base = (sp["post_fire"] == 0) | (sp["days_since_fire"] > 730)
rows = []
for gid, g in sp.groupby("GAGE_ID"):
    base = g[(g["post_fire"] == 0) | (g["days_since_fire"] > 730)]
    p1 = g[(g["days_since_fire"] >= 0) & (g["days_since_fire"] <= 365)]
    p2 = g[(g["days_since_fire"] >= 0) & (g["days_since_fire"] <= 730)]
    if len(base) >= 50 and len(p2) >= 30:
        rows.append(dict(GAGE_ID=gid, base=base["spike"].mean(),
                         r1=(p1["spike"].mean() if len(p1) >= 30 else np.nan),
                         r2=p2["spike"].mean(), n_base=len(base), n_p1=len(p1), n_p2=len(p2)))
d = pd.DataFrame(rows)
n = len(d)

# pooled reference rates (what the docs disagreed about)
b_pool = sp[is_base]["spike"].mean()
pool1 = sp[(sp["days_since_fire"] >= 0) & (sp["days_since_fire"] <= 365)]["spike"].mean()
pool2 = sp[(sp["days_since_fire"] >= 0) & (sp["days_since_fire"] <= 730)]["spike"].mean()

# site-level (cluster-robust) tests on 0-2 yr window
inc = int((d["r2"] > d["base"]).sum())
above5 = int((d["r2"] > 0.05).sum())
sites_clear = int(((d["r2"] - d["base"]) > 0.01).sum())  # increase > 1 percentage point
w = wilcoxon(d["r2"], d["base"], alternative="greater")
sign = binomtest(inc, n, 0.5, alternative="greater")
diffs = (d["r2"] - d["base"]).values
boot_diff = np.array([rng.choice(diffs, n, replace=True).mean() for _ in range(10000)])
ci_diff = np.percentile(boot_diff, [2.5, 97.5])
boot_rate = np.array([rng.choice(d["r2"].values, n, replace=True).mean() for _ in range(10000)])
ci_rate = np.percentile(boot_rate, [2.5, 97.5])
med, q25, q75 = d["r2"].median(), d["r2"].quantile(.25), d["r2"].quantile(.75)

print(f"n sites = {n}")
print(f"pooled baseline={b_pool*100:.1f}%  0-1yr={pool1*100:.1f}%  0-2yr={pool2*100:.1f}%")
print(f"per-site 0-2yr: median={med*100:.1f}% IQR[{q25*100:.1f},{q75*100:.1f}]  "
      f"mean={d['r2'].mean()*100:.1f}% (site-clustered 95% CI [{ci_rate[0]*100:.1f},{ci_rate[1]*100:.1f}])")
print(f"increased: {inc}/{n} sites (>baseline); {above5}/{n} sites >5%")
print(f"mean increase = {diffs.mean()*100:.1f} pts (95% CI [{ci_diff[0]*100:.1f},{ci_diff[1]*100:.1f}])")
print(f"Wilcoxon signed-rank (one-sided) p = {w.pvalue:.2e}; sign/binomial p = {sign.pvalue:.2e}")

# ---- save stats
pd.DataFrame({"metric": ["n_sites", "pooled_baseline_pct", "pooled_0_1yr_pct", "pooled_0_2yr_pct",
                         "persite_median_0_2yr_pct", "persite_iqr_lo_pct", "persite_iqr_hi_pct",
                         "sites_increased", "sites_clear", "sites_above_5pct", "mean_increase_pts",
                         "increase_ci_lo_pts", "increase_ci_hi_pts", "wilcoxon_p", "sign_p"],
              "value": [n, b_pool*100, pool1*100, pool2*100, med*100, q25*100, q75*100,
                        inc, sites_clear, above5, diffs.mean()*100, ci_diff[0]*100, ci_diff[1]*100,
                        w.pvalue, sign.pvalue]}).to_csv(_ROOT/"results"/"sitelevel_stats.csv", index=False)

# ---- per-site dumbbell figure (reference -> post-fire, one row per gage)
# Two label sets over identical data. "v2" swaps the "spike" vocabulary for the
# "extreme-turbidity" wording; every plotted value is unchanged.
from matplotlib.lines import Line2D
ds = d.sort_values("r2").reset_index(drop=True)
LABELSETS = {
    "fig_persite_spikerate.png": dict(
        xlab="Spike Rate (%)",
        title=f"Per-Site Spike Rate: Reference vs. Post-Fire (0–2 yr)\n"
              f"Wilcoxon Signed-Rank p = {w.pvalue:.1e}  (n = {n} Gages)"),
    "fig_persite_spikerate_v2.png": dict(
        xlab="Extreme-Turbidity Frequency (%)",
        title=f"Per-Site Extreme-Turbidity Frequency: Reference vs. Post-Fire (0–2 yr)\n"
              f"Wilcoxon Signed-Rank p = {w.pvalue:.1e}  (n = {n} Gages)"),
}

for fname, L in LABELSETS.items():
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, r in ds.iterrows():
        up = r["r2"] > r["base"]
        ax.plot([r["base"]*100, r["r2"]*100], [i, i], color=("0.6" if not up else "#8fb8d6"), lw=1.6, zorder=1)
        ax.scatter(r["base"]*100, i, s=22, color="0.55", zorder=2)
        ax.scatter(r["r2"]*100, i, s=34, color=(FIRERED if up else "0.55"), zorder=3)
    ax.axvline(5, color="k", ls="--", lw=1, label="Reference (≈5.0%)")
    ax.set_yticks([]); ax.set_xlabel(L["xlab"])
    ax.set_ylabel("Continuous-Sensor Gages (Sorted)")
    ax.set_title(L["title"])
    ax.legend(handles=[Line2D([0],[0],marker="o",color="0.55",ls="",label="Reference (per site)"),
                       Line2D([0],[0],marker="o",color=FIRERED,ls="",label="Post-Fire (per site)"),
                       Line2D([0],[0],color="k",ls="--",label="5.0% reference")],
              loc="lower right", fontsize=9, framealpha=0.9)
    fig.tight_layout(); fig.savefig(OUT/fname); plt.close(fig)
    print("wrote", fname)

print("wrote sitelevel_stats.csv")
