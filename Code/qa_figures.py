"""QA figures -> results/QA only. Placebo curve, honest Fig 4b reconciliation,
Fig 5a with minimum-detectable-effect envelope. Uses QA CSVs already written."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = _ROOT
QA, OUTD = BASE/"results"/"QA", BASE/"results"
FIRERED, FLOWBLUE = "#c0392b", "#2c7fb8"
plt.rcParams.update({"savefig.dpi": 200, "font.size": 11})

# ---------- placebo ----------
pl = pd.read_csv(QA/"placebo_recovery.csv", index_col=0)
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(pl))
ax.plot(x, pl["real_postfire"].to_numpy(), "-o", color=FIRERED, lw=2.4, ms=7, label="Real Post-Fire")
ax.plot(x, pl["placebo_-1yr"].to_numpy(), "--s", color="0.45", lw=1.6, ms=5, label="Placebo: Pseudo-Fire −1 yr")
ax.plot(x, pl["placebo_-2yr"].to_numpy(), ":^", color="0.6", lw=1.6, ms=5, label="Placebo: Pseudo-Fire −2 yr")
ax.axhline(5, color="k", ls="--", lw=1)
ax.text(len(pl)-1, 6, "5% baseline", ha="right", fontsize=8, color="0.35")
ax.set_xticks(list(x)); ax.set_xticklabels(pl.index)
ax.set_xlabel("Time Since (Pseudo-)Fire"); ax.set_ylabel("Turbidity-Spike Rate (%)")
ax.set_title("Recovery Curve: Real Post-Fire vs. Pseudo-Fire Placebos")
ax.legend(); fig.tight_layout(); fig.savefig(_ROOT/"figures"/"diagnostics"/"fig_qa_placebo.png"); plt.close(fig)
print("wrote fig_qa_placebo.png")

# ---------- Fig 4b v2: per-site rate ratios, descriptive shading ----------
d = pd.read_csv(QA/"persite_ratios.csv", dtype={"GAGE_ID": str})
d = d.sort_values("ratio2").reset_index(drop=True)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
for i, r in d.iterrows():
    col = FIRERED if (r["r2"]-r["base"]) > 0.01 else "0.6"
    a1.plot([1, r["ratio2"]], [i, i], color=col, lw=1.4, zorder=1)
    a1.scatter(r["ratio2"], i, s=34, color=col, zorder=2)
    rr1 = r["r1"]/r["base"]
    c2 = FIRERED if r["r1"] > r["base"] else FLOWBLUE
    a2.scatter(rr1, i, s=34, color=c2, zorder=2)
    a2.plot([1, rr1], [i, i], color=c2, lw=1.2, alpha=0.6, zorder=1)
for a, t in [(a1, "(a) 0–2 yr Rate Ratio (post ÷ baseline)"), (a2, "(b) 0–1 yr Rate Ratio")]:
    a.axvline(1, color="k", ls="--", lw=1); a.set_xlabel("Spike-Rate Ratio"); a.set_title(t)
a1.set_ylabel("Continuous-Sensor Gages (Sorted by 0–2 yr Ratio)"); a1.set_yticks([])
a1.legend(handles=[Line2D([0],[0],marker="o",color=FIRERED,ls="",label="Clear increase (>1 pt)"),
                   Line2D([0],[0],marker="o",color="0.6",ls="",label="Within noise (≤1 pt)")],
          loc="lower right", fontsize=8)
a2.legend(handles=[Line2D([0],[0],marker="o",color=FIRERED,ls="",label="Year-1 increase"),
                   Line2D([0],[0],marker="o",color=FLOWBLUE,ls="",label="Year-1 decrease")],
          loc="lower right", fontsize=8)
fig.suptitle("Per-Site Spike-Rate Ratios (Post-Fire ÷ Baseline)", fontsize=12)
fig.tight_layout(); fig.savefig(_ROOT/"figures"/"diagnostics"/"fig_qa_persite_ratios.png"); plt.close(fig)
print("wrote fig_qa_persite_ratios.png")

# ---------- Fig 5a MDE envelope ----------
s16 = pd.read_csv(_ROOT/"results"/"step16_episodic_doseresponse.csv", dtype={"GAGE_ID": str})
s18 = pd.read_csv(_ROOT/"results"/"step18_ndvi_site_summary.csv", dtype={"GAGE_ID": str})
m = s16.merge(s18[["GAGE_ID", "ndvi_drop_mag"]], on="GAGE_ID", how="left").dropna(subset=["ndvi_drop_mag"])
xx, yy = m["ndvi_drop_mag"].values, m["exceed_freq_1yr"].values*100
mx, my, sx, sy = xx.mean(), yy.mean(), xx.std(), yy.std()
fig, ax = plt.subplots(figsize=(8.4, 5.5))
ax.scatter(xx, yy, s=45, color="0.4", edgecolor="k", linewidth=0.4)
ax.axhline(5, color="r", ls="--", lw=1)
xs = np.linspace(xx.min(), xx.max(), 50)
for rho in (0.57, -0.57):
    ax.plot(xs, my + rho*(sy/sx)*(xs-mx), color="#2c7fb8", lw=1.6)
ax.fill_between(xs, my + 0.57*(sy/sx)*(xs-mx), my - 0.57*(sy/sx)*(xs-mx), color="#2c7fb8", alpha=0.10)
ax.set_xlabel("Post-Fire NDVI Drop (Vegetation Lost)"); ax.set_ylabel("Spike Frequency (%)")
ax.set_title("Severity Dose-Response with 80%-Power Detectability Envelope")
ax.legend(handles=[Line2D([0],[0],color="r",ls="--",label="Baseline (5%)"),
                   Line2D([0],[0],color="#2c7fb8",lw=1.6,label="Detectable |ρ| = 0.57 envelope")],
          loc="upper right", fontsize=9)
fig.tight_layout(); fig.savefig(_ROOT/"figures"/"diagnostics"/"fig_qa_mde_envelope.png"); plt.close(fig)
print("wrote fig_qa_mde_envelope.png")
