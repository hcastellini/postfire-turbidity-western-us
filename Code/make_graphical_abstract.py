"""Graphical abstract (Fig 0): a clean 'research methodology conceptual framework'
in the style of the reference paper's Figure 2 — Data Collection -> Feature
Engineering -> Two Models -> Results. The two result mini-plots use real numbers
(levels effect from headline_stats.csv; recovery curve from spike_predictions.csv).
Saves a PNG and a vector PDF."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"savefig.dpi": 220, "font.size": 10.5})
BASE = _ROOT
OUT = BASE/"figures"/"paper"
FIRERED, FLOWBLUE, INK = "#c0392b", "#2c7fb8", "#233140"

# ---- real numbers for the two result mini-plots
sp = pd.read_csv(_ROOT/"results"/"spike_predictions.csv", dtype={"GAGE_ID": str})
hs = pd.read_csv(_ROOT/"results"/"headline_stats.csv").set_index("metric")["value"]
eff_base, eff_post = hs["median_effect_base"], hs["median_effect_post"]
bins = [-1, 30, 90, 180, 365, 730, 1e9]
labs = ["0–1m", "1–3m", "3–6m", "6–12m", "1–2y", ">2y"]
pf = sp[sp["days_since_fire"] >= 0].copy()
pf["b"] = pd.cut(pf["days_since_fire"], bins, labels=labs)
rate = pf.groupby("b")["spike"].mean() * 100

fig = plt.figure(figsize=(12.8, 7.1))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, title, body="", fc="#ffffff", ec=INK, tc=INK, tfs=10.5, bfs=8.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.8",
                                linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2))
    ax.text(x+w/2, y+h-2.6, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=tc, zorder=3)
    if body:
        ax.text(x+w/2, y+h-7.5, body, ha="center", va="top", fontsize=bfs, color=INK, zorder=3, linespacing=1.5)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=17,
                                 lw=2.0, color="0.45", zorder=1))


ax.text(50, 97.5, "Research Methodology: Post-Wildfire Stream Turbidity",
        ha="center", va="top", fontsize=15, fontweight="bold", color=INK)

# ---------------- top band: left -> right pipeline
# Stage 1: Data Collection
box(2.5, 51, 29, 36, "Data Collection  (2005–2024)", fc="#eef3f7")
sources = [("Water Quality", "USGS turbidity, fDOM"),
           ("Streamflow", "USGS daily discharge"),
           ("Climate", "PRISM daily ppt / temp"),
           ("Fire", "MTBS severity · MODIS NDVI"),
           ("Watershed", "GAGES-II attributes")]
yy = 80.5
for head, sub in sources:
    ax.text(17, yy, head, ha="center", va="top", fontsize=9.2, fontweight="bold", color=INK)
    ax.text(17, yy-3.1, sub, ha="center", va="top", fontsize=8.2, color="0.35")
    yy -= 6.1

arrow(31.7, 71, 35.3, 71)

# Stage 2: Feature Engineering
box(35.5, 62, 27, 18, "Feature Engineering",
    "Observation-Level\nFeature Table\n(daily + static predictors)", fc="#f4f1ec", bfs=9)

arrow(62.7, 71, 66.3, 71)

# Stage 3: Two Models
ax.text(82.5, 88, "Two Machine-Learning Models", ha="center", va="top",
        fontsize=10.5, fontweight="bold", color=INK)
box(66.5, 71.5, 32, 12.5, "Model B — Turbidity Levels",
    "Cross-Watershed Random Forest\nLeave-Watersheds-Out CV", fc="#eaf1f7", ec=FLOWBLUE, tfs=10, bfs=8.6)
box(66.5, 56.5, 32, 12.5, "Episodic Model — Spikes",
    "Per-Site Baseline → Spike Probability\n(Extreme-Event Risk)", fc="#f7ecea", ec=FIRERED, tfs=10, bfs=8.6)

# down to results
arrow(82.5, 56, 82.5, 49.5)
ax.text(50, 50.5, "Key Results", ha="center", va="center", fontsize=12,
        fontweight="bold", color=INK)

# ---------------- bottom band: two real result mini-plots
# (a) typical levels — flow-controlled effect sits at x1
axL = fig.add_axes([0.11, 0.17, 0.33, 0.24])
axL.axhline(1.0, color="k", ls="--", lw=1)
axL.plot([0, 1], [eff_base, eff_post], "o", ms=12, color=FLOWBLUE)
axL.set_yscale("log"); axL.set_ylim(0.45, 2.2); axL.set_xlim(-0.5, 1.7)
axL.minorticks_off(); axL.set_yticks([0.5, 1, 2]); axL.set_yticklabels(["0.5×", "1×", "2×"], fontsize=8)
axL.set_xticks([0, 1]); axL.set_xticklabels(["Baseline", "Post-Fire"], fontsize=9)
axL.set_title("Typical Levels (Flow-Controlled)", fontsize=10.5, fontweight="bold")
axL.set_ylabel("Fire Effect\n(Obs ÷ Expected)", fontsize=8.5); axL.tick_params(labelsize=8)

# (b) extreme-event rate by time since fire
axE = fig.add_axes([0.55, 0.17, 0.33, 0.24])
axE.plot(range(len(rate)), rate.values, "-o", color=FIRERED, lw=2.2, ms=6)
axE.axhline(5, color="k", ls="--", lw=1)
axE.text(0.1, 6.8, "Baseline 5%", ha="left", va="bottom", fontsize=8, color="0.35")
axE.set_xticks(range(len(rate))); axE.set_xticklabels(labs, fontsize=8)
axE.set_ylabel("Spike Rate (%)", fontsize=8.5); axE.tick_params(labelsize=8)
axE.set_title("Extreme-Event (Spike) Rate by Time Since Fire", fontsize=10.5, fontweight="bold")
axE.set_xlabel("Time Since Fire", fontsize=8.5)

# ---------------- takeaway banner
ax.add_patch(FancyBboxPatch((2.5, 0.8), 95.5, 5.6, boxstyle="round,pad=0.3,rounding_size=1.6",
                            linewidth=0, facecolor="#f0ece3", zorder=0))
ax.text(50, 3.6, "Fire barely shifts typical turbidity, but multiplies extreme-event probability ~5× for "
                 "two years, then recovers — episodic, not chronic, and predictable from time since fire.",
        ha="center", va="center", fontsize=10.5, color=INK, style="italic")

fig.savefig(OUT/"fig0_graphical_abstract.png")
fig.savefig(OUT/"fig0_graphical_abstract.pdf")
plt.close(fig)
print(f"fig0 ok | levels ×{eff_base:.2f}/{eff_post:.2f} | recovery {[round(v,1) for v in rate.values]}")
