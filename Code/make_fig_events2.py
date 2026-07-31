"""Two-site 'predictions vs. real events' figure (same format as fix_fig6_v2, side
by side). Auto-selects the two cleanest quiet-before / spiky-after examples by
pre->post spike-rate contrast. Reads the cached spike_predictions.csv.
-> figures/paper/fig_prediction_vs_events_2sites.png"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = _ROOT
CLEAN, OUT = BASE/"data", BASE/"figures"/"paper"
FIRERED, FLOWBLUE = "#c0392b", "#2c7fb8"
plt.rcParams.update({"savefig.dpi": 200, "font.size": 11})

sp = pd.read_csv(_ROOT/"results"/"spike_predictions.csv", dtype={"GAGE_ID": str}); sp["date"] = pd.to_datetime(sp["date"])
ev = pd.read_csv(CLEAN/"fire_watershed_events.csv", dtype={"GAGE_ID": str}); ev["ig_date"] = pd.to_datetime(ev["ig_date"], errors="coerce")

# rank (gage, fire) by pre->post spike-rate increase, requiring a quiet pre-fire baseline
cands = []
for gid, g in sp.groupby("GAGE_ID"):
    g = g.sort_values("date")
    for ig in ev[ev["GAGE_ID"] == gid]["ig_date"].dropna().unique():
        ig = pd.Timestamp(ig)
        pre = g[(g["date"] >= ig - pd.Timedelta(days=365)) & (g["date"] < ig)]
        post = g[(g["date"] >= ig) & (g["date"] <= ig + pd.Timedelta(days=365))]
        if len(pre) >= 150 and len(post) >= 60 and pre["spike"].mean() < 0.10:
            cands.append((post["spike"].mean() - pre["spike"].mean(), gid, ig))
cands.sort(reverse=True, key=lambda t: t[0])
# top two DISTINCT gages
picks = []
for c, gid, ig in cands:
    if gid not in [p[1] for p in picks]:
        picks.append((c, gid, ig))
    if len(picks) == 2:
        break
print("selected:", [(gid, str(ig.date()), f"{c:.0%}") for c, gid, ig in picks])


def panel(ax, gid, ig, letter):
    g = sp[sp["GAGE_ID"] == gid].sort_values("date")
    w = g[(g["date"] >= ig - pd.Timedelta(days=365)) & (g["date"] <= ig + pd.Timedelta(days=730))]
    d = w["date"].to_numpy(); v = w["value"].to_numpy() + 1; pr = w["proba"].to_numpy(); sk = w["spike"].to_numpy() == 1
    ax.semilogy(d, v, color="0.55", lw=0.8, label="Observed Turbidity")
    ax.scatter(d[sk], v[sk], s=20, color=FIRERED, zorder=3, label="Observed Spike Day")
    ax2 = ax.twinx()
    ax2.plot(d, pr, color=FLOWBLUE, lw=1.3, alpha=0.85, label="Predicted Spike Prob. (Out-of-Fold)")
    ax2.set_ylim(0, 1); ax2.tick_params(axis="y", colors=FLOWBLUE)
    ax.axvline(ig, color="green", ls="--", lw=1.6, label="Fire Ignition")
    ax.set_xlabel("Date"); ax.set_title(f"({letter}) Gage {gid} — {ig.date()} Fire")
    return ax2


fig, (aL, aR) = plt.subplots(1, 2, figsize=(16, 5))
a2L = panel(aL, picks[0][1], picks[0][2], "a")
a2R = panel(aR, picks[1][1], picks[1][2], "b")
aL.set_ylabel("Turbidity + 1 (FNU)")                                   # outer-left label only
a2R.set_ylabel("Predicted Spike Probability", color=FLOWBLUE)         # outer-right label only
h1, l1 = aL.get_legend_handles_labels(); h2, l2 = a2L.get_legend_handles_labels()
aL.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.9, fontsize=8)
fig.suptitle("Predictions vs. Real Events — Two Watersheds", fontsize=13)
fig.tight_layout(); fig.savefig(OUT/"fig_prediction_vs_events_2sites.png"); plt.close(fig)
print("wrote fig_prediction_vs_events_2sites.png")
