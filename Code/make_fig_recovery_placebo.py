"""Recovery figure WITH the placebo control overlaid — claim and control in one
frame. Real post-fire spike rate as bars (Wilson 95% CIs, n per bin); pseudo-fires
shifted back 1 and 2 years (same calendar month) as flat lines. Self-contained.
-> figures/paper/fig_recovery_placebo.png"""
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


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return c-h, c+h


BINS = [-1, 30, 90, 180, 365, 730, 1e9]; LABS = ["0–1m", "1–3m", "3–6m", "6–12m", "1–2y", ">2y"]
# real post-fire recovery (6 bins incl. >2 yr baseline)
post = sp[sp["days_since_fire"] >= 0].copy()
post["b"] = pd.cut(post["days_since_fire"], BINS, labels=LABS)
g = post.groupby("b")["spike"].agg(["sum", "size", "mean"])
los, his = zip(*[wilson(r["sum"], r["size"]) for _, r in g.iterrows()])
his = np.array(his); los = np.array(los)

# placebo: pseudo-fire shifted back 1 & 2 yr, binned over pre-fire record (5 bins)
def placebo(shift):
    parts = []
    for gid, gg in sp.groupby("GAGE_ID"):
        igs = ev[ev["GAGE_ID"] == gid]["ig_date"].dropna()
        if igs.empty: continue
        ig = igs.min(); ps = ig - pd.Timedelta(days=shift)
        w = gg[(gg["date"] >= ps) & (gg["date"] < ig)].copy(); w["dd"] = (w["date"]-ps).dt.days
        parts.append(w[["dd", "spike"]])
    d = pd.concat(parts); d["b"] = pd.cut(d["dd"], BINS[:6], labels=LABS[:5])
    return (d.groupby("b")["spike"].mean()*100).to_numpy()


pl1, pl2 = placebo(365), placebo(730)

x = np.arange(len(LABS))
PLAC1, PLAC2 = "#e67e22", "#6a3d9a"  # vivid orange / purple — pop against the blue bars

# Two label sets over identical data. "v2" swaps the "spike" vocabulary for the
# "extreme-turbidity" wording; every plotted value is unchanged.
LABELSETS = {
    "fig_recovery_placebo.png": dict(
        ref="Reference Spike Rate (5.0%)",
        ylab="Turbidity-Spike Rate (%)",
        title="Post-Fire Spike-Rate Recovery vs. Pseudo-Fire Placebo Controls"),
    "fig_recovery_placebo_v2.png": dict(
        ref="Reference Rate (5.0%)",
        ylab="Extreme-Turbidity Frequency (%)",
        title="Post-Fire Extreme-Turbidity Frequency vs. Pseudo-Fire Placebo Controls"),
}

for fname, L in LABELSETS.items():
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.bar(x, g["mean"]*100, color=FLOWBLUE, width=0.7, zorder=2,
           yerr=[(g["mean"]-los)*100, (his-g["mean"])*100], capsize=4, error_kw={"lw": 1.1},
           label="Real Post-Fire (Wilson 95% CI)")
    ax.plot(x[:5], pl1, "--s", color=PLAC1, lw=2.4, ms=7.5, zorder=5,
            markeredgecolor="white", markeredgewidth=0.9, label="Placebo: Pseudo-Fire −1 yr")
    ax.plot(x[:5], pl2, ":^", color=PLAC2, lw=2.4, ms=7.5, zorder=5,
            markeredgecolor="white", markeredgewidth=0.9, label="Placebo: Pseudo-Fire −2 yr")
    ax.axhline(5, color="0.45", ls="--", lw=1, zorder=1, label=L["ref"])
    top = (his*100).max(); ax.set_ylim(0, top*1.22)
    for i, (_, r) in enumerate(g.iterrows()):
        ax.text(i, r["mean"]*100 + (his[i]-r["mean"])*100 + 0.7, f"n={int(r['size']):,}",
                ha="center", va="bottom", fontsize=7.5, color="0.35")
    ax.set_xticks(x); ax.set_xticklabels(LABS)
    ax.set_xlabel("Time Since Fire"); ax.set_ylabel(L["ylab"])
    ax.set_title(L["title"])
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout(); fig.savefig(OUT/fname); plt.close(fig)
    print("wrote", fname)

print(f"real {[round(v,1) for v in (g['mean']*100)]} | "
      f"placebo-1yr {[round(v,1) for v in pl1]} | placebo-2yr {[round(v,1) for v in pl2]}")
