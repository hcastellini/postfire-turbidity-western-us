"""Central-contrast 'money' figure: adding fire features moves turbidity SPIKES
(ROC-AUC 0.57 -> 0.71) but not turbidity LEVELS (R2(log) ~unchanged). Direct
with/without-fire comparison, symmetric across the two models. Reads the real
numbers from Outputs (modelB_sensitivity.csv, classifier_stats.csv).
-> figures/paper/fig_fire_contrast.png"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = _ROOT
OUT = BASE/"figures"/"paper"
FIRERED, FLOWBLUE = "#c0392b", "#2c7fb8"
plt.rcParams.update({"savefig.dpi": 200, "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})

ms = pd.read_csv(BASE/"results"/"QA"/"modelB_sensitivity.csv")
tt = ms[ms.target == "turbidity"].set_index("variant")["R2_log"]
lev_nofire = float(tt["no-fire (group=GAGE_ID)"]); lev_full = float(tt["full (group=GAGE_ID)"])
cs = pd.read_csv(_ROOT/"results"/"classifier_stats.csv").set_index("metric")["value"]
auc_n, auc_f = float(cs["auc_setting_flow"]), float(cs["auc_plus_fire"])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5))

# (a) levels
a1.bar([0, 1], [lev_nofire, lev_full], color=[FLOWBLUE, FIRERED], width=0.6)
for x, v in [(0, lev_nofire), (1, lev_full)]:
    a1.text(x, v+0.012, f"{v:.2f}", ha="center", fontweight="bold")
_dl = lev_full - lev_nofire
a1.annotate("Δ ≈ 0.00" if abs(_dl) < 0.005 else f"Δ = {_dl:+.2f}",
            (0.5, max(lev_nofire, lev_full)+0.06), ha="center", fontsize=11, color="0.3")
a1.set_xticks([0, 1]); a1.set_xticklabels(["Setting + Flow", "+ Fire"])
a1.set_ylim(0, 0.62); a1.set_ylabel("R² (log space)")
a1.set_title("(a) Turbidity Levels — Model B")

# (b) spikes
a2.bar([0, 1], [auc_n, auc_f], color=[FLOWBLUE, FIRERED], width=0.6)
for x, v in [(0, auc_n), (1, auc_f)]:
    a2.text(x, v+0.012, f"{v:.2f}", ha="center", fontweight="bold")
a2.annotate(f"Δ = {auc_f-auc_n:+.2f}", (0.5, max(auc_n, auc_f)+0.06),
            ha="center", fontsize=11, color=FIRERED, fontweight="bold")
a2.axhline(0.5, color="k", ls="--", lw=1)
a2.text(1.45, 0.505, "chance", va="bottom", ha="right", fontsize=8, color="0.4")
a2.set_xticks([0, 1]); a2.set_xticklabels(["Setting + Flow", "+ Fire"])
a2.set_ylim(0, 0.92); a2.set_xlim(-0.6, 1.7); a2.set_ylabel("ROC-AUC")
a2.set_title("(b) Turbidity Spikes — Classifier")

fig.suptitle("Effect of Adding Fire Features: Levels vs. Spikes (Leave-Watersheds-Out)", fontsize=12.5)
fig.tight_layout(); fig.savefig(OUT/"fig_fire_contrast.png"); plt.close(fig)
print(f"fig_fire_contrast ok | levels {lev_nofire:.3f}->{lev_full:.3f} | spikes {auc_n:.3f}->{auc_f:.3f}")
