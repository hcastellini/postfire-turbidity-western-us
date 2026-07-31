"""
STEP 20  (presentation): assemble the four money figures into one panel + a
consolidated metrics table.

Reads the existing PNGs from results/ (searches subfolders, uses the newest copy
of each) and arranges them 2x2 with captions. Prints the headline numbers.

Output: figures/summary_panel.png
"""

from pathlib import Path
from _repo import ROOT as _ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def find_base() -> Path:
    for c in [Path.cwd(), Path.cwd().parent,
              _ROOT, _ROOT,
              _ROOT]:
        if c and (c / "results").is_dir():
            return c
    raise SystemExit("Could not find the results/ folder.")


BASE = find_base()
OUT = BASE / "figures"   # diagnostic panels live under figures/diagnostics

PANELS = [
    ("modelB_turbidity_shap_bar.png",
     "(a) Turbidity LEVELS: driven by setting + flow, not fire"),
    ("step17_spike_by_recovery.png",
     "(b) EPISODIC effect: 5x spike rate, recovers over ~2 yr"),
    ("step18_ndvi_vs_spike.png",
     "(c) No detected dose–response (NDVI-drop vs spikes)"),
    ("step19_spike_importance.png",
     "(d) Fire PREDICTS spikes: days_since_fire is #1"),
]

METRICS = [
    "Model B (levels, leave-watersheds-out): turbidity R2log=0.451 / Spearman 0.669;"
    " DOC 0.294 / 0.578",
    "Model A (per-site baseline fit R2=0.87): median post-fire effect x0.99 (no chronic)",
    "Episodic: post-fire spike rate 25.8% vs 5% baseline (5x); peaks 91-180 d; recovers >2 yr",
    "Not detected: spike freq vs %burned rho ~ +0.04 ; vs NDVI-drop rho ~ -0.24",
    "Predictive: spike ROC-AUC 0.57 (setting+flow) -> 0.71 (+fire); days_since_fire #1",
]


def newest(name):
    hits = list(OUT.rglob(name))
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def main():
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (name, cap) in zip(axes.ravel(), PANELS):
        p = newest(name)
        if p:
            ax.imshow(mpimg.imread(p))
        else:
            ax.text(0.5, 0.5, f"missing:\n{name}", ha="center", va="center",
                    transform=ax.transAxes, color="red")
        ax.set_title(cap, fontsize=11)
        ax.axis("off")
    fig.suptitle("Wildfire → Western-US Water Quality: episodic, setting-dependent, "
                 "predictable from fire recency", fontsize=14, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "summary_panel.png", dpi=150)
    plt.close(fig)

    print("=" * 74)
    print("SUMMARY PANEL  ->  figures/summary_panel.png")
    print("=" * 74)
    for m in METRICS:
        print("  - " + m)
    missing = [n for n, _ in PANELS if newest(n) is None]
    if missing:
        print("\n[warn] panel image(s) not found under results/: " + ", ".join(missing))
        print("       (consolidate the Colab output folders into results/ first)")
    print("=" * 74)


if __name__ == "__main__":
    main()
