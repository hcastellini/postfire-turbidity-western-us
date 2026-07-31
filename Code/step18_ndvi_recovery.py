"""
STEP 18 of the redesign  (NDVI: mechanism + a better disturbance metric)
=======================================================================
Uses the MODIS NDVI series (Step 12) to test two things about the episodic
post-fire turbidity signal found in Steps 14/17:

  1. MECHANISM -- does basin vegetation (NDVI) drop after fire and RECOVER on the
     same ~2-year clock that the turbidity-spike rate recovers? If the NDVI
     recovery curve mirrors the turbidity recovery curve, the water-quality signal
     is tied directly to vegetation loss/regrowth.

  2. A BETTER DOSE METRIC -- % burned failed to predict the per-site spike response
     (Step 16, Spearman ~0). Does the actual post-fire NDVI DROP (the denuded state)
     predict it better? If so, NDVI is the disturbance variable % burned couldn't be.

Method: NDVI anomaly = NDVI minus the site's own month-of-year median (seasonal
baseline). Attach days_since_fire (most recent fire). Recovery = mean anomaly by
days-since-fire bin. Per-site disturbance = magnitude of the post-fire NDVI drop
(0-365 d); correlate with the site's turbidity exceedance frequency.

Inputs: data/ndvi_ts.csv, data/fire_watershed_events.csv,
        results/**/modelA_persite_turbidity.csv (must have exceed_freq_1yr).
Outputs (results/): step18_ndvi_recovery.png, step18_ndvi_vs_spike.png,
        step18_ndvi_site_summary.csv
"""

from pathlib import Path
from _repo import ROOT as _ROOT

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESP_DAYS = 365
BINS = [-1, 30, 90, 180, 365, 730, 1e9]
LABELS = ["0-30", "31-90", "91-180", "181-365", "1-2yr", ">2yr"]


def find_base() -> Path:
    for c in [Path.cwd(), Path.cwd().parent,
              _ROOT, _ROOT,
              _ROOT]:
        if c and (c / "data" / "ndvi_ts.csv").exists():
            return c
    raise SystemExit("Need data/ndvi_ts.csv (run Step 12 fetch first).")


BASE = find_base()
CLEAN = BASE / "data"
OUT = BASE / "results"


def spearman(a, b):
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    return d["a"].corr(d["b"], method="spearman"), len(d)


def main():
    print("=" * 74)
    print("STEP 18: NDVI RECOVERY vs TURBIDITY RECOVERY + NDVI-as-dose")
    print("=" * 74)

    nd = pd.read_csv(CLEAN / "ndvi_ts.csv", dtype={"GAGE_ID": str})
    nd["date"] = pd.to_datetime(nd["date"], errors="coerce")
    nd = nd.dropna(subset=["date", "ndvi"])
    # seasonal baseline = site's own month-of-year median NDVI -> anomaly
    nd["month"] = nd["date"].dt.month
    clim = nd.groupby(["GAGE_ID", "month"])["ndvi"].transform("median")
    nd["ndvi_anom"] = nd["ndvi"] - clim

    # attach days since most recent fire
    fires = pd.read_csv(CLEAN / "fire_watershed_events.csv", dtype={"GAGE_ID": str})
    fires["ig_date"] = pd.to_datetime(fires["ig_date"], errors="coerce")
    fa = (fires.dropna(subset=["ig_date"])[["GAGE_ID", "ig_date"]]
          .sort_values("ig_date").rename(columns={"ig_date": "date"}))
    fa["fire_date"] = fa["date"]
    nd = nd.sort_values("date")
    m = pd.merge_asof(nd, fa, on="date", by="GAGE_ID", direction="backward")
    m["days_since_fire"] = (m["date"] - m["fire_date"]).dt.days

    # ---- 1) recovery curve: NDVI anomaly by days-since-fire ---------------
    post = m[m["days_since_fire"] >= 0].copy()
    post["bin"] = pd.cut(post["days_since_fire"], BINS, labels=LABELS)
    rec = post.groupby("bin", observed=True)["ndvi_anom"].agg(["mean", "size"])
    print("\nNDVI anomaly by days since fire (negative = vegetation still depressed):")
    print(rec.to_string())

    OUT.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.5, 4))
    (rec["mean"]).plot(kind="bar", color="#2c7fb8")
    plt.axhline(0, color="k", lw=0.8)
    plt.ylabel("mean NDVI anomaly"); plt.xlabel("days since fire")
    plt.title("Vegetation (NDVI) recovery after fire\n"
              "compare shape to step17_spike_by_recovery.png")
    plt.tight_layout(); plt.xticks(rotation=0)
    plt.savefig(_ROOT / "figures" / "diagnostics" / "step18_ndvi_recovery.png", dpi=140); plt.close()

    # ---- 2) NDVI drop as a disturbance/dose metric ------------------------
    win = m[(m["days_since_fire"] >= 0) & (m["days_since_fire"] <= RESP_DAYS)]
    drop = (win.groupby("GAGE_ID")["ndvi_anom"].min()
               .rename("ndvi_min_anom").reset_index())
    drop["ndvi_drop_mag"] = -drop["ndvi_min_anom"]      # positive = bigger drop

    hits = list(OUT.rglob("modelA_persite_turbidity.csv"))
    if not hits:
        print("\n[skip dose test] no modelA_persite_turbidity.csv under results/.")
        return
    ma = pd.read_csv(max(hits, key=lambda p: p.stat().st_mtime),
                     dtype={"GAGE_ID": str})
    if "exceed_freq_1yr" not in ma.columns:
        print("\n[skip dose test] modelA file lacks exceed_freq_1yr (old version).")
        return

    j = drop.merge(ma[["GAGE_ID", "exceed_freq_1yr"]], on="GAGE_ID", how="inner")
    j.to_csv(_ROOT / "results" / "step18_ndvi_site_summary.csv", index=False)
    rho, n = spearman(j["ndvi_drop_mag"], j["exceed_freq_1yr"])

    print(f"\nDOSE TEST ({n} sites):")
    print(f"  Spearman  NDVI-drop  vs  spike frequency : {rho:+.2f}")
    print(f"  (compare: % burned vs spike frequency was ~+0.04 in Step 16)")

    plt.figure(figsize=(6, 5))
    plt.scatter(j["ndvi_drop_mag"], j["exceed_freq_1yr"] * 100,
                s=45, edgecolor="k", linewidth=0.4)
    plt.axhline(5, color="r", ls="--", lw=1, label="null (5%)")
    plt.xlabel("post-fire NDVI drop magnitude (bigger = more vegetation lost)")
    plt.ylabel("post-fire spike frequency (%)")
    plt.title(f"Is NDVI-drop a better dose metric?  (Spearman={rho:.2f})")
    plt.legend(); plt.tight_layout()
    plt.savefig(_ROOT / "figures" / "diagnostics" / "step18_ndvi_vs_spike.png", dpi=140); plt.close()

    print("\nSaved -> step18_ndvi_recovery.png, step18_ndvi_vs_spike.png, "
          "step18_ndvi_site_summary.csv")
    print("Read: (1) does the NDVI curve dip then recover like the turbidity curve?")
    print("      (2) is the NDVI-drop correlation stronger than % burned's ~0?")
    print("=" * 74)


if __name__ == "__main__":
    main()
