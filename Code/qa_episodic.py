"""QA episodic sensitivity -> results/QA only. Covers:
 1.2 placebo recovery (pseudo-fires shifted back 1 & 2 yr; same calendar month)
 1.5 baseline month-coverage + site-level test on >=12-month sites
 2.3 prior fires inside baseline windows
 Fig4b reconciliation: per-site rate ratios (0-1yr & 0-2yr)
 3.4 full correlation table + MDE + severity coverage
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, norm

BASE = _ROOT
CLEAN, OUTD, QA = BASE/"data", BASE/"results", BASE/"results"/"QA"
sp = pd.read_csv(QA.parent/"spike_predictions.csv", dtype={"GAGE_ID": str})
sp["date"] = pd.to_datetime(sp["date"])
ev = pd.read_csv(CLEAN/"fire_watershed_events.csv", dtype={"GAGE_ID": str})
ev["ig_date"] = pd.to_datetime(ev["ig_date"], errors="coerce")
BINS = [-1, 30, 90, 180, 365, 730]; LABS = ["0-1m", "1-3m", "3-6m", "6-12m", "1-2y"]

# ---------- per-site table (both windows) ----------
rows = []
for gid, g in sp.groupby("GAGE_ID"):
    base = g[(g["post_fire"] == 0) | (g["days_since_fire"] > 730)]
    p1 = g[(g["days_since_fire"] >= 0) & (g["days_since_fire"] <= 365)]
    p2 = g[(g["days_since_fire"] >= 0) & (g["days_since_fire"] <= 730)]
    if len(base) >= 50 and len(p2) >= 30:
        bdays = base["date"]
        rows.append(dict(GAGE_ID=gid, base=base["spike"].mean(), n1=len(p1),
                         r1=(p1["spike"].mean() if len(p1) > 0 else np.nan),
                         r2=p2["spike"].mean(), n_base=len(base),
                         base_days=(bdays.max()-bdays.min()).days,
                         base_months=bdays.dt.month.nunique()))
d = pd.DataFrame(rows)
d["ratio2"] = d["r2"]/d["base"]; d["inc1"] = d["r1"] > d["base"]; d["inc2"] = d["r2"] > d["base"]
d["clear2"] = (d["r2"]-d["base"]) > 0.01
d.to_csv(QA/"persite_ratios.csv", index=False)
n = len(d)
print(f"=== per-site reconciliation (n={n}) ===")
print(f"0-2yr increased: {int(d.inc2.sum())}/{n}  | clear (>1pt): {int(d.clear2.sum())}/{n}  | within-noise: {int((~d.clear2).sum())}")
print(f"0-1yr increased: {int(d.inc1.sum())}/{n}  (decreases: {sorted(d[~d.inc1].GAGE_ID.tolist())})")

# ---------- 1.5 baseline coverage + restricted test ----------
short = d[d.base_months < 12]
print(f"\n=== 1.5 baseline coverage ===")
print(f"sites with <12 months baseline coverage: {len(short)}  ({sorted(short.GAGE_ID.tolist())})")
print(f"baseline days range: {int(d.base_days.min())}-{int(d.base_days.max())}; sites <365 days: {int((d.base_days<365).sum())}")
rho_len, p_len = spearmanr(d["base_days"], d["r2"])
print(f"rho(baseline length, 0-2yr spike freq) = {rho_len:.3f}, p={p_len:.3f}")
full12 = d[d.base_months >= 12]
w_all = wilcoxon(d.r2, d.base, alternative="greater").pvalue
w_12 = wilcoxon(full12.r2, full12.base, alternative="greater").pvalue
print(f"site-level Wilcoxon: all n={n} p={w_all:.1e}  |  >=12mo n={len(full12)} p={w_12:.1e}, "
      f"{int((full12.r2>full12.base).sum())}/{len(full12)} increase")

# ---------- 2.3 prior fires in baseline ----------
print(f"\n=== 2.3 prior fires ===")
multi = ev.groupby("GAGE_ID")["ig_date"].nunique()
multi_g = multi[multi > 1].index.tolist()
affected = 0
for gid in d.GAGE_ID:
    igs = sorted(ev[ev.GAGE_ID == gid]["ig_date"].dropna().unique())
    if len(igs) < 2: continue
    g = sp[sp.GAGE_ID == gid]; base = g[(g.post_fire == 0) | (g.days_since_fire > 730)]
    focal = max(igs)  # analysis attaches most-recent fire
    for ig in igs:
        if ig >= focal: continue
        contam = base[(base.date >= ig) & (base.date <= ig + pd.Timedelta(days=730))]
        affected += len(contam)
print(f"gages with >1 MTBS fire: {len([g for g in multi_g if g in set(d.GAGE_ID)])} of {n}")
print(f"baseline site-days within 2yr of an EARLIER fire: {affected}")

# ---------- 1.2 placebo recovery ----------
def curve(df_days, dcol):
    b = pd.cut(df_days[dcol], BINS, labels=LABS)
    return (df_days.assign(b=b).groupby("b")["spike"].mean()*100)

real = curve(sp[(sp.days_since_fire >= 0) & (sp.days_since_fire <= 730)].rename(columns={"days_since_fire": "dd"}), "dd")
pl1, pl2 = [], []
for gid, g in sp.groupby("GAGE_ID"):
    igs = ev[ev.GAGE_ID == gid]["ig_date"].dropna()
    if igs.empty: continue
    ig = igs.min()
    pre = g[g.date < ig].copy()
    for shift, store in [(365, pl1), (730, pl2)]:
        ps = ig - pd.Timedelta(days=shift)
        w = pre[(pre.date >= ps) & (pre.date < ig)].copy()
        w["dd"] = (w.date - ps).dt.days
        store.append(w[["dd", "spike"]])
c1 = curve(pd.concat(pl1), "dd"); c2 = curve(pd.concat(pl2), "dd")
print(f"\n=== 1.2 placebo recovery (spike rate % by bin) ===")
tab = pd.DataFrame({"real_postfire": real.round(1), "placebo_-1yr": c1.round(1), "placebo_-2yr": c2.round(1)})
print(tab.to_string())
tab.to_csv(QA/"placebo_recovery.csv")

# ---------- 3.4 correlation table ----------
s16 = pd.read_csv(_ROOT/"results"/"step16_episodic_doseresponse.csv", dtype={"GAGE_ID": str})
s18 = pd.read_csv(_ROOT/"results"/"step18_ndvi_site_summary.csv", dtype={"GAGE_ID": str})
m = s16.merge(s18[["GAGE_ID", "ndvi_drop_mag"]], on="GAGE_ID", how="left").merge(
    d[["GAGE_ID", "base_days"]], on="GAGE_ID", how="left")
preds = {"Mean burn severity": "sev_mean_burned", "Baseline fit R2": "baseline_fit_R2",
         "Mean basin elevation": "ELEV_MEAN_M_BASIN", "Drainage area": "DRAIN_SQKM",
         "Soil erodibility": "KFACT_UP", "Basin % burned": "pct_burned_pct",
         "Basin % high severity": "pct_high_pct", "Mean basin slope": "SLOPE_PCT",
         "NDVI drop": "ndvi_drop_mag", "Baseline record length": "base_days"}
cor = []
for lab, col in preds.items():
    if col in m.columns:
        r, p = spearmanr(m[col], m["exceed_freq_1yr"], nan_policy="omit")
        cor.append((lab, round(r, 3), round(p, 3)))
cort = pd.DataFrame(cor, columns=["predictor", "spearman_rho", "p"]).reindex(
    pd.Series(range(len(cor)))).sort_values("p")
cort.to_csv(QA/"doseresponse_correlations.csv", index=False)
za, zb = norm.ppf(0.975), norm.ppf(0.80); nn = int(m["exceed_freq_1yr"].notna().sum())
mde_s = np.tanh((za+zb)*np.sqrt(1.06/(nn-3)))
print(f"\n=== 3.4 correlations vs 0-1yr spike freq (n={nn}) ===")
print(cort.to_string(index=False))
print(f"MDE |rho| (80% power) = {mde_s:.2f}")
pb = m["pct_burned_pct"].dropna()
print(f"severity coverage: %burned range {pb.min():.1f}-{pb.max():.1f}, median {pb.median():.1f}, "
      f"IQR[{pb.quantile(.25):.1f},{pb.quantile(.75):.1f}]; sites <=10% burned: {int((pb<=10).sum())}/{len(pb)}")
print("\nwrote persite_ratios.csv, placebo_recovery.csv, doseresponse_correlations.csv")
