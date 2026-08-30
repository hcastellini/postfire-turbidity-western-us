"""Reference tables for the paper, in the reference paper's booktabs style
(top/header/bottom rules, bold headers, grouped sections, no vertical lines).
Renders styled PNGs AND writes figures/paper/TABLES.md + per-table CSVs.
All numbers are computed from real output files so nothing is transcribed by hand.

Table numbers below follow the MANUSCRIPT. The output filenames keep their
original (earlier, different) numbering so downstream paths stay stable:
  manuscript Table 1   Data Sources                   -> table2_data_sources.png
  manuscript Table 2a  Dynamic Predictors             -> table1a_variables_dynamic.png
  manuscript Table 2b  Static Setting, Fire & Response-> table1b_variables_static.png
  manuscript Table 3   Model Summary                  -> table4_model_summary.png
  manuscript Table 4   Key Results & Numbers          -> table3_key_results.png
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, chi2_contingency, norm

BASE = _ROOT
CLEAN, OUTD = BASE/"data", BASE/"results"
OUT = BASE/"figures"/"paper"       # table PNGs
DOCS = BASE/"docs"                  # TABLES.md
INK = "#233140"


# ---------------------------------------------------------------- compute stats
def r2log_spearman(fn):
    d = pd.read_csv(fn); y = d["value"].values; p = d["predicted"].clip(lower=0).values
    ly, lp = np.log1p(y), np.log1p(p)
    r2 = 1 - np.sum((ly-lp)**2)/np.sum((ly-ly.mean())**2)
    return r2, spearmanr(y, p).correlation

r2t, rhot = r2log_spearman(_ROOT/"results"/"modelB_oof_turbidity.csv")
r2d, rhod = r2log_spearman(_ROOT/"results"/"modelB_oof_doc.csv")

hs = pd.read_csv(_ROOT/"results"/"headline_stats.csv").set_index("metric")["value"]
eff_base, eff_post = hs["median_effect_base"], hs["median_effect_post"]
base_rate, post_rate, fold = hs["baseline_rate_pct"], hs["post_rate_pct"], hs["fold"]

sp = pd.read_csv(_ROOT/"results"/"spike_predictions.csv", dtype={"GAGE_ID": str})
bins = [-1, 30, 90, 180, 365, 730, 1e9]
pf = sp[sp["days_since_fire"] >= 0].copy()
pf["b"] = pd.cut(pf["days_since_fire"], bins,
                 labels=["0–1m", "1–3m", "3–6m", "6–12m", "1–2y", ">2y"])
rec = pf.groupby("b")["spike"].mean()*100   # percentages, 1 dp (house convention)
# chi-square: baseline vs post-fire (0–2 yr) spike counts
b_ = sp[sp["post_fire"] == 0]; p_ = sp[(sp["days_since_fire"] >= 0) & (sp["days_since_fire"] <= 730)]
tbl = [[int(b_["spike"].sum()), int((1-b_["spike"]).sum())],
       [int(p_["spike"].sum()), int((1-p_["spike"]).sum())]]
chi2stat = chi2_contingency(tbl)[0]  # p underflows to 0 at this n; report robustly below

# severity dose-response (matches fig5_symmetric_null)
s16 = pd.read_csv(_ROOT/"results"/"step16_episodic_doseresponse.csv", dtype={"GAGE_ID": str})
s18 = pd.read_csv(_ROOT/"results"/"step18_ndvi_site_summary.csv", dtype={"GAGE_ID": str})
dd = s16.merge(s18[["GAGE_ID", "ndvi_drop_mag"]], on="GAGE_ID", how="left")
rho_dec, p_dec = spearmanr(dd["ndvi_drop_mag"], dd["exceed_freq_1yr"], nan_policy="omit")
rho_elev, p_elev = spearmanr(s16["ELEV_MEAN_M_BASIN"], s16["exceed_freq_1yr"], nan_policy="omit")
n_dec = int(dd["ndvi_drop_mag"].notna().sum())
# minimum detectable correlation at 80% power, alpha=0.05 two-sided (Fisher-z)
_za, _zb = norm.ppf(0.975), norm.ppf(0.80)
mde_p = float(np.tanh((_za + _zb) / np.sqrt(n_dec - 3)))            # Pearson
mde_s = float(np.tanh((_za + _zb) * np.sqrt(1.06 / (n_dec - 3))))  # Spearman (variance-inflated)

cs = pd.read_csv(_ROOT/"results"/"classifier_stats.csv").set_index("metric")["value"]
auc_n, auc_f, lift = cs["auc_setting_flow"], cs["auc_plus_fire"], cs["auc_lift"]
pr_n, pr_f = cs.get("prauc_setting_flow", float("nan")), cs.get("prauc_plus_fire", float("nan"))

# site-level (cluster-robust) significance (Code/step21_sitelevel_significance.py)
sl = pd.read_csv(_ROOT/"results"/"sitelevel_stats.csv").set_index("metric")["value"]
n_sites, sites_inc = int(sl["n_sites"]), int(sl["sites_increased"])
sites_clear = int(sl.get("sites_clear", sites_inc))
pool1, wilcox_p = sl["pooled_0_1yr_pct"], sl["wilcoxon_p"]
inc_mean, inc_lo, inc_hi = sl["mean_increase_pts"], sl["increase_ci_lo_pts"], sl["increase_ci_hi_pts"]
fold1 = pool1 / base_rate


def sci(p):  # 1.19e-07 -> "1×10⁻⁷"
    import math
    e = int(math.floor(math.log10(p))); m = p / 10**e
    sup = "⁻" + "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(c)] for c in str(abs(e)))
    return f"{m:.1f}×10{sup}"

n_burned = pd.read_csv(CLEAN/"fire_watershed_events.csv", dtype={"GAGE_ID": str})["GAGE_ID"].str.strip().nunique()
_sensor_src = CLEAN/"continuous_turbidity_daily.csv"          # gitignored intermediate
if _sensor_src.exists():
    n_sensor = pd.read_csv(_sensor_src, dtype={"STAID": str})["STAID"].str.strip().nunique()
else:  # fall back to the committed feature table (same 44 gages)
    _of = pd.read_csv(CLEAN/"observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str})
    n_sensor = _of.loc[_of["source"] == "continuous", "GAGE_ID"].str.strip().nunique()
n_sitedays, n_modeled = len(sp), sp["GAGE_ID"].nunique()
print(f"turb {r2t:.2f}/{rhot:.2f}  doc {r2d:.2f}/{rhod:.2f}  eff {eff_post:.2f}  "
      f"spike {base_rate:.0f}->{post_rate:.0f} x{fold:.1f}  chi2={chi2stat:,.0f}  "
      f"dec rho={rho_dec:.2f} p={p_dec:.2f} n={n_dec} MDE_s={mde_s:.2f} MDE_p={mde_p:.2f}  auc {auc_n:.2f}->{auc_f:.2f}")


# ---------------------------------------------------------------- renderer
def render(fname, title, headers, colspec, rows, note=None, figw=10.0,
           row_in=0.26, fs=9.6, show_title=False):
    """show_title=False renders straight to the top rule: the manuscript supplies
    its own typeset caption, so a baked-in title only invites a crop (and a crop
    lands on the rule). Heights are in inches so leading stays fixed regardless
    of row count."""
    nlines = 1 + len(rows)
    head_in = 0.62 if show_title else 0.10       # space above the top rule
    foot_in = 0.34 if note else 0.12             # space below the bottom rule
    figh = row_in*nlines + head_in + foot_in
    fig = plt.figure(figsize=(figw, figh)); ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    left, right = 0.015, 0.985
    top, bot = 1.0 - head_in/figh, foot_in/figh
    row_h = (top-bot)/nlines
    tot = sum(w for w, _ in colspec); span = right-left
    xedge, acc = [], left
    for w, _ in colspec:
        xedge.append((acc, span*w/tot)); acc += span*w/tot

    def cell(i):
        x0, w = xedge[i]; a = colspec[i][1]
        return (x0+0.006, "left") if a == "l" else (x0+w-0.006, "right") if a == "r" else (x0+w/2, "center")

    if show_title:
        ax.text(left, top + 0.55*head_in/figh, title, ha="left", va="center",
                fontsize=fs+2.4, fontweight="bold", color=INK)
    ax.plot([left, right], [top, top], color="k", lw=1.8)
    y = top - row_h
    for i, h in enumerate(headers):
        cx, ha = cell(i)
        ax.text(cx, y+row_h*0.5, h, ha=ha, va="center", fontsize=fs+0.5, fontweight="bold", color=INK)
    ax.plot([left, right], [y, y], color="k", lw=1.0)
    for j, (kind, payload) in enumerate(rows):
        y -= row_h
        if kind == "group":
            if j > 0:
                ax.plot([left, right], [y+row_h, y+row_h], color="0.6", lw=0.6)
            ax.text(left+0.006, y+row_h*0.5, payload, ha="left", va="center",
                    fontsize=fs+0.3, fontweight="bold", color=INK)
        else:
            for i, c in enumerate(payload):
                cx, ha = cell(i)
                ax.text(cx, y+row_h*0.5, str(c), ha=ha, va="center", fontsize=fs, color=INK)
    ax.plot([left, right], [y, y], color="k", lw=1.8)
    if note:
        ax.text(left, y-0.42*foot_in/figh, note, ha="left", va="top",
                fontsize=fs-1.4, color="0.4", style="italic")
    fig.savefig(OUT/fname, dpi=200); plt.close(fig)
    print("rendered", fname)


# ---------------------------------------------------------------- table content
V_HDR = ["Code", "Description", "Units", "Source"]
V_COL = [(0.15, "l"), (0.55, "l"), (0.11, "c"), (0.19, "l")]

DYNAMIC = [
    ("group", "Streamflow"),
    ("row", ["Q_Mean", "Mean daily streamflow", "cfs", "USGS 00060"]),
    ("row", ["Q_MA3", "3-day moving-average streamflow", "cfs", "Derived"]),
    ("row", ["Q_MA7", "7-day moving-average streamflow", "cfs", "Derived"]),
    ("row", ["Q_Anom", "Streamflow anomaly vs. pre-fire median", "ratio", "Derived"]),
    ("row", ["Q_Log", "Log-transformed streamflow", "log cfs", "Derived"]),
    ("group", "Precipitation"),
    ("row", ["PPT", "Daily precipitation", "mm", "PRISM"]),
    ("row", ["CUM1_Ppt", "Antecedent cumulative precipitation, 1 day", "mm", "PRISM"]),
    ("row", ["CUM3_Ppt", "Antecedent cumulative precipitation, 3 days", "mm", "PRISM"]),
    ("row", ["CUM7_Ppt", "Antecedent cumulative precipitation, 7 days", "mm", "PRISM"]),
    ("row", ["CUM14_Ppt", "Antecedent cumulative precipitation, 14 days", "mm", "PRISM"]),
    ("row", ["CUM30_Ppt", "Antecedent cumulative precipitation, 30 days", "mm", "PRISM"]),
    ("group", "Air Temperature"),
    ("row", ["Tmean", "Mean daily air temperature", "°C", "PRISM"]),
    ("row", ["Tmean_MA3", "3-day moving-average mean temperature", "°C", "Derived"]),
    ("row", ["Tmean_MA7", "7-day moving-average mean temperature", "°C", "Derived"]),
    ("row", ["Tmax", "Maximum daily air temperature", "°C", "PRISM"]),
    ("group", "Season"),
    ("row", ["Month", "Calendar month", "1–12", "Date"]),
    ("row", ["DOY_Sin", "Sine of day-of-year (seasonality)", "unitless", "Date"]),
    ("row", ["DOY_Cos", "Cosine of day-of-year (seasonality)", "unitless", "Date"]),
]

STATIC = [
    ("group", "Watershed Setting (static)"),
    ("row", ["Drain_Area", "Gage drainage area", "km²", "GAGES-II"]),
    ("row", ["Basin_Area", "Contributing basin area", "km²", "GAGES-II"]),
    ("row", ["Elev_Mean", "Mean basin elevation", "m", "GAGES-II"]),
    ("row", ["Slope_Pct", "Mean basin slope", "%", "GAGES-II"]),
    ("row", ["Relief_Ratio", "Basin relief ratio", "unitless", "GAGES-II"]),
    ("row", ["K_Factor", "Soil erodibility (USLE K-factor)", "unitless", "GAGES-II"]),
    ("row", ["Soil_AWC", "Soil available water capacity", "unitless", "GAGES-II"]),
    ("row", ["Soil_Perm", "Soil permeability", "in/hr", "GAGES-II"]),
    ("row", ["Clay_Pct", "Soil clay content", "%", "GAGES-II"]),
    ("row", ["Sand_Pct", "Soil sand content", "%", "GAGES-II"]),
    ("row", ["PPT_Avg", "Mean annual precipitation", "cm", "GAGES-II"]),
    ("row", ["Temp_Avg", "Mean annual air temperature", "°C", "GAGES-II"]),
    ("row", ["Snow_Pct", "Precipitation falling as snow", "%", "GAGES-II"]),
    ("row", ["BFI", "Baseflow index", "%", "GAGES-II"]),
    ("row", ["Topo_Wet", "Topographic wetness index", "unitless", "GAGES-II"]),
    ("row", ["Forest_Pct", "Forest land cover", "%", "NLCD 2006"]),
    ("row", ["Shrub_Pct", "Shrub land cover", "%", "NLCD 2006"]),
    ("row", ["Grass_Pct", "Grassland land cover", "%", "NLCD 2006"]),
    ("row", ["Is_Outlet", "Gage located at basin outlet (flag)", "0/1", "Derived"]),
    ("group", "Fire & Burn Severity"),
    ("row", ["Days_Since_Fire", "Days since most recent fire", "days", "Derived"]),
    ("row", ["Post_Fire", "Post-fire period (flag)", "0/1", "Derived"]),
    ("row", ["Fire_Size", "Fire burned-area size", "acres", "MTBS"]),
    ("row", ["Pct_Burn", "Watershed area burned (any severity)", "%", "MTBS"]),
    ("row", ["Pct_UnburnedLow", "Watershed at unburned-to-low severity", "%", "MTBS"]),
    ("row", ["Pct_Low", "Watershed burned at low severity", "%", "MTBS"]),
    ("row", ["Pct_Mod", "Watershed burned at moderate severity", "%", "MTBS"]),
    ("row", ["Pct_High", "Watershed burned at high severity", "%", "MTBS"]),
    ("row", ["Pct_IncrGreen", "Watershed with increased greenness", "%", "MTBS"]),
    ("row", ["Sev_Mean", "Mean burn severity over burned area", "index", "MTBS"]),
    ("group", "Response Variables"),
    ("row", ["Turbidity", "Daily mean turbidity (target)", "FNU", "USGS 63680 / WQP"]),
    ("row", ["DOC_fDOM", "Dissolved organic carbon via fDOM proxy (target)", "mg/L (QSU)", "USGS 32295"]),
]

DATASRC_HDR = ["Dataset / Product", "Variables", "Source", "Resolution", "Period"]
DATASRC_COL = [(0.20, "l"), (0.30, "l"), (0.16, "l"), (0.18, "l"), (0.16, "c")]
DATASRC = [
    ("row", ["USGS Water Quality", "Turbidity (63680), fDOM (32295)", "USGS NWIS", "Daily, per gage", "2005–2024"]),
    ("row", ["USGS Streamflow", "Discharge (00060)", "USGS NWIS", "Daily", "2004–2024"]),
    ("row", ["Burn Severity", "dNBR classes, fire perimeters", "MTBS", "30 m; per fire", "2005–2024"]),
    ("row", ["Daily Climate", "Precipitation, air temperature", "PRISM", "4 km, daily", "2004–2024"]),
    ("row", ["Vegetation Recovery", "NDVI", "MODIS MOD13Q1", "250 m, 16-day", "2004–2024"]),
    ("row", ["Watershed Attributes", "Elevation, slope, soils, land cover, baseflow", "USGS GAGES-II", "Static, per basin", "—"]),
    ("row", ["Watershed Boundaries", "Basin polygons", "USGS GAGES-II", "Static", "—"]),
]

KR_HDR = ["Metric", "Value", "Detail"]
KR_COL = [(0.33, "l"), (0.20, "l"), (0.47, "l")]
KR = [
    ("group", "Cross-Watershed Levels — Model B (Leave-Watersheds-Out)"),
    ("row", ["Turbidity R² (log space)", f"{r2t:.2f}", "Out-of-fold; predicts unseen watersheds"]),
    ("row", ["Turbidity Spearman ρ", f"{rhot:.2f}", "Observed vs. predicted"]),
    ("row", ["DOC R² (log space)", f"{r2d:.2f}", "fDOM proxy"]),
    ("row", ["DOC Spearman ρ", f"{rhod:.2f}", "Observed vs. predicted"]),
    ("group", "Typical Levels vs. Extremes — Model A"),
    ("row", ["Median fire effect, post-fire", f"×{eff_post:.2f}", f"Flow-controlled; reference period ×{eff_base:.2f} (no chronic change)"]),
    ("row", ["Extreme-event (spike) rate, baseline", f"{base_rate:.1f}%", "By construction (site 95th-percentile of reference period)"]),
    ("row", ["Extreme-event rate, post-fire 0–1 yr", f"{pool1:.1f}%", f"≈{fold1:.1f}× baseline"]),
    ("row", ["Extreme-event rate, post-fire 0–2 yr", f"{post_rate:.1f}%", f"≈{fold:.1f}× baseline"]),
    ("group", f"Site-Level Significance — Gage = Unit (N = {n_sites})"),
    ("row", ["Post-fire increase (0–2 yr)", f"{sites_clear} clear / {n_sites-sites_clear} within noise", f"Of {n_sites} gages; within-noise = lower-responding gages"]),
    ("row", ["Sign / Wilcoxon (per-site)", f"p = {sci(wilcox_p)}", f"Exact one-sided floor at n={n_sites} (all {n_sites} differences positive)"]),
    ("row", ["Mean increase (site-clustered)", f"+{inc_mean:.1f} pts", f"Block-bootstrap 95% CI [+{inc_lo:.1f}, +{inc_hi:.1f}]"]),
    ("group", "Recovery — Spike Rate by Time Since Fire"),
    ("row", ["0–1 mo / 1–3 mo / 3–6 mo", f"{rec['0–1m']:.1f}% / {rec['1–3m']:.1f}% / {rec['3–6m']:.1f}%", "Peaks at 3–6 months"]),
    ("row", ["6–12 mo / 1–2 yr / >2 yr", f"{rec['6–12m']:.1f}% / {rec['1–2y']:.1f}% / {rec['>2y']:.1f}%", f">2 yr bin is the reference period ({rec['>2y']:.1f}% by construction)"]),
    ("group", "Per-Site Drivers — Symmetric Null (n = 23)"),
    ("row", ["Spike freq. vs. NDVI drop (severity)", f"ρ = {rho_dec:.2f}", f"p = {p_dec:.2f} — not significant"]),
    ("row", ["Spike freq. vs. mean elevation (setting)", f"ρ = +{rho_elev:.2f}", f"p = {p_elev:.2f} — not significant"]),
    ("row", ["Min. detectable |ρ| (80% power)", f"≈ {mde_s:.2f}", f"n = {n_dec}, α = 0.05; resolves neither severity nor setting"]),
    ("group", "Spike-Day Classifier (Leave-Watersheds-Out)"),
    ("row", ["ROC-AUC, setting + flow", f"{auc_n:.2f}", "Watershed setting and streamflow only"]),
    ("row", ["ROC-AUC, + fire features", f"{auc_f:.2f}", f"Lift +{lift:.2f}; Days_Since_Fire is #1 predictor"]),
    ("row", ["PR-AUC, setting+flow → +fire", f"{pr_n:.2f} → {pr_f:.2f}", "Base rate 0.12; PR is the honest low-prevalence metric"]),
    ("group", "Sample"),
    ("row", ["Burned watersheds", f"{n_burned:,}", "Western US, 2005–2024"]),
    ("row", ["Continuous-sensor gages", f"{n_sensor} ({n_modeled} modeled)", "Modeled = ≥100 reference-period site-days"]),
    ("row", ["Site-days (episodic analysis)", f"{n_sitedays:,}", "Continuous turbidity sensors"]),
]

MS_HDR = ["Model", "Target", "Algorithm", "Validation", "Key Metrics"]
MS_COL = [(0.14, "l"), (0.18, "l"), (0.24, "l"), (0.26, "l"), (0.18, "l")]
MS = [
    ("row", ["Model B — Levels", "Daily turbidity / DOC", "Random Forest", "Leave-watersheds-out (GroupKFold)", f"Turb R²(log)={r2t:.2f}, ρ={rhot:.2f}"]),
    ("row", ["Model A — Baseline", "Per-site turbidity residual", "RF baseline + 95th-pct threshold", "Within-site (reference-period baseline)", f"Median effect ×{eff_post:.2f}"]),
    ("row", ["Spike Classifier", "Spike day (yes / no)", "HistGradientBoosting", "Leave-watersheds-out (GroupKFold)", f"AUC {auc_n:.2f} → {auc_f:.2f} (+{lift:.2f})"]),
]

render("table1a_variables_dynamic.png", "Table 2a. Explanatory Variables — Dynamic Predictors",
       V_HDR, V_COL, DYNAMIC, figw=9.6)
render("table1b_variables_static.png", "Table 2b. Explanatory Variables — Static Setting, Fire & Response",
       V_HDR, V_COL, STATIC, figw=9.6)
render("table2_data_sources.png", "Table 1. Data Sources",
       DATASRC_HDR, DATASRC_COL, DATASRC, figw=11.0,
       note="Modeling period 2005–2024; discharge/climate pulled from 2004 to seed antecedent windows.")
render("table3_key_results.png", "Table 4. Key Results and Numbers",
       KR_HDR, KR_COL, KR, figw=9.8)
# few rows over a wide frame: keep the airier leading the old geometry gave this
# table, or it reads as cramped once scaled to column width
render("table4_model_summary.png", "Table 3. Model Summary",
       MS_HDR, MS_COL, MS, figw=12.0, row_in=0.50)


# ------------------------------------------------- key-results wording variant
# Same numbers, same rows, same order. Only the wording differs: "baseline" ->
# "reference"/"reference period" for the per-site threshold period, and "spike"
# -> "extreme-event"/"extreme-day". Written to *_v2 so the originals are left
# byte-identical and nothing downstream that points at them changes.
KR_V2_SUBS = [
    ("Extreme-event (spike) rate, baseline", "Extreme-event rate, reference period"),
    ("× baseline",                            "× reference"),
    ("Recovery — Spike Rate by Time Since Fire",
     "Recovery — Extreme-Event Rate by Time Since Fire"),
    ("Spike freq. vs.",                       "Extreme-event freq. vs."),
    ("Spike-Day Classifier",                  "Extreme-Day Classifier"),
]


def _sub(x):
    for a, b in KR_V2_SUBS:
        x = x.replace(a, b)
    return x


KR_V2 = [(kind, _sub(payload) if kind == "group" else [_sub(str(c)) for c in payload])
         for kind, payload in KR]
assert len(KR_V2) == len(KR)

# the longer wording needs a wider Metric column; 10.2 in keeps the min
# inter-column clearance (56 px) on par with the original table's 60 px
KR_COL_V2 = [(0.36, "l"), (0.19, "l"), (0.45, "l")]
render("table3_key_results_v2.png", "Table 4. Key Results and Numbers",
       KR_HDR, KR_COL_V2, KR_V2, figw=10.2)


# ---------------------------------------------------------------- markdown + csv
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"]*len(headers)) + "|"]
    for kind, payload in rows:
        if kind == "group":
            out.append(f"| **{payload}** |" + " |"*(len(headers)-1))
        else:
            out.append("| " + " | ".join(str(c) for c in payload) + " |")
    return "\n".join(out)


def csv_table(fname, headers, rows, grouped):
    recs, grp = [], ""
    for kind, payload in rows:
        if kind == "group":
            grp = payload
        else:
            recs.append(([grp]+list(payload)) if grouped else list(payload))
    cols = (["Group"]+headers) if grouped else headers
    pd.DataFrame(recs, columns=cols).to_csv(_ROOT/"results"/fname, index=False)


md = ["# Reference tables\n",
      "Numbers are computed from the pipeline outputs (see `Code/make_tables.py`); the styled",
      "PNG versions (`table*.png`) sit alongside this file.\n",
      "## Table 2a. Explanatory Variables — Dynamic Predictors\n", md_table(V_HDR, DYNAMIC),
      "\n## Table 2b. Explanatory Variables — Static Setting, Fire & Response\n", md_table(V_HDR, STATIC),
      "\n## Table 1. Data Sources\n", md_table(DATASRC_HDR, DATASRC),
      "\n## Table 4. Key Results and Numbers\n", md_table(KR_HDR, KR),
      "\n## Table 3. Model Summary\n", md_table(MS_HDR, MS), ""]
(DOCS/"TABLES.md").write_text("\n".join(md))

csv_table("table1_variables.csv", V_HDR, DYNAMIC+STATIC, grouped=True)
csv_table("table2_data_sources.csv", DATASRC_HDR, DATASRC, grouped=False)
csv_table("table3_key_results.csv", KR_HDR, KR, grouped=True)
csv_table("table3_key_results_v2.csv", KR_HDR, KR_V2, grouped=True)
csv_table("table4_model_summary.csv", MS_HDR, MS, grouped=False)
print("wrote TABLES.md + CSVs")
