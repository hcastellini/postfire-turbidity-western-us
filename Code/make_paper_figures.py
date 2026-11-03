"""
Publication figures for the post-wildfire water-quality paper.
Renders finished PNGs into figures/paper/. Uses sklearn (no shap).

Fig 1  study-area map (scope + sampling limitation)
Fig 2  Model B: levels predictable, fire ranks low (pred-vs-actual + importance)
Fig 3  recovery-decay with Wilson 95% CIs + n per bin (headline, causal)
Fig 4  symmetric null (no dose-response; n,p shown) + setting-space
Fig 5  spike prediction: two ROC curves (setting+flow vs +fire) + importance
Fig 6  predictions vs real events (example gage time series)
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from _repo import ROOT as _ROOT
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.inspection import permutation_importance

plt.rcParams.update({"savefig.dpi": 200, "font.size": 11, "axes.titlesize": 12,
                     "axes.labelsize": 11, "legend.fontsize": 9})
BASE = _ROOT
CLEAN, OUT = BASE / "data", BASE / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
GCSV = CLEAN / "gagesii"

DYNAMIC = ["discharge_cfs","Q_ma3","Q_ma7","Q_anom","log_Q","ppt","cum_ppt_1",
           "cum_ppt_3","cum_ppt_7","cum_ppt_14","cum_ppt_30","tmean","tmean_ma3",
           "tmean_ma7","tmax","month","doy_sin","doy_cos"]
FIRE = ["days_since_fire","post_fire","burnbndac_acres","pct_unburned_low","pct_low",
        "pct_moderate","pct_high","pct_incr_green","pct_burned_any","sev_mean_burned"]
RECOVER, MINBASE = 730, 100
FIRERED, FLOWBLUE = "#c0392b", "#2c7fb8"

# Tidy publication codes (defined in the Explanatory Variables table). Charts use
# these; figures <-> table stay in sync. Keep identical to Code/make_tables.py::CODES.
CODES = {
    "discharge_cfs": "Q_Mean", "Q_ma3": "Q_MA3", "Q_ma7": "Q_MA7", "Q_anom": "Q_Anom",
    "log_Q": "Q_Log", "ppt": "PPT", "cum_ppt_1": "CUM1_Ppt", "cum_ppt_3": "CUM3_Ppt",
    "cum_ppt_7": "CUM7_Ppt", "cum_ppt_14": "CUM14_Ppt", "cum_ppt_30": "CUM30_Ppt",
    "tmean": "Tmean", "tmean_ma3": "Tmean_MA3", "tmean_ma7": "Tmean_MA7", "tmax": "Tmax",
    "month": "Month", "doy_sin": "DOY_Sin", "doy_cos": "DOY_Cos",
    "days_since_fire": "Days_Since_Fire", "post_fire": "Post_Fire", "burnbndac_acres": "Fire_Size",
    "pct_unburned_low": "Pct_UnburnedLow", "pct_low": "Pct_Low", "pct_moderate": "Pct_Mod",
    "pct_high": "Pct_High", "pct_incr_green": "Pct_IncrGreen", "pct_burned_any": "Pct_Burn",
    "sev_mean_burned": "Sev_Mean", "basin_area_km2": "Basin_Area", "DRAIN_SQKM": "Drain_Area",
    "ELEV_MEAN_M_BASIN": "Elev_Mean", "RRMEAN": "Relief_Ratio", "SLOPE_PCT": "Slope_Pct",
    "AWCAVE": "Soil_AWC", "PERMAVE": "Soil_Perm", "CLAYAVE": "Clay_Pct", "SANDAVE": "Sand_Pct",
    "KFACT_UP": "K_Factor", "PPTAVG_BASIN": "PPT_Avg", "T_AVG_BASIN": "Temp_Avg",
    "SNOW_PCT_PRECIP": "Snow_Pct", "BFI_AVE": "BFI", "TOPWET": "Topo_Wet",
    "FORESTNLCD06": "Forest_Pct", "SHRUBNLCD06": "Shrub_Pct", "GRASSNLCD06": "Grass_Pct",
    "is_outlet": "Is_Outlet",
}
def vcode(f): return CODES.get(f, f)


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h


def label_spikes(df):
    """per-site flow/weather baseline -> spike flag + days_since_fire (pooled)."""
    feats = [c for c in DYNAMIC if c in df.columns]
    parts = []
    for gid, g in df.groupby("GAGE_ID"):
        g = g.reset_index(drop=True)
        base = (g["post_fire"] == 0) | (g["days_since_fire"] > RECOVER)
        if base.sum() < MINBASE: continue
        y = np.log1p(g["value"].clip(lower=0))
        pipe = Pipeline([("i", SimpleImputer(strategy="median")),
                         ("rf", RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                                      max_features="sqrt", random_state=42, n_jobs=-1))])
        pipe.fit(g.loc[base, feats], y[base])
        resid = y - pipe.predict(g[feats])
        g["resid"] = resid
        g["spike"] = (resid > resid[base].quantile(0.95)).astype(int)
        g["is_base"] = base.values
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- Fig 1
def fig1_map():
    import geopandas as gpd
    ev = pd.read_csv(CLEAN/"fire_watershed_events.csv", dtype={"GAGE_ID": str})
    bid = pd.read_csv(GCSV/"conterm_basinid.txt", dtype={"STAID": str}, encoding="latin-1",
                      usecols=["STAID","LAT_GAGE","LNG_GAGE","DRAIN_SQKM"])
    bid["STAID"] = bid["STAID"].str.strip()
    burned = set(ev["GAGE_ID"].str.strip())
    _src = CLEAN/"continuous_turbidity_daily.csv"          # gitignored intermediate
    if _src.exists():
        cont = set(pd.read_csv(_src, dtype={"STAID":str})["STAID"].str.strip())
    else:  # fall back to the committed feature table (same 44 gages)
        _of = pd.read_csv(CLEAN/"observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str}, low_memory=False)
        cont = set(_of.loc[_of["source"] == "continuous", "GAGE_ID"].str.strip())
    b = bid[bid["STAID"].isin(burned)].dropna(subset=["LAT_GAGE","LNG_GAGE"])
    c = b[b["STAID"].isin(cont)]
    # equal-area (Albers CONUS, EPSG:5070): states + gage points
    states = gpd.read_file(CLEAN/"us_states.geojson")
    states = states[~states["name"].isin(["Alaska","Hawaii","Puerto Rico"])].to_crs(5070)
    gb = gpd.GeoDataFrame(b, geometry=gpd.points_from_xy(b.LNG_GAGE, b.LAT_GAGE), crs=4326).to_crs(5070)
    gc = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c.LNG_GAGE, c.LAT_GAGE), crs=4326).to_crs(5070)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    states.plot(ax=ax, facecolor="0.96", edgecolor="0.7", linewidth=0.6, zorder=0)
    ax.scatter(gb.geometry.x, gb.geometry.y, s=11, c="0.55", alpha=0.7,
               label=f"Burned Watersheds (n={len(b)})", zorder=2)
    sc = ax.scatter(gc.geometry.x, gc.geometry.y, s=45+30*np.log10(c["DRAIN_SQKM"].clip(1)),
                    c=np.log10(c["DRAIN_SQKM"].clip(1)), cmap="viridis", edgecolor="k",
                    linewidth=0.5, marker="^", label=f"Continuous-Sensor Gages (n={len(c)})", zorder=3)
    # zoom to the sampled region (western US) with a little padding
    xmin, ymin, xmax, ymax = gb.total_bounds
    px, py = (xmax-xmin)*0.06, (ymax-ymin)*0.06
    ax.set_xlim(xmin-px, xmax+px); ax.set_ylim(ymin-py, ymax+py)
    cb = plt.colorbar(sc, ax=ax, shrink=0.75); cb.set_label("Log₁₀ Drainage Area (km²)")
    ax.set_aspect("equal")
    # latitude/longitude graticule (AGU requires lat/lon on maps). Lines are drawn
    # in geographic coordinates and projected, so they curve correctly in Albers.
    from pyproj import Transformer
    to_aea = Transformer.from_crs(4326, 5070, always_xy=True)
    xlo, xhi = ax.get_xlim(); ylo, yhi = ax.get_ylim()
    for lon in range(-125, -99, 5):                       # meridians
        lats = np.linspace(20, 55, 400); xs, ys = to_aea.transform(np.full_like(lats, lon), lats)
        ax.plot(xs, ys, color="0.55", lw=0.5, ls=(0, (2, 2)), zorder=1)
        xb = np.interp(ylo, ys, xs)
        if xlo <= xb <= xhi:
            ax.text(xb, ylo - (yhi-ylo)*0.012, f"{-lon}°W", ha="center", va="top", fontsize=8.5, color="0.3")
    for lat in range(30, 51, 5):                          # parallels
        lons = np.linspace(-140, -85, 600); xs, ys = to_aea.transform(lons, np.full_like(lons, lat))
        ax.plot(xs, ys, color="0.55", lw=0.5, ls=(0, (2, 2)), zorder=1)
        yl = np.interp(xlo, xs, ys)
        if ylo <= yl <= yhi:
            ax.text(xlo - (xhi-xlo)*0.012, yl, f"{lat}°N", ha="right", va="center", fontsize=8.5, color="0.3")
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color("0.6"); sp.set_linewidth(0.6)
    ax.set_title("Study Area: Burned Watersheds and Continuous-Sensor Gages")
    ax.legend(loc="lower left", framealpha=0.9, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT/"fig1_study_area.png"); plt.close(fig)
    print("fig1 ok")


# ---------------------------------------------------------------- Fig 2
def fig2_modelB(df):
    oof = pd.read_csv(BASE/"results"/"modelB_oof_turbidity.csv")
    y, p = oof["value"].values, oof["predicted"].clip(lower=0).values
    ly, lp = np.log1p(y), np.log1p(p)
    r2 = 1 - np.sum((ly-lp)**2)/np.sum((ly-ly.mean())**2)
    rho = spearmanr(y, p).correlation
    # importance: RF on a subsample, force fire feats onto the chart
    feats = [c for c in DYNAMIC+FIRE+["basin_area_km2","DRAIN_SQKM","ELEV_MEAN_M_BASIN",
             "SLOPE_PCT","KFACT_UP","PPTAVG_BASIN","FORESTNLCD06","is_outlet"] if c in df.columns]
    s = df.sample(min(30000, len(df)), random_state=0)
    imp = Pipeline([("i", SimpleImputer(strategy="median")),
                    ("rf", RandomForestRegressor(n_estimators=120, min_samples_leaf=5,
                                                 max_features="sqrt", random_state=0, n_jobs=-1))])
    imp.fit(s[feats], np.log1p(s["value"].clip(lower=0)))
    fi = pd.Series(imp.named_steps["rf"].feature_importances_, index=feats)
    top = fi.sort_values(ascending=False).head(10)
    forced = [f for f in ["days_since_fire","pct_high","pct_burned_any"] if f not in top.index]
    show = pd.concat([top, fi[forced]]).sort_values()

    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
    blues_dark = LinearSegmentedColormap.from_list("BluesDark", plt.cm.Blues(np.linspace(0.30, 1.0, 256)))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    a1.hexbin(y+1, p+1, gridsize=45, xscale="log", yscale="log", cmap=blues_dark, bins="log", mincnt=1)
    lim = [1, max(y.max(), p.max())+1]; a1.plot(lim, lim, "r--", lw=1)
    a1.set_xlabel("Observed Turbidity + 1 (FNU)"); a1.set_ylabel("Predicted + 1 (FNU)")
    a1.set_title(f"(a) Predicted vs. Observed Turbidity\nR²(log)={r2:.2f}, Spearman={rho:.2f}")
    colors = [FIRERED if f in FIRE else FLOWBLUE for f in show.index]
    a2.barh([vcode(f) for f in show.index], show.values, color=colors)
    a2.set_xlabel("Random-Forest Feature Importance")
    a2.set_title("(b) Feature Importance for Turbidity Levels")
    a2.legend(handles=[Patch(color=FLOWBLUE, label="Watershed Setting & Flow"),
                       Patch(color=FIRERED, label="Fire Features")],
              loc="lower right", fontsize=9, framealpha=0.9)
    fig.tight_layout(); fig.savefig(OUT/"fig2_modelB_levels.png"); plt.close(fig)
    print("fig2 ok")


# ---------------------------------------------------------------- Fig 3
def fig3_recovery(sp):
    bins = [-1,30,90,180,365,730,1e9]; labs = ["0–30","31–90","91–180","181–365","1–2 yr",">2 yr"]
    post = sp[sp["days_since_fire"] >= 0].copy()
    post["b"] = pd.cut(post["days_since_fire"], bins, labels=labs)
    g = post.groupby("b")["spike"].agg(["sum","size","mean"])
    los, his = zip(*[wilson(r["sum"], r["size"]) for _, r in g.iterrows()])
    his = np.array(his); los = np.array(los)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(g))
    ax.bar(x, g["mean"]*100, color=FLOWBLUE,
           yerr=[ (g["mean"]-los)*100, (his-g["mean"])*100 ],
           capsize=4, error_kw={"lw":1.2})
    ax.axhline(5, color="k", ls="--", lw=1, label="Baseline Spike Rate (5%)")
    # n labels in a clean row above the tallest bar (no overlap with data)
    top = (his*100).max()
    ax.set_ylim(0, top*1.22)
    for i, (_, r) in enumerate(g.iterrows()):
        ax.text(i, top*1.08, f"n={int(r['size']):,}", ha="center", va="bottom", fontsize=8, color="0.35")
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_xlabel("Days Since Fire"); ax.set_ylabel("Turbidity-Spike Rate (%)")
    ax.set_title("Post-Fire Turbidity-Spike Rate by Time Since Fire\n"
                 "(Error Bars = Wilson 95% CI; n per Bin Above)")
    ax.legend(loc="upper right"); fig.tight_layout()
    fig.savefig(BASE/"figures"/"diagnostics"/"fig3_recovery_decay.png"); plt.close(fig)
    print("fig3 ok")


# -------------------------------------------------- levels vs extremes (thesis)
def fig_levels_vs_extremes(sp):
    """Same data, two ways. (a) The FLOW-CONTROLLED fire effect (observed ÷
    baseline-expected turbidity): its median sits at ×1, i.e. typical levels do
    not move. (b) The extreme-event (spike) rate multiplies. Central contrast.
    Using raw turbidity here would be misleading — post-fire windows differ in
    flow, so the residual (Model-A) effect is the honest 'typical level'."""
    pre = sp[sp["is_base"]]
    post = sp[(sp["days_since_fire"] >= 0) & (sp["days_since_fire"] <= RECOVER)]
    eb, ep = np.exp(pre["resid"]).to_numpy(), np.exp(post["resid"]).to_numpy()
    med_base, med_post = float(np.median(eb)), float(np.median(ep))
    xlabs = ["Reference", "Post-Fire\n(0–2 yr)"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5))
    # (a) flow-controlled effect as box plots (box = IQR, whiskers = 5th–95th pct)
    bp = a1.boxplot([eb, ep], positions=[0, 1], widths=0.5, whis=(5, 95),
                    showfliers=False, patch_artist=True,
                    medianprops=dict(color="k", lw=1.6))
    for patch, col in zip(bp["boxes"], ["0.6", FIRERED]):
        patch.set_facecolor(col); patch.set_alpha(0.55); patch.set_edgecolor("k")
    for i, (m, col) in enumerate(zip([med_base, med_post], ["0.35", FIRERED])):
        a1.text(i + 0.30, 0.78, "×%.2f" % m, va="center", ha="left", fontsize=9, color=col, fontweight="bold")
    a1.axhline(1.0, color="k", ls="--", lw=1)
    a1.set_yscale("log"); a1.set_ylim(1/3.3, 3.3); a1.minorticks_off()
    a1.set_yticks([0.5, 1, 2]); a1.set_yticklabels(["0.5", "1", "2"])  # plain, symmetric around 1
    a1.set_xlim(-0.6, 1.9); a1.set_xticks([0, 1]); a1.set_xticklabels(xlabs)
    a1.set_ylabel("Fire Effect  (Observed ÷ Flow-Expected Turbidity)")
    a1.set_title("(a) Typical Turbidity Levels (Flow-Controlled)")
    a1.text(0.02, 0.02, "Box = IQR · Whiskers = 5–95%", transform=a1.transAxes,
            fontsize=9, color="#222222", va="bottom")
    # (b) extreme-event (spike) rate — pooled day-level rate with Wilson 95% CIs
    rates = [pre["spike"].mean(), post["spike"].mean()]
    ks, ns = [pre["spike"].sum(), post["spike"].sum()], [len(pre), len(post)]
    ci = [wilson(k, n) for k, n in zip(ks, ns)]
    err = [[(rates[i]-ci[i][0])*100 for i in range(2)], [(ci[i][1]-rates[i])*100 for i in range(2)]]
    a2.bar([0, 1], [r*100 for r in rates], color=["0.6", FIRERED], width=0.6,
           yerr=err, capsize=6, error_kw={"lw": 1.3, "ecolor": "0.15"})
    for i, r in enumerate(rates):
        a2.text(i, r*100 + err[1][i] + max(rates)*100*0.02, "%.1f%%" % (r*100), ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=("0.35" if i == 0 else FIRERED))
    a2.set_xticks([0, 1]); a2.set_xticklabels(xlabs)
    a2.set_ylim(0, max(rates)*100*1.18)
    a2.set_ylabel("Extreme-Turbidity (Spike) Rate (%)")
    a2.set_title("(b) Extreme-Event (Spike) Rate: Reference vs. Post-Fire")
    a2.text(0.02, 0.02, "Error Bars = Wilson 95% CI", transform=a2.transAxes,
            fontsize=9, color="#222222", va="bottom")
    fold = rates[1] / max(rates[0], 1e-9)
    fig.tight_layout(); fig.savefig(OUT/"fig_levels_vs_extremes.png"); plt.close(fig)
    # export headline numbers so the graphical abstract stays consistent
    pd.DataFrame({"metric": ["median_effect_base","median_effect_post","baseline_rate_pct",
                             "post_rate_pct","fold"],
                  "value": [med_base, med_post, rates[0]*100, rates[1]*100, fold]}
                 ).to_csv(_ROOT/"results"/"headline_stats.csv", index=False)
    print("fig levels-vs-extremes ok")


# ---------------------------------------------------------------- Fig 4
def fig5_symmetric_null(df, mde=False, v2=False):
    """mde=True overlays the minimum-detectable-effect wedge on panel (a).
    v2=True swaps the "spike" vocabulary for the "extreme-turbidity" wording.
    Either flag writes a SEPARATE file; the data plotted is identical."""
    FREQ = "Extreme-Turbidity Frequency (%)" if v2 else "Spike Frequency (%)"
    PANEL_A = ("(a) Extreme-Turbidity Frequency vs. Vegetation Loss" if v2
               else "(a) Spike Frequency vs. Vegetation Loss")
    PANEL_B = ("(b) Extreme-Turbidity Frequency Across Watershed Settings" if v2
               else "(b) Spike Frequency Across Watershed Settings")
    s16 = pd.read_csv(BASE/"results"/"step16_episodic_doseresponse.csv", dtype={"GAGE_ID": str})
    s18 = pd.read_csv(BASE/"results"/"step18_ndvi_site_summary.csv", dtype={"GAGE_ID": str})
    ppt = df.groupby("GAGE_ID")["PPTAVG_BASIN"].first().rename("PPTAVG").reset_index()
    d = s16.merge(s18[["GAGE_ID","ndvi_drop_mag"]], on="GAGE_ID", how="left").merge(ppt, on="GAGE_ID", how="left")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    # panel a: no dose-response
    x, yy = d["ndvi_drop_mag"], d["exceed_freq_1yr"]*100
    rho, pval = spearmanr(x, yy, nan_policy="omit")
    a1.scatter(x, yy, s=45, edgecolor="k", linewidth=0.4, color="0.4")
    a1.axhline(5, color="r", ls="--", lw=1, label="Reference (5.0%)")
    if mde:
        # Wedge of monotonic trends too weak for this sample to resolve. The MDE is
        # computed exactly as in make_tables.py / 2.8 (Fisher z, alpha=0.05 two-sided,
        # 80% power, Spearman variance inflation 1.06), then converted to a slope via
        # b = rho * sy/sx about the centroid. Pearson geometry, hence "approximate".
        from scipy.stats import norm as _norm
        ok = x.notna() & yy.notna()
        xv, yv = x[ok].to_numpy(), yy[ok].to_numpy()
        nn = len(xv)
        _za, _zb = _norm.ppf(0.975), _norm.ppf(0.80)
        rho_mde = float(np.tanh((_za + _zb) * np.sqrt(1.06 / (nn - 3))))
        b = rho_mde * yv.std(ddof=1) / xv.std(ddof=1)
        xg = np.linspace(xv.min(), xv.max(), 100)
        lo = yv.mean() - b*(xg - xv.mean()); hi = yv.mean() + b*(xg - xv.mean())
        a1.fill_between(xg, lo, hi, color="#2c7fb8", alpha=0.12, lw=0, zorder=0,
                        label=f"|ρ| < {rho_mde:.2f}: below detection (n = {nn}, 80% power)")
        a1.plot(xg, lo, color="#2c7fb8", lw=0.9, ls=":", zorder=0)
        a1.plot(xg, hi, color="#2c7fb8", lw=0.9, ls=":", zorder=0)
    a1.set_xlabel("Post-Fire NDVI Drop (Vegetation Lost)"); a1.set_ylabel(FREQ)
    a1.set_title(f"{PANEL_A}\nSpearman ρ={rho:.2f}, p={pval:.2f}, n={x.notna().sum()}")
    # panel b: setting-space
    sc = a2.scatter(d["ELEV_MEAN_M_BASIN"], d["PPTAVG"], s=30+d["exceed_freq_1yr"]*350,
                    c=d["exceed_freq_1yr"]*100, cmap="magma_r", edgecolor="k", linewidth=0.4)
    cb = plt.colorbar(sc, ax=a2, shrink=0.85); cb.set_label(FREQ)
    a2.set_xlabel("Mean Basin Elevation (m)"); a2.set_ylabel("Mean Annual Precip (cm; Low = Arid)")
    a2.set_title(PANEL_B)
    a1.legend(fontsize=8, loc="upper right")
    out = "fig5_symmetric_null%s%s.png" % ("_v2" if v2 else "", "_mde" if mde else "")
    fig.tight_layout(); fig.savefig(OUT/out); plt.close(fig)
    print("fig5 symmetric-null ok ->", out)


# ---------------------------------------------------------------- Fig 5 + 6 (shared CV)
def spike_cv(sp):
    feats_all = [c for c in sp.columns if c not in
                 {"GAGE_ID","site_id","date","value","source","fire_year","fire_ig_date",
                  "spike","is_base","resid"} and pd.api.types.is_numeric_dtype(sp[c])]
    feats_no = [c for c in feats_all if c not in FIRE]
    y, groups = sp["spike"].values, sp["GAGE_ID"].values
    def run(feats):
        oof = np.full(len(sp), np.nan); fold_auc, curves = [], []
        grid = np.linspace(0, 1, 100)
        for tr, te in GroupKFold(5).split(sp[feats], y, groups):
            clf = Pipeline([("i", SimpleImputer(strategy="median")),
                            ("c", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                  max_features="sqrt", random_state=42, n_jobs=-1))])
            clf.fit(sp[feats].iloc[tr], y[tr])
            pr = clf.predict_proba(sp[feats].iloc[te])[:, 1]; oof[te] = pr
            fpr, tpr, _ = roc_curve(y[te], pr); curves.append(np.interp(grid, fpr, tpr))
            fold_auc.append(roc_auc_score(y[te], pr))
        return oof, roc_auc_score(y, oof), grid, np.array(curves), np.array(fold_auc)
    return run(feats_no), run(feats_all), feats_all


def fig5_roc(no, full):
    (oof_n, auc_n, grid, cn, fa_n) = no
    (oof_f, auc_f, _, cf, fa_f) = full
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    for c, curves, auc, fa, lab in [(FLOWBLUE, cn, auc_n, fa_n, "setting+flow"),
                                    (FIRERED, cf, auc_f, fa_f, "+ fire features")]:
        m = curves.mean(0); sd = curves.std(0)
        a1.plot(grid, m, color=c, lw=2, label=f"{lab}: AUC={auc:.2f}")
        a1.fill_between(grid, np.clip(m-sd,0,1), np.clip(m+sd,0,1), color=c, alpha=0.2)
    a1.plot([0,1],[0,1],"k--",lw=1); a1.set_xlabel("false-positive rate"); a1.set_ylabel("true-positive rate")
    a1.set_title("(a) Predicting spike days at unseen watersheds\n(band = CV-fold spread)")
    a1.legend(loc="lower right")
    return fig, a2   # a2 filled by fig5b below


def fig5b_importance(sp, feats_all, ax, fig):
    y = sp["spike"].values
    clf = Pipeline([("i", SimpleImputer(strategy="median")),
                    ("c", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                          max_features="sqrt", random_state=42, n_jobs=-1))]).fit(sp[feats_all], y)
    s = sp.sample(min(4000, len(sp)), random_state=0)
    pi = permutation_importance(clf, s[feats_all], s["spike"], n_repeats=5, random_state=0,
                                scoring="roc_auc", n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=feats_all).sort_values().tail(12)
    ax.barh(imp.index, imp.values, color=[FIRERED if f in FIRE else FLOWBLUE for f in imp.index])
    ax.set_xlabel("permutation importance (AUC drop)")
    ax.set_title("(b) days_since_fire dominates (red = fire)")
    fig.tight_layout(); fig.savefig(OUT/"fig5_roc_importance.png"); plt.close(fig)
    print("fig5 ok")


def fig6_events(sp, oof_full):
    sp = sp.copy(); sp["proba"] = oof_full
    sp["date"] = pd.to_datetime(sp["date"])
    # pick the site with the most post-fire spike days (clear signal)
    cand = sp[(sp["days_since_fire"] >= 0) & (sp["days_since_fire"] <= 365)]
    gid = cand.groupby("GAGE_ID")["spike"].sum().idxmax()
    g = sp[sp["GAGE_ID"] == gid].sort_values("date")
    ig = g.loc[g["days_since_fire"] == g[g["days_since_fire"] >= 0]["days_since_fire"].min(), "date"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.semilogy(g["date"], g["value"]+1, color="0.5", lw=0.7, label="observed turbidity")
    sk = g[g["spike"] == 1]
    ax.scatter(sk["date"], sk["value"]+1, s=14, color=FIRERED, zorder=3, label="observed spike day")
    ax2 = ax.twinx()
    ax2.plot(g["date"], g["proba"], color=FLOWBLUE, lw=1.1, alpha=0.8, label="predicted spike prob.")
    ax2.set_ylabel("predicted spike probability", color=FLOWBLUE); ax2.set_ylim(0, 1)
    for d in ig.unique():
        ax.axvline(pd.Timestamp(d), color="green", ls="--", lw=1.3)
    ax.axvline(pd.Timestamp(ig.iloc[0]), color="green", ls="--", lw=1.3, label="fire date")
    ax.set_ylabel("turbidity + 1 (FNU)"); ax.set_xlabel("date")
    ax.set_title(f"Predictions vs. real events — gage {gid}")
    l1, la1 = ax.get_legend_handles_labels(); l2, la2 = ax2.get_legend_handles_labels()
    ax.legend(l1+l2, la1+la2, loc="upper left", framealpha=0.9, fontsize=8)
    fig.tight_layout(); fig.savefig(BASE/"figures"/"diagnostics"/"fig6_prediction_vs_events.png"); plt.close(fig)
    print(f"fig6 ok (gage {gid})")


def main():
    df = pd.read_csv(CLEAN/"observation_features_turbidity.csv.gz", dtype={"GAGE_ID": str})
    df["days_since_fire"] = pd.to_numeric(df["days_since_fire"], errors="coerce")
    cont = df[df["source"] == "continuous"].copy()
    for fn, args in [(fig1_map, ()), (fig2_modelB, (df,)), (fig5_symmetric_null, (df,))]:
        try: fn(*args)
        except Exception as e: print(f"{fn.__name__} FAILED: {type(e).__name__}: {e}")
    print("labeling spikes (per-site baselines)...")
    sp = label_spikes(cont)
    print(f"  pooled {len(sp):,} site-days, {sp['GAGE_ID'].nunique()} sites")
    for fn in (fig3_recovery, fig_levels_vs_extremes):
        try: fn(sp)
        except Exception as e: print(f"{fn.__name__} FAILED: {type(e).__name__}: {e}")
    # NOTE: Fig 5 comes from make_figs56_hgb.py (HistGradientBoosting, AUC 0.57/0.71)
    # and Fig 6 from fix_fig6_v2.py (worked example). This script no longer renders
    # them so the canonical versions are not overwritten.
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
