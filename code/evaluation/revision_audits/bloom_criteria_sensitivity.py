"""
bloom_criteria_sensitivity.py

Sensitivity of modelled spring bloom timing, and of its agreement with the satellite-derived
series of Suchy et al. (2022), to the bloom-detection criteria (2003-2016).

Varied:
  threshold factor   : multiple of the annual median that defines the bloom threshold
  persistence factor : fraction of the threshold that later outputs must stay above
  persistence rule   : 'pairs' (mean of next two outputs, or of the two after; helpers_cartopy.find_bloom_doy)
                       '2of4'  (at least two of the next four outputs; ecosim_eval_4_bloom_timing.find_bloom_doy)
  baseline window    : 'full' (median over the calendar year) or 'feb-nov' (median and search limited to
                       days 41-320, the season with satellite data)
  series             : Ecospace over SGC4 (cells at the C09 station; region used for the published result),
                       Ecospace over SGC2 (polygon approximating the Suchy et al. analysis area), Ecosim

Category agreement is reported two ways:
  cat_code : as computed by the evaluation scripts (satellite classes as listed there, with day 68 in 2004
             classed as average; model classes with a +/-1.5 d margin, otherwise 'cusp')
  cat_text : early <= day 68, late >= day 108, applied to both series without a margin

Outputs
  eval/tables/ecospace_bloom_criteria_sensitivity_SC300.csv
  eval/figs/ecospace_SC300_bloom_criteria_sensitivity.png
  bloom_criteria_sensitivity_results.txt (this folder)
"""
import os
import itertools
import numpy as np
import pandas as pd
import xarray as xr
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ROOT = os.path.normpath(os.path.join(REPO, "..", "SOGEM-LTL-data", "data"))
POLY = os.path.join(ROOT, "reference", "analysis_domains_suchy.yml")
ESP = os.path.join(ROOT, "model_out_prepped", "ecospace_SC300_1978-2018.nc")
ESIM = os.path.join(REPO, "eval", "tables", "ecosim_SC300_onerun_B_dates_seasons_nutrients.csv")
OUT_CSV = os.path.join(REPO, "eval", "tables", "ecospace_bloom_criteria_sensitivity_SC300.csv")
OUT_FIG = os.path.join(REPO, "eval", "figs", "ecospace_SC300_bloom_criteria_sensitivity.png")
OUT_TXT = os.path.join(HERE, "bloom_criteria_sensitivity_results.txt")

YEARS = np.arange(2003, 2017)
SUCHY_DOY = np.array([100, 68, 50, 83, 115, 115, 100, 100, 92, 88, 92, 92, 55, 77])
# satellite classes as listed in the evaluation scripts
SUCHY_CAT_CODE = ["avg", "avg", "early", "avg", "late", "late", "avg", "avg", "avg", "avg", "avg", "avg",
                  "early", "avg"]
EARLY, LATE = 68, 108
PP = ["PP1-DIA", "PP2-NAN", "PP3-PIC"]
ESIM_COLS = ["17", "18", "19"]

THRESHOLDS = [0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25]
SUBS = [0.5, 0.7, 0.9]
RULES = ["pairs", "2of4"]
WINDOWS = ["full", "feb-nov"]
WIN_DOY = (41, 320)

# published settings: (series, rule) -> expected (r, MAE, bias, cat_code)
PUBLISHED = {"Ecospace SGC4": ("pairs", 0.76, 10.5, 1.4, 13),
             "Ecosim": ("2of4", 0.65, 12.9, -6.4, 10)}

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def load_series():
    """Returns dict name -> pd.Series of total phytoplankton biomass (3-day outputs, 2003-2016)."""
    polys = {k: Path(np.asarray(v)) for k, v in yaml.safe_load(open(POLY))["polygon_coords"].items()}
    ds = xr.open_dataset(ESP)
    lat, lon, dep = ds.lat.values, ds.lon.values, ds.depth.values
    sub = ds.sel(time=slice(str(YEARS[0]), str(YEARS[-1])))
    tot = sum(sub[g] for g in PP).values
    t = pd.DatetimeIndex(sub.time.values)
    out, ncell = {}, {}
    for reg in ("SGC4", "SGC2"):
        m = polys[reg].contains_points(np.c_[lat.ravel(), lon.ravel()]).reshape(lat.shape) & (dep > 0)
        ncell[reg] = int(m.sum())
        out[f"Ecospace {reg}"] = pd.Series(np.nanmedian(tot[:, m], axis=1), index=t)
    es = pd.read_csv(ESIM, parse_dates=["date"])
    es = es[es.date.dt.year.isin(YEARS)]
    out["Ecosim"] = pd.Series(es[ESIM_COLS].sum(axis=1).values, index=pd.DatetimeIndex(es.date))
    return out, ncell


def bloom_doys(s, thr_f, sub_f, rule, window):
    """First day of year, per year, meeting the threshold and persistence criteria (NaN if none)."""
    out = []
    for yr in YEARS:
        g = s[s.index.year == yr]
        if window == "feb-nov":
            g = g[(g.index.dayofyear >= WIN_DOY[0]) & (g.index.dayofyear <= WIN_DOY[1])]
        v = g.values
        thr = thr_f * np.median(v)
        sub = sub_f * thr
        doy = np.nan
        for i in range(len(v) - 4):
            if v[i] < thr:
                continue
            if rule == "pairs":
                ok = (v[i + 1] + v[i + 2]) / 2 > sub or (v[i + 3] + v[i + 4]) / 2 > sub
            else:
                ok = (v[i + 1:i + 5] >= sub).sum() >= 2
            if ok:
                doy = g.index[i].dayofyear
                break
        out.append(doy)
    return np.array(out, dtype=float)


def cat_code(d, margin=1.5):
    if d + margin <= EARLY:
        return "early"
    if d - margin >= LATE:
        return "late"
    if d + margin <= LATE - 1 and d - margin >= EARLY - 1:
        return "avg"
    return "cusp"


def cat_text(d):
    return "early" if d <= EARLY else "late" if d >= LATE else "avg"


def score(doy):
    f = np.isfinite(doy)
    d, o = doy[f], SUCHY_DOY[f]
    return dict(n=int(f.sum()),
                r=stats.pearsonr(d, o)[0] if f.sum() > 3 else np.nan,
                bias=float(np.mean(d - o)),
                mae=float(np.mean(np.abs(d - o))),
                cat_code=int(sum(cat_code(x) == c for x, c, k in zip(doy, SUCHY_CAT_CODE, f) if k)),
                cat_text=int(sum(cat_text(x) == cat_text(y) for x, y, k in zip(doy, SUCHY_DOY, f) if k)))


def main():
    series, ncell = load_series()
    say(f"Model cells: SGC4 = {ncell['SGC4']}, SGC2 = {ncell['SGC2']}")

    rows = []
    for name, thr, sub, rule, win in itertools.product(series, THRESHOLDS, SUBS, RULES, WINDOWS):
        doy = bloom_doys(series[name], thr, sub, rule, win)
        rows.append(dict(series=name, threshold=thr, persistence=sub, rule=rule, window=win, **score(doy),
                         doy=" ".join("NA" if np.isnan(x) else str(int(x)) for x in doy)))
    df = pd.DataFrame(rows)
    df.round({"r": 3, "bias": 2, "mae": 2}).to_csv(OUT_CSV, index=False)

    def pick(name, thr=1.05, sub=0.7, rule=None, win="full"):
        rule = rule or ("2of4" if name == "Ecosim" else "pairs")
        q = df[(df.series == name) & np.isclose(df.threshold, thr) & np.isclose(df.persistence, sub)
               & (df.rule == rule) & (df.window == win)]
        return q.iloc[0]

    say("\n=== 1. Published settings (threshold 1.05, persistence 0.7, full-year median) ===")
    for name, (rule, r, mae, bias, cat) in PUBLISHED.items():
        p = pick(name, rule=rule)
        ok = (round(p.r, 2) == r and round(p.mae, 1) == mae and round(p["bias"], 1) == bias and p.cat_code == cat)
        say(f"{name:14s} r={p.r:.3f} MAE={p.mae:.1f} bias={p['bias']:.1f} categories {p.cat_code}/14 "
            f"(text rule {p.cat_text}/14)  {'reproduces published values' if ok else 'DOES NOT MATCH PUBLISHED'}")
        assert ok, f"{name}: published values not reproduced"
    p = pick("Ecospace SGC2")
    say(f"{'Ecospace SGC2':14s} r={p.r:.3f} MAE={p.mae:.1f} bias={p['bias']:.1f} categories {p.cat_code}/14 "
        f"(text rule {p.cat_text}/14)")

    say("\n=== 2. Persistence rule and factor: does the choice change any bloom date? ===")
    for name in series:
        for win in WINDOWS:
            for thr in THRESHOLDS:
                q = df[(df.series == name) & (df.window == win) & np.isclose(df.threshold, thr)]
                base = q[np.isclose(q.persistence, 0.7)]
                same_rule = base.doy.nunique() == 1
                same_57 = q[q.persistence <= 0.7].doy.nunique() == 1
                same_all = q.doy.nunique() == 1
                if not same_all:
                    say(f"{name:14s} {win:8s} thr={thr:.2f}: rules agree at 0.7: {same_rule}; "
                        f"0.5-0.7 identical: {same_57}; 0.9 differs: {not same_all}")
    say("(combinations not listed: identical bloom dates for both rules and all persistence factors)")

    say("\n=== 3. Threshold factor (persistence 0.7; rule as used for each model) ===")
    for win in WINDOWS:
        say(f"-- median window: {win}")
        say(f"{'series':14s} {'thr':>5s} {'n':>3s} {'r':>6s} {'bias':>7s} {'MAE':>6s} {'cat_code':>9s} {'cat_text':>9s}  DOY 2003-2016")
        for name in series:
            for thr in THRESHOLDS:
                p = pick(name, thr=thr, win=win)
                say(f"{name:14s} {thr:5.2f} {p.n:3d} {p.r:6.2f} {p['bias']:7.1f} {p.mae:6.1f} "
                    f"{p.cat_code:6d}/14 {p.cat_text:6d}/14  {p.doy}")
    say(f"Suchy et al. (2022) satellite DOY: {' '.join(map(str, SUCHY_DOY))}")

    say("\n=== 4. Range across threshold 1.00-1.10 (persistence 0.7, full-year median) ===")
    for name in series:
        q = [pick(name, thr=t) for t in (1.00, 1.05, 1.10)]
        d = np.array([[np.nan if x == "NA" else float(x) for x in p.doy.split()] for p in q])
        say(f"{name:14s} r {min(p.r for p in q):.2f}-{max(p.r for p in q):.2f}; "
            f"MAE {min(p.mae for p in q):.1f}-{max(p.mae for p in q):.1f} d; "
            f"categories {min(p.cat_code for p in q)}-{max(p.cat_code for p in q)} of 14; "
            f"per-year date range: median {np.nanmedian(np.ptp(d, axis=0)):.0f} d, max {np.nanmax(np.ptp(d, axis=0)):.0f} d")

    # ---------------------------------------------------------------- figure
    colours = {"Ecospace SGC4": "#2a78d6", "Ecospace SGC2": "#eb6834", "Ecosim": "#1baf7a"}
    markers = {"Ecospace SGC4": "o", "Ecospace SGC2": "s", "Ecosim": "^"}
    labels = {"Ecospace SGC4": f"Ecospace, C09 station ({ncell['SGC4']} cells)",
              "Ecospace SGC2": f"Ecospace, central SoG ({ncell['SGC2']} cells)", "Ecosim": "Ecosim"}
    panels = [("r", "Correlation (r)"), ("mae", "Mean absolute error (d)"), ("cat_code", "Years in same category (of 14)")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey="col")
    for i, win in enumerate(WINDOWS):
        for j, (col, ylab) in enumerate(panels):
            ax = axes[i, j]
            ax.axvline(1.05, color="0.6", lw=1, ls=":", zorder=0)
            for name in series:
                y = [pick(name, thr=t, win=win)[col] for t in THRESHOLDS]
                ax.plot(THRESHOLDS, y, color=colours[name], marker=markers[name], ms=6, lw=2,
                        mec="white", mew=1, label=labels[name])
            ax.set_ylabel(ylab)
            ax.grid(axis="y", color="0.9", lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 1:
                ax.set_xlabel("Threshold factor (x annual median)")
            if j == 0:
                ax.text(0.02, 0.04, "median over full year" if win == "full" else "median over days 41-320",
                        transform=ax.transAxes, fontsize=9, color="0.25")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 2].set_ylim(0, 14)
    axes[0, 1].text(1.055, axes[0, 1].get_ylim()[1], "published", fontsize=8, color="0.4", va="top")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_FIG, dpi=200)

    open(OUT_TXT, "w", encoding="utf-8").write("\n".join(lines))
    print("saved", OUT_CSV, OUT_FIG, OUT_TXT, sep="\n  ")


if __name__ == "__main__":
    main()
