# -*- coding: utf-8 -*-
"""
STEP 18.8 — APPLICABILITY OF THE GEOTHERMOBAROMETERS ACROSS MINERAL CHEMISTRY
=============================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).
Needs Table S4 (data/raw/S4.xls) and the rock-level outputs of Steps 16.3, 17, 18.2 and 18.3
(no ML is retrained here), plus Step 18.4 (verdict classes).

QUESTION  Which mineral-chemistry variables control the error of each geothermobarometer,
          and in which composition range is each method applicable — before and after
          ML correction?

HOW THIS DIFFERS FROM STEP 13.12
    Step 13.12 measured how well RF/XGBoost REPRODUCE a barometer's own output (surrogate
    error). Here the error is the METHOD's error against the reference:
        barometers   : P(method) - P(GBPQ)      thermometers : T(method) - T(GB00)
    for the published (conventional) values and for the ML-corrected values
    (saved out-of-publication predictions of Steps 16.3-18.3).

CHEMISTRY VARIABLES (the 13 used as ML inputs; Table S4, cations per formula unit)
    Garnet       X_Alm, X_Prp, X_Grs, X_Sps     = Fe, Mg, Ca, Mn / (Fe+Mg+Ca+Mn)
    Plagioclase  X_An                            = Ca / (Ca+Na+K)
    Hornblende   Si, Al, Ti, Mn, Ca, Na, K (apfu), X_Fe = Fe/(Fe+Mg)
    Biotite is not used: it is not part of the Hbl + Pl + Qtz +/- Grt assemblage and is not
    an input of any method studied here.

QUARTILES   For each variable the 88 rocks are split at the 25th, 50th and 75th percentiles
            into Q1 (lowest quarter) ... Q4 (highest quarter). Each quartile therefore holds
            about 25 % of the rocks; the tick labels give the value range it covers.

PART 1  Performance in each quartile: bias, MAE, relative error. 95 % CIs from a
        publication-cluster bootstrap (2000 resamples). Benchmark = mean reference P or T of
        the SAME quartile in the OTHER publications (composition-aware mean guess).
PART 2  Does chemistry matter?
          (a) drift of the error with composition: Spearman rho between the variable and the
              signed error (bias drift) and the absolute error (accuracy drift);
          (b) Q4 - Q1 difference in bias and in MAE, publication-cluster bootstrap CI and
              p-value; Benjamini-Hochberg FDR over the 16 methods x 13 variables (per stage).
PART 3  Context: correlation of each variable with the reference P and T (composition is
        linked to P-T, so part of a "chemistry effect" can be a P-T effect).

OUTPUT  results/Step18_8_Chemistry_Applicability/  (workbook, log, figures)
        Fig1-2  drift heatmaps; Fig3-7 quartile panels per method family
        (a = garnet + plagioclase, b/c = hornblende), as published vs after ML correction
"""

# =============================================================================
# 0. IMPORTS
# =============================================================================
import logging
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
OUTS = BASE_DIR / "results"
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
S4_HEADER_ROW = 1
STEP = "Step18_8_Chemistry_Applicability"
OUT = OUTS / STEP
FIG = BASE_DIR / "figures" / OUT.name
for _d in (OUT, FIG, LOG_DIR): _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 20261219
N_BOOT = 2000
FDR_Q = 0.05
UNIT = {"P": "kbar", "T": "\u00b0C"}
REF = {"P": "P_GBPQ", "T": "T_GB00"}
ML_COL = "ML correction (RF+XGB)"
QS = ["Q1", "Q2", "Q3", "Q4"]
PCT_BAND = {"Q1": "0\u201325th", "Q2": "25\u201350th", "Q3": "50\u201375th", "Q4": "75\u2013100th"}
STAGES = ("Conventional", "ML-corrected")

S4_LABELS = [("Source", "Source"), ("Sample", "Sample"),
             ("Fe(Grt)", "Grt_Fe"), ("Mg(Grt)", "Grt_Mg"), ("Ca(Grt)", "Grt_Ca"), ("Mn(Grt)", "Grt_Mn"),
             ("Ca(Pl)", "Pl_Ca"), ("Na(Pl)", "Pl_Na"), ("K(Pl)", "Pl_K"),
             ("Si (Hbl)", "Hbl_Si"), ("Ti (Hbl)", "Hbl_Ti"), ("Al (Hbl)", "Hbl_Al"),
             ("Fe (Hbl)", "Hbl_Fe"), ("Mn (Hbl)", "Hbl_Mn"), ("Mg (Hbl)", "Hbl_Mg"),
             ("Ca (Hbl)", "Hbl_Ca"), ("Na (Hbl)", "Hbl_Na"), ("K (Hbl)", "Hbl_K")]

# variable -> (display name, mineral)
CHEM = {
    "Grt_XAlm": ("X$_{Alm}$(Grt)", "Garnet"), "Grt_XPrp": ("X$_{Prp}$(Grt)", "Garnet"),
    "Grt_XGrs": ("X$_{Grs}$(Grt)", "Garnet"), "Grt_XSps": ("X$_{Sps}$(Grt)", "Garnet"),
    "Pl_XAn": ("X$_{An}$(Pl)", "Plagioclase"),
    "Hbl_Si": ("Si(Hbl)", "Hornblende"), "Hbl_Al": ("Al(Hbl)", "Hornblende"),
    "Hbl_Ti": ("Ti(Hbl)", "Hornblende"), "Hbl_XFe": ("X$_{Fe}$(Hbl)", "Hornblende"),
    "Hbl_Mn": ("Mn(Hbl)", "Hornblende"), "Hbl_Ca": ("Ca(Hbl)", "Hornblende"),
    "Hbl_Na": ("Na(Hbl)", "Hornblende"), "Hbl_K": ("K(Hbl)", "Hornblende"),
}
PLAIN = {v: re.sub(r"[\$_{}]", "", n) for v, (n, _) in CHEM.items()}     # for the workbook


def wb(step):
    return OUTS / step / f"{step}.xlsx"


# method -> (quantity, step workbook, rock-level sheet, conventional column, key used in that step)
METHODS = {
    "GHPQ89":      ("P", "Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ89", "GHPQ89"),
    "GHPQ90":      ("P", "Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ90", "GHPQ90"),
    "GHPQ00":      ("P", "Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ00", "GHPQ00"),
    "Hbl-Pl07":    ("P", "Step17_PH_Hbl_Barometers", "Rock_level_data", "P_HP07", "Hbl-Pl07"),
    "Hbl-Pl15":    ("P", "Step17_PH_Hbl_Barometers", "Rock_level_data", "P_HP15", "Hbl-Pl15"),
    "Hbl97-P":     ("P", "Step17_PH_Hbl_Barometers", "Rock_level_data", "P_Hbl97", "Hbl97"),
    "Grt-Hbl84":   ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_84", "Grt-Hbl84"),
    "Grt-Hbl85Pe": ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_85Pe", "Grt-Hbl85Pe"),
    "Grt-Hbl85Po": ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_85Po", "Grt-Hbl85Po"),
    "Grt-Hbl90":   ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_90", "Grt-Hbl90"),
    "Grt-Hbl00D":  ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_00D", "Grt-Hbl00D"),
    "Grt-Hbl00R":  ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_00R", "Grt-Hbl00R"),
    "Hbl-Pl90":    ("T", "Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP90", "Hbl-Pl90"),
    "Hbl-Pl94":    ("T", "Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP94", "Hbl-Pl94"),
    "Hbl-Pl21":    ("T", "Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP21", "Hbl-Pl21"),
    "Hbl97-T":     ("T", "Step18_3_HblPl_Thermometers", "Rock_level_data", "T_Hbl97", "Hbl97"),
}
METHOD_COLORS = {
    "GHPQ89": "#6baed6", "GHPQ90": "#2171b5", "GHPQ00": "#08306b",
    "Hbl-Pl07": "#fd8d3c", "Hbl-Pl15": "#d94801", "Hbl97-P": "#7f2704",
    "Grt-Hbl84": "#a1d99b", "Grt-Hbl85Pe": "#74c476", "Grt-Hbl85Po": "#41ab5d",
    "Grt-Hbl90": "#238b45", "Grt-Hbl00D": "#006d2c", "Grt-Hbl00R": "#00441b",
    "Hbl-Pl90": "#bcbddc", "Hbl-Pl94": "#9e9ac8", "Hbl-Pl21": "#6a51a3", "Hbl97-T": "#3f007d",
}

log = logging.getLogger(STEP)
log.setLevel(logging.INFO)
log.handlers.clear()
_fmt = logging.Formatter("%(asctime)s | %(message)s")
for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_DIR / f"{STEP}.log", "w", "utf-8")):
    h.setFormatter(_fmt)
    log.addHandler(h)
log.info("STEP 18.8 — chemistry applicability")

# =============================================================================
# 2. HELPERS
# =============================================================================


def norm_label(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read_s4(path):
    raw = pd.read_excel(path, header=None)
    hdr = [norm_label(h) for h in raw.iloc[S4_HEADER_ROW]]
    out = {}
    for label, new in S4_LABELS:                       # first column with each label = cations
        hits = [i for i, h in enumerate(hdr) if h == norm_label(label)]
        if not hits:
            raise ValueError(f"S4: column '{label}' not found")
        out[new] = raw.iloc[S4_HEADER_ROW + 1:, hits[0]].to_numpy()
    df = pd.DataFrame(out)
    for c in df.columns[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[df["Source"].notna()].reset_index(drop=True)


def boot_weights(pubs, rng, n=N_BOOT):
    """Publication-cluster bootstrap as a weight matrix (n x rocks): how often each rock is drawn."""
    up, inv = np.unique(pubs, return_inverse=True)
    cnt = np.stack([np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)) for _ in range(n)])
    return cnt[:, inv].astype(float)


def wmean(W, x, sel):
    """Bootstrap means of x over the rocks in sel (NaN when a resample holds none of them)."""
    w = W[:, sel]
    den = w.sum(1)
    return np.where(den > 0, w @ x[sel] / np.where(den > 0, den, 1), np.nan)


def boot_p(d):
    d = d[np.isfinite(d)]
    return max(2 * min(np.mean(d <= 0), np.mean(d >= 0)), 1 / len(d))


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    o = np.argsort(pv)
    adj = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty_like(pv)
    res[o] = np.minimum(adj, 1)
    out[ok] = res
    return out


def fmt_range(lo, hi):
    d = 3 if max(abs(lo), abs(hi)) < 1 else 2
    return f"{lo:.{d}f}\u2013{hi:.{d}f}"


# =============================================================================
# 3. LOAD ROCK-LEVEL RESULTS AND ATTACH THE MINERAL CHEMISTRY
# =============================================================================
sheets = {}
for m, (q, step, sheet, conv, key) in METHODS.items():
    if (step, sheet) not in sheets:
        sheets[(step, sheet)] = pd.read_excel(wb(step), sheet)
base = sheets[("Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P")]
rk = base["Source"].astype(str) + "|" + base["Sample"].astype(str)
for k, d in sheets.items():
    if not (d["Source"].astype(str) + "|" + d["Sample"].astype(str)).equals(rk):
        raise ValueError(f"Rock order differs in {k}")
rocks = base[["PubKey", "Source", "Sample", "Rock", "T_GB00", "P_GBPQ"]].copy()

s4 = read_s4(S4_FILE)
g = s4[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
s4["Grt_XAlm"], s4["Grt_XPrp"] = s4["Grt_Fe"] / g, s4["Grt_Mg"] / g
s4["Grt_XGrs"], s4["Grt_XSps"] = s4["Grt_Ca"] / g, s4["Grt_Mn"] / g
s4["Pl_XAn"] = s4["Pl_Ca"] / (s4["Pl_Ca"] + s4["Pl_Na"] + s4["Pl_K"])
s4["Hbl_XFe"] = s4["Hbl_Fe"] / (s4["Hbl_Fe"] + s4["Hbl_Mg"])
s4["key"] = s4["Source"].astype(str) + "|" + s4["Sample"].astype(str)
s4 = s4.drop_duplicates("key")
chem = s4.set_index("key").reindex(rk.to_numpy())[list(CHEM)]
if chem.isna().all(axis=1).any():
    raise ValueError(f"{int(chem.isna().all(axis=1).sum())} rocks have no S4 chemistry match")
rocks = pd.concat([rocks.reset_index(drop=True), chem.reset_index(drop=True)], axis=1)
pubs = rocks["PubKey"].to_numpy()
N = len(rocks)
log.info("Rocks: %d | publications: %d | chemistry matched for all rocks", N, len(np.unique(pubs)))

values = {}
for m, (q, step, sheet, conv, key) in METHODS.items():
    d = sheets[(step, sheet)]
    values[(m, "Conventional")] = d[conv].to_numpy(float)
    values[(m, "ML-corrected")] = d[f"{key}__{ML_COL}"].to_numpy(float)

# quartiles of each variable (over all rocks with a value) and their value ranges
quart, ranges = {}, []
for v in CHEM:
    x = rocks[v].to_numpy(float)
    ok = np.isfinite(x)
    edges = np.nanpercentile(x, [25, 50, 75])
    lab = np.full(N, "", object)
    lab[ok] = np.array(QS)[np.searchsorted(edges, x[ok], side="left")]   # x <= p25 -> Q1, ...
    quart[v] = lab
    for qq in QS:
        s = lab == qq
        ranges.append(dict(Variable=PLAIN[v], Mineral=CHEM[v][1], Quartile=qq, Percentile_band=PCT_BAND[qq],
                           Rocks=int(s.sum()), Publications=len(np.unique(pubs[s])),
                           Min=np.nanmin(x[s]), Max=np.nanmax(x[s])))
ranges = pd.DataFrame(ranges)
rng_lab = {(r.Variable, r.Quartile): fmt_range(r.Min, r.Max) for r in ranges.itertuples()}

# composition-aware leave-one-publication-out mean guess: same quartile, other publications
guess = {}
for q in ("P", "T"):
    ref = rocks[REF[q]].to_numpy(float)
    for v in CHEM:
        gq = np.full(N, np.nan)
        for i in range(N):
            if quart[v][i]:
                gq[i] = ref[(pubs != pubs[i]) & (quart[v] == quart[v][i])].mean()
        guess[(q, v)] = gq

# =============================================================================
# 4. PART 1 — PERFORMANCE IN EACH CHEMISTRY QUARTILE
# PART 2 — DOES CHEMISTRY MATTER? (Spearman drift + Q4-Q1 bootstrap test)
# =============================================================================
rng = np.random.default_rng(RANDOM_SEED)
W = boot_weights(pubs, rng)                    # one set of resamples shared by every test
perf, drift = [], []
for m, (q, *_r) in METHODS.items():
    ref = rocks[REF[q]].to_numpy(float)
    for stage in STAGES:
        e = values[(m, stage)] - ref
        ae = np.abs(e)
        for v in CHEM:
            x = rocks[v].to_numpy(float)
            ok = np.isfinite(e) & np.isfinite(x)
            gerr = np.abs(guess[(q, v)] - ref)
            for qq in QS:
                s = ok & (quart[v] == qq)
                if s.sum() < 3:
                    continue
                bm, bb, bg = wmean(W, ae, s), wmean(W, e, s), wmean(W, gerr, s)
                rel = bm / bg
                perf.append(dict(Method=m, Quantity=q, Stage=stage, Variable=PLAIN[v], Mineral=CHEM[v][1],
                                 Quartile=qq, Range=rng_lab[(PLAIN[v], qq)], N=int(s.sum()),
                                 N_publications=len(np.unique(pubs[s])),
                                 Bias=e[s].mean(), Bias_CI_low=np.nanpercentile(bb, 2.5),
                                 Bias_CI_high=np.nanpercentile(bb, 97.5),
                                 MAE=ae[s].mean(), MAE_CI_low=np.nanpercentile(bm, 2.5),
                                 MAE_CI_high=np.nanpercentile(bm, 97.5),
                                 MAE_mean_guess=gerr[s].mean(), RelErr=ae[s].mean() / gerr[s].mean(),
                                 RelErr_CI_low=np.nanpercentile(rel, 2.5),
                                 RelErr_CI_high=np.nanpercentile(rel, 97.5)))
            # drift with composition
            rho_b, p_b = spearmanr(x[ok], e[ok])
            rho_a, p_a = spearmanr(x[ok], ae[ok])
            s1, s4_ = ok & (quart[v] == "Q1"), ok & (quart[v] == "Q4")
            d_mae = wmean(W, ae, s4_) - wmean(W, ae, s1)
            d_bias = wmean(W, e, s4_) - wmean(W, e, s1)
            drift.append(dict(Method=m, Quantity=q, Stage=stage, Variable=PLAIN[v], Var=v,
                              Mineral=CHEM[v][1], N=int(ok.sum()),
                              Rho_bias=rho_b, Rho_bias_p=p_b, Rho_absErr=rho_a, Rho_absErr_p=p_a,
                              Bias_Q4_minus_Q1=e[s4_].mean() - e[s1].mean(),
                              Bias_diff_CI_low=np.nanpercentile(d_bias, 2.5),
                              Bias_diff_CI_high=np.nanpercentile(d_bias, 97.5), Bias_diff_p=boot_p(d_bias),
                              MAE_Q4_minus_Q1=ae[s4_].mean() - ae[s1].mean(),
                              MAE_diff_CI_low=np.nanpercentile(d_mae, 2.5),
                              MAE_diff_CI_high=np.nanpercentile(d_mae, 97.5), MAE_diff_p=boot_p(d_mae)))
perf = pd.DataFrame(perf)
perf["Beats_guess"] = perf["RelErr_CI_high"] < 1
drift = pd.DataFrame(drift)
for stage in STAGES:
    s = drift["Stage"] == stage
    for name in ("Bias_diff", "MAE_diff"):
        drift.loc[s, f"{name}_q_FDR"] = bh(drift.loc[s, f"{name}_p"])
        drift.loc[s, f"{name}_significant"] = drift.loc[s, f"{name}_q_FDR"] < FDR_Q
log.info("PART 1: %d rows | PART 2: %d method x stage x variable tests", len(perf), len(drift))

# strongest bias control per method and stage
ctrl = []
for (m, stage), d in drift.groupby(["Method", "Stage"], sort=False):
    top = d.loc[d["Rho_bias"].abs().idxmax()]
    sig = d[d["Bias_diff_significant"]].sort_values("Bias_diff_q_FDR")
    ctrl.append(dict(Method=m, Quantity=METHODS[m][0], Stage=stage,
                     Strongest_variable=top["Variable"], Rho_bias=top["Rho_bias"],
                     Bias_Q4_minus_Q1=top["Bias_Q4_minus_Q1"],
                     Significant_bias_controls=", ".join(
                         f"{r.Variable} ({r.Bias_Q4_minus_Q1:+.2f})" if METHODS[m][0] == "P"
                         else f"{r.Variable} ({r.Bias_Q4_minus_Q1:+.0f})" for r in sig.itertuples()) or "none",
                     N_significant_bias=len(sig),
                     N_significant_MAE=int(d["MAE_diff_significant"].sum())))
ctrl = pd.DataFrame(ctrl)
log.info("Chemistry controls on the bias (Q4 - Q1, FDR < %.2f):\n%s", FDR_Q,
         ctrl[["Method", "Stage", "Significant_bias_controls", "N_significant_MAE"]].to_string(index=False))

# =============================================================================
# 5. PART 3 — CONTEXT: COMPOSITION vs REFERENCE P-T
# =============================================================================
ctx = []
for v in CHEM:
    x = rocks[v].to_numpy(float)
    ok = np.isfinite(x)
    rp, pp = spearmanr(x[ok], rocks.loc[ok, "P_GBPQ"])
    rt, pt = spearmanr(x[ok], rocks.loc[ok, "T_GB00"])
    ctx.append(dict(Variable=PLAIN[v], Mineral=CHEM[v][1], N=int(ok.sum()),
                    Median=np.nanmedian(x), Min=np.nanmin(x), Max=np.nanmax(x),
                    Rho_with_P_GBPQ=rp, p_P=pp, Rho_with_T_GB00=rt, p_T=pt))
ctx = pd.DataFrame(ctx)
log.info("Composition vs reference P-T:\n%s", ctx.round(2).to_string(index=False))

syn = pd.read_excel(wb("Step18_4_Synthesis_All_Methods"), "Synthesis_table").set_index("Method")
verdict = {m: str(syn.loc[m, "Verdict"]).strip()[:1] if m in syn.index else "?" for m in METHODS}

# =============================================================================
# 6. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
order, VARS = list(METHODS), list(CHEM)
nP = sum(METHODS[m][0] == "P" for m in order)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def drift_heatmap(rho_col, sig_col, name, title, cbar_label, foot):
    fig, axes = plt.subplots(1, 2, figsize=(17, 9.6), sharey=True)
    for ax, stage in zip(axes, STAGES):
        d = drift[drift["Stage"] == stage].pivot(index="Method", columns="Var", values=rho_col)
        sg = drift[drift["Stage"] == stage].pivot(index="Method", columns="Var", values=sig_col)
        d, sg = d.reindex(index=order, columns=VARS), sg.reindex(index=order, columns=VARS)
        im = ax.imshow(d.to_numpy(float), cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
        for i in range(len(order)):
            for j in range(len(VARS)):
                r = d.iat[i, j]
                if np.isfinite(r):
                    ax.text(j, i, f"{r:+.2f}" + ("*" if sg.iat[i, j] else ""), ha="center", va="center",
                            fontsize=7.6, color="white" if abs(r) > 0.45 else "black",
                            weight="bold" if sg.iat[i, j] else "normal")
        ax.set_xticks(range(len(VARS)), [CHEM[v][0] for v in VARS], rotation=55, ha="right", fontsize=10)
        ax.set_yticks(range(len(order)), [f"{m}  ({verdict[m]})" for m in order], fontsize=10)
        for xb in (3.5, 4.5):                          # Grt | Pl | Hbl
            ax.axvline(xb, color="k", lw=1.4)
        ax.axhline(nP - 0.5, color="k", lw=1.4)
        for xc, lab in ((1.5, "Garnet"), (4, "Pl"), (8.5, "Hornblende")):
            ax.text(xc, -0.9, lab, ha="center", fontsize=10, style="italic")
        ax.set_title(f"({'ab'[stage != 'Conventional']}) "
                     f"{'As published' if stage == 'Conventional' else 'After ML correction'}", pad=24)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cb.set_label(cbar_label)
    fig.suptitle(title, fontsize=15, weight="bold", y=1.0)
    fig.text(0.45, -0.06, foot, ha="center", fontsize=9.5)
    save(fig, name)


drift_heatmap("Rho_bias", "Bias_diff_significant", "Fig1_bias_drift_with_chemistry",
              "Step 18.8 \u2014 Which mineral chemistry controls the bias of each method?",
              "Spearman \u03c1 (composition vs signed error)\n+ : over-estimates more as the variable rises",
              "Cell = Spearman \u03c1 between the composition variable and the error (method \u2212 GBPQ or GB00). "
              "* bold = Q4 \u2212 Q1 bias difference significant\n(publication-cluster bootstrap, "
              "Benjamini\u2013Hochberg FDR < 0.05 over 16 methods \u00d7 13 variables). "
              "Rows: barometers (top) and thermometers (bottom); letter = verdict class (Step 18.4).")
drift_heatmap("Rho_absErr", "MAE_diff_significant", "Fig2_accuracy_drift_with_chemistry",
              "Step 18.8 \u2014 Does the accuracy of each method change with mineral chemistry?",
              "Spearman \u03c1 (composition vs absolute error)\n+ : less accurate as the variable rises",
              "Cell = Spearman \u03c1 between the composition variable and the absolute error. "
              "* bold = Q4 \u2212 Q1 MAE difference significant (publication-cluster bootstrap, "
              "BH FDR < 0.05).\nRows: barometers (top) and thermometers (bottom); "
              "letter = verdict class (Step 18.4).")


FAMILIES = [("Fig3", "GHPQ barometers", ["GHPQ89", "GHPQ90", "GHPQ00"]),
            ("Fig4", "Hbl-based barometers", ["Hbl-Pl07", "Hbl-Pl15", "Hbl97-P"]),
            ("Fig5", "Grt\u2013Hbl thermometers (1 of 2)", ["Grt-Hbl84", "Grt-Hbl85Pe", "Grt-Hbl85Po"]),
            ("Fig6", "Grt\u2013Hbl thermometers (2 of 2)", ["Grt-Hbl90", "Grt-Hbl00D", "Grt-Hbl00R"]),
            ("Fig7", "Hbl\u2013Pl thermometers", ["Hbl-Pl90", "Hbl-Pl94", "Hbl-Pl21", "Hbl97-T"])]
MINERAL_SETS = [("a", "Garnet and plagioclase", ["Grt_XAlm", "Grt_XPrp", "Grt_XGrs", "Grt_XSps", "Pl_XAn"]),
                ("b", "Hornblende (part 1)", ["Hbl_Si", "Hbl_Al", "Hbl_Ti", "Hbl_XFe"]),
                ("c", "Hornblende (part 2)", ["Hbl_Mn", "Hbl_Ca", "Hbl_Na", "Hbl_K"])]
STAGE_STYLE = {"Conventional": dict(marker="o", color="#4d4d4d", dx=-0.09, label="As published"),
               "ML-corrected": dict(marker="s", color="#D55E00", dx=0.09, label="After ML correction")}


def quartile_panels(methods, variables, name, title):
    """Rows = composition variables, columns = methods. Points = MAE in each chemistry quartile
    (as published / after ML correction) with 95 % publication-bootstrap CI; grey dash = mean guess."""
    q = METHODS[methods[0]][0]
    nr, nc = len(variables), len(methods)
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc + 0.8, 2.55 * nr + 1.6), squeeze=False)
    for ri, v in enumerate(variables):
        for ci, m in enumerate(methods):
            ax = axes[ri, ci]
            for stage, st in STAGE_STYLE.items():
                d = perf[(perf["Method"] == m) & (perf["Stage"] == stage) &
                         (perf["Variable"] == PLAIN[v])].set_index("Quartile").reindex(QS)
                y = d["MAE"].to_numpy(float)
                err = np.vstack([y - d["MAE_CI_low"].to_numpy(float), d["MAE_CI_high"].to_numpy(float) - y])
                ax.errorbar(np.arange(4) + st["dx"], y, yerr=err, fmt=st["marker"], color=st["color"],
                            ms=5.5, capsize=3, elinewidth=1.1, zorder=3)
                if stage == "Conventional":
                    ax.hlines(d["MAE_mean_guess"], np.arange(4) - 0.3, np.arange(4) + 0.3,
                              color="#9e9e9e", lw=2.2, ls="--", zorder=1)
            # significance of the Q4 - Q1 change (bias or MAE), per stage
            tags = []
            for stage, short in (("Conventional", "pub."), ("ML-corrected", "ML")):
                r = drift[(drift["Method"] == m) & (drift["Stage"] == stage) & (drift["Var"] == v)].iloc[0]
                s = [t for t, c in (("MAE", "MAE_diff_significant"), ("bias", "Bias_diff_significant")) if r[c]]
                if s:
                    tags.append(f"{short}: {' & '.join(s)} changes Q1\u2192Q4")
            if tags:
                ax.text(0.99, 0.97, "\n".join(tags), transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
                        color="#b71c1c", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#b71c1c", lw=0.6))
            ax.set_xticks(range(4), [f"{qq} ({PCT_BAND[qq]} pct)\n{rng_lab[(PLAIN[v], qq)]}" for qq in QS],
                         fontsize=7.8)
            ax.set_xlim(-0.45, 3.45)
            ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.22)
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="y", labelsize=8)
            if ri == 0:
                ax.set_title(m, fontsize=12, pad=8)
            if ci == 0:
                ax.set_ylabel(f"{CHEM[v][0]}\nMAE ({UNIT[q]})", fontsize=10, weight="bold")
            if ri == nr - 1:
                ax.set_xlabel("Chemistry quartile (percentile band)\nand its value range", fontsize=9)
    h = [Line2D([], [], ls="", marker=st["marker"], color=st["color"], ms=7, label=st["label"])
         for st in STAGE_STYLE.values()]
    h.append(Line2D([], [], color="#9e9e9e", lw=2.2, ls="--", label="Mean guess (same quartile)"))
    fig.suptitle(f"{title}\nError against {'GBPQ' if q == 'P' else 'GB00'} across mineral-chemistry quartiles",
                 fontsize=14, weight="bold", y=0.995)
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, 1 - 1.05 / fig.get_figheight()))
    fig.text(0.5, 0.0, "Points: MAE of the rocks in each quartile; bars: 95 % CI (publication-cluster bootstrap). "
             "Each quartile holds about 25 % of the 88 rocks. Red box: Q4 vs Q1 difference significant "
             "(BH FDR < 0.05).", ha="center", fontsize=8.8)
    fig.tight_layout(rect=(0, 0.015, 1, 1 - 1.4 / fig.get_figheight()), h_pad=1.2, w_pad=1.2)
    fig.subplots_adjust(top=1 - 1.9 / fig.get_figheight())     # panels right under the legend
    save(fig, name)


for fcode, ftitle, fmethods in FAMILIES:
    for scode, stitle, svars in MINERAL_SETS:
        quartile_panels(fmethods, svars, f"{fcode}{scode}_{re.sub(r'[^A-Za-z0-9]+', '_', ftitle).strip('_')}"
                        f"_{re.sub(r'[^A-Za-z0-9]+', '_', stitle).strip('_')}", f"{ftitle} \u2014 {stitle}")
log.info("Figures saved: %s", FIG)

# =============================================================================
# 7. KEY FINDINGS AND WORKBOOK
# =============================================================================
findings = []
for stage in STAGES:
    d = drift[drift["Stage"] == stage]
    findings.append(f"{stage}: bias changes significantly between Q1 and Q4 in {int(d['Bias_diff_significant'].sum())} "
                    f"of {len(d)} method x variable tests; MAE in {int(d['MAE_diff_significant'].sum())}.")
    for _, r in ctrl[ctrl["Stage"] == stage].iterrows():
        if r["N_significant_bias"]:
            findings.append(f"  {stage} {r['Method']}: bias controlled by {r['Significant_bias_controls']}")
findings.append("Q4 - Q1 values are in kbar (barometers) or degC (thermometers); + = the method reads higher "
                "in the high-value quartile.")
findings.append("Composition is linked to P-T (see Context_composition_vs_PT): a chemistry control on the error "
                "can partly reflect the P-T of the rocks rather than the composition itself.")
for f in findings:
    log.info("FINDING: %s", f)

readme = pd.DataFrame({"Item": [
    "Question", "Error", "Chemistry", "Quartiles", "Mean guess", "CIs and tests", "Multiple testing",
    "Difference from Step 13.12", "Caution"], "Description": [
    "Which mineral-chemistry variables control each method's error, and in which composition range is it applicable?",
    "Method minus reference: P - P(GBPQ) for barometers, T - T(GB00) for thermometers; conventional and "
    "ML-corrected (out-of-publication) values",
    "13 variables used as ML inputs (Table S4 cations): Grt X_Alm, X_Prp, X_Grs, X_Sps; Pl X_An; Hbl Si, Al, "
    "Ti, X_Fe, Mn, Ca, Na, K. Biotite not used (not part of the assemblage, not a method input)",
    "25th/50th/75th percentiles over the 88 rocks; each quartile holds ~25 % of the rocks; see Quartile_ranges",
    "Mean reference value of the same quartile in the other publications (leave-one-publication-out)",
    f"Publication-cluster bootstrap, {N_BOOT} resamples, seed {RANDOM_SEED}; p from the bootstrap distribution "
    "of the Q4 - Q1 difference",
    "Benjamini-Hochberg FDR over 16 methods x 13 variables, separately for each stage",
    "Step 13.12 measured how well RF/XGBoost reproduce a barometer's own output; this step measures the "
    "method's error against the reference",
    "Composition co-varies with P-T and between variables (e.g. X_Grs, Al(Hbl)); associations are not causal"]})

with pd.ExcelWriter(OUT / f"{STEP}.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"Finding": findings}).to_excel(xw, sheet_name="Key_findings", index=False)
    ctrl.to_excel(xw, sheet_name="Chemistry_controls_summary", index=False)
    drift.drop(columns="Var").to_excel(xw, sheet_name="P2_Drift_and_Q4_vs_Q1", index=False)
    perf.to_excel(xw, sheet_name="P1_Performance_by_quartile", index=False)
    ranges.to_excel(xw, sheet_name="Quartile_ranges", index=False)
    ctx.to_excel(xw, sheet_name="Context_composition_vs_PT", index=False)
    rocks.to_excel(xw, sheet_name="Rock_chemistry", index=False)
log.info("Workbook saved: %s", OUT / f"{STEP}.xlsx")
