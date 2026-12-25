# -*- coding: utf-8 -*-
"""
STEP 18.1 — EXPERIMENTAL VALIDATION: THERMOMETERS (AND PH / Hbl BAROMETERS) AGAINST KNOWN P-T
=========================================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).

Why
---
In experiments the true temperature and pressure are known, so the error of a
thermometer is its real error (T calc - T exp), not a difference from another
thermometer. This is the strongest baseline in the project.

Data
----
Table S1 : Grt-Hbl experiments -> Grt-Hbl 84, 85Pe, 85Po, 90, 00D, 00R thermometers
Table S2 : Hbl-Pl experiments  -> Hbl-Pl 90, 94, 21 and Hbl97 thermometers,
           and Hbl-Pl07, Hbl-Pl15, Hbl97 barometers
All values are the "fixed-mode" ones in S1/S2: each thermometer at the
experimental P, each barometer at the experimental T, so only the method's own
error is tested.

What it reports
---------------
1. Accuracy/precision against the experimental T (or P): bias, SD, MAE, RMSE, r,
   CCC, % within +/-50 C (+/-1 kbar), with CIs from resampling whole studies.
2. A "guess the mean" baseline (leave-one-study-out mean of the experimental T/P):
   a method is only useful if it beats this.
3. Independence: runs from studies published AFTER a method's calibration cannot
   have been used to calibrate it -> results for "independent" runs are reported
   separately (earlier studies may or may not have been in the calibration set).
4. Coverage: do the experiments span the P-T and the mineral compositions of the
   natural rocks in Table S4?

OUTPUT  results/Step18_1_Experimental_Validation/  (workbook, log, figures)
"""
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

warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
DATA = BASE_DIR / "data" / "raw"
OUT = BASE_DIR / "results" / "Step18_1_Experimental_Validation"
FIG = BASE_DIR / "figures" / OUT.name
RANDOM_SEED = 20261219
N_BOOT = 2000
BAND_T, BAND_P = 50.0, 1.0           # deg C, kbar
PLAUSIBLE_T, PLAUSIBLE_P = (200.0, 1400.0), (-10.0, 40.0)   # only absurd values removed;
# negative pressures are kept (they are real errors) and counted as "impossible"

# method: (table, column label, quantity, calibration year, display group)
METHODS = {
    "Grt-Hbl84":   ("S1", "T (Grt-Hbl-84/ºC)", "T", 1984, "Grt-Hbl"),
    "Grt-Hbl85Pe": ("S1", "T (Grt-Hbl-85Pe/ºC)", "T", 1985, "Grt-Hbl"),
    "Grt-Hbl85Po": ("S1", "T (Grt-Hbl-85Po/ºC)", "T", 1985, "Grt-Hbl"),
    "Grt-Hbl90":   ("S1", "T (Grt-Hbl-90/ºC)", "T", 1990, "Grt-Hbl"),
    "Grt-Hbl00D":  ("S1", "T (Grt-Hbl00D/ºC)", "T", 2000, "Grt-Hbl"),
    "Grt-Hbl00R":  ("S1", "T (Grt-Hbl00R/ºC)", "T", 2000, "Grt-Hbl"),
    "Hbl-Pl90":    ("S2", "T (Hbl-Pl-90)", "T", 1990, "Hbl-Pl / Hbl"),
    "Hbl-Pl94":    ("S2", "T (Hbl-Pl-94-ave)", "T", 1994, "Hbl-Pl / Hbl"),
    "Hbl-Pl21":    ("S2", "T (Hbl-Pl-21-ave)", "T", 2021, "Hbl-Pl / Hbl"),
    "Hbl97-T":     ("S2", "T (Hbl-97)", "T", 1997, "Hbl-Pl / Hbl"),
    "Hbl-Pl07-P":  ("S2", "P (Hbl-Pl-07-ave)", "P", 2007, "Barometers"),
    "Hbl-Pl15-P":  ("S2", "P (Hbl-Pl-15)", "P", 2015, "Barometers"),
    "Hbl97-P":     ("S2", "P (Hbl97)", "P", 1997, "Barometers"),
}
COL = {"Grt-Hbl84": "#1f77b4", "Grt-Hbl85Pe": "#ff7f0e", "Grt-Hbl85Po": "#2ca02c",
       "Grt-Hbl90": "#d62728", "Grt-Hbl00D": "#9467bd", "Grt-Hbl00R": "#8c564b",
       "Hbl-Pl90": "#17becf", "Hbl-Pl94": "#bcbd22", "Hbl-Pl21": "#e377c2", "Hbl97-T": "#16a085",
       "Hbl-Pl07-P": "#8e44ad", "Hbl-Pl15-P": "#d35400", "Hbl97-P": "#16a085"}
MW = dict(SiO2=60.0843, TiO2=79.8788, Al2O3=101.9612, FeO=71.8464, MnO=70.9375,
          MgO=40.3044, CaO=56.0774, Na2O=61.979, K2O=94.196)

# =============================================================================
# 2. HELPERS
# =============================================================================
for _d in (OUT, FIG, LOG_DIR): _d.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("s18_1")
log.handlers.clear()
log.setLevel(logging.INFO)
log.propagate = False
for h in (logging.FileHandler(LOG_DIR / "Step18_1_Experimental_Validation.log", "w", encoding="utf-8"),
          logging.StreamHandler(sys.stdout)):
    h.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    log.addHandler(h)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def study_key(s):
    """First author + year; 'Ernst and Liu (1998)' and 'Ernst, W.G., ... 1998.' -> ernst_1998."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().strip()
    m = re.search(r"(?<!\d)(19|20)\d{2}(?!\d)", s)
    first = re.split(r"[\s,\.\(]+", re.sub(r"^[^A-Za-z]+", "", s))[0].lower()
    return f"{first}_{m.group(0) if m else 'nd'}", int(m.group(0)) if m else np.nan


def read_table(name, labels):
    raw = pd.read_excel(DATA / f"{name}.xls", header=None)
    hdr = [norm(h) for h in raw.iloc[0]]
    body = raw.iloc[1:].reset_index(drop=True)
    out = {"Source": body.iloc[:, 0], "Run": body.iloc[:, 1]}
    for lab, new, nth in labels:
        hits = [i for i, h in enumerate(hdr) if h == norm(lab)]
        out[new] = pd.to_numeric(body.iloc[:, hits[nth]], errors="coerce")
    df = pd.DataFrame(out)
    df = df[df["Source"].notna() & df["Run"].notna() & df["T_exp"].notna()].reset_index(drop=True)
    keys = df["Source"].map(study_key)
    df["Study"], df["Study_year"] = [k for k, _ in keys], [y for _, y in keys]
    return df


def cluster_weights(groups, rng):
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    return np.bincount(rng.integers(0, G, G), minlength=G)[inv].astype(float)


def agreement(ref, est, band):
    e = est - ref
    cov = np.mean((ref - ref.mean()) * (est - est.mean()))
    return dict(N=len(e), r=np.corrcoef(ref, est)[0, 1], Bias=e.mean(), SD=e.std(ddof=1),
                MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e ** 2)),
                CCC=2 * cov / (ref.var() + est.var() + (ref.mean() - est.mean()) ** 2),
                OLS_slope=np.polyfit(ref, est, 1)[0],
                Within_band_pct=100 * np.mean(np.abs(e) <= band))


def loso_mean_guess(ref, groups):
    """Leave-one-study-out mean of the reference: the 'no method' baseline."""
    g = np.empty_like(ref)
    for s in np.unique(groups):
        m = groups == s
        g[m] = ref[~m].mean()
    return g


# =============================================================================
# 3. READ S1, S2 (AND S4 FOR COVERAGE)
# =============================================================================
s1_labels = [("Exp T (˚C)", "T_exp", 0), ("Exp P (kbar)", "P_exp", 0),
             ("Si (Hbl)", "Hbl_Si", 0), ("Al (Hbl)", "Hbl_Al", 0),
             ("Fe (Tot) (Hbl)", "Hbl_Fe", 0), ("Mg (Hbl)", "Hbl_Mg", 0),
             ("Ca (Grt)", "Grt_Ca", 0), ("Mn (Grt)", "Grt_Mn", 0), ("Fe (Tot) (Grt)", "Grt_Fe", 0),
             ("Mg (Grt)", "Grt_Mg", 0)] + \
            [(METHODS[m][1], m, 0) for m in METHODS if METHODS[m][0] == "S1"]
s2_labels = [("Exp T(ºC)", "T_exp", 0), ("Exp P(kbar)", "P_exp", 0),
             ("Ca (Pl)", "Pl_Ca", 0), ("Na (Pl)", "Pl_Na", 0), ("K (Pl)", "Pl_K", 0)] + \
            [(f"{o} (Hbl)", f"{o}_Hbl", 0) for o in ["SiO2", "TiO2", "Al2O3", "FeO", "MnO", "MgO",
                                                     "CaO", "Na2O"]] + [("K2O (HBl)", "K2O_Hbl", 0)] + \
            [(METHODS[m][1], m, 0) for m in METHODS if METHODS[m][0] == "S2"]
T = {"S1": read_table("S1", s1_labels), "S2": read_table("S2", s2_labels)}

# S2 hornblende cations on 23 O (anhydrous) for the coverage comparison
s2 = T["S2"]
ox = ["SiO2", "TiO2", "Al2O3", "FeO", "MnO", "MgO", "CaO", "Na2O", "K2O"]
for o in ox:
    s2[f"{o}_Hbl"] = s2[f"{o}_Hbl"].fillna(0)
mol_o = sum(s2[f"{o}_Hbl"] / MW[o] * k for o, k in zip(ox, [2, 2, 3, 1, 1, 1, 1, 1, 1]))
r23 = 23 / mol_o
s2["Hbl_Si"] = s2["SiO2_Hbl"] / MW["SiO2"] * r23
s2["Hbl_Al"] = s2["Al2O3_Hbl"] / MW["Al2O3"] * r23 * 2
s2["Hbl_Fe"] = s2["FeO_Hbl"] / MW["FeO"] * r23
s2["Hbl_Mg"] = s2["MgO_Hbl"] / MW["MgO"] * r23
s2["Pl_XAn"] = s2["Pl_Ca"] / (s2["Pl_Ca"] + s2["Pl_Na"] + s2["Pl_K"])
for t in T.values():
    t["Hbl_XFe"] = t["Hbl_Fe"] / (t["Hbl_Fe"] + t["Hbl_Mg"])
s1 = T["S1"]
gs = s1[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
s1["Grt_XGrs"], s1["Grt_XSps"] = s1["Grt_Ca"] / gs, s1["Grt_Mn"] / gs

raw4 = pd.read_excel(DATA / "S4.xls", header=None)
h4 = [norm(h) for h in raw4.iloc[1]]
b4 = raw4.iloc[2:]


def c4(lab):
    return pd.to_numeric(b4.iloc[:, h4.index(norm(lab))], errors="coerce").to_numpy(float)


s4 = pd.DataFrame({"T": c4("T(GB00)"), "P": c4("P(GBPQ)(ave)"), "Hbl_Si": c4("Si (Hbl)"),
                   "Hbl_Al": c4("Al (Hbl)"), "Hbl_Fe": c4("Fe (Hbl)"), "Hbl_Mg": c4("Mg (Hbl)"),
                   "Pl_Ca": c4("Ca(Pl)"), "Pl_Na": c4("Na(Pl)"), "Pl_K": c4("K(Pl)"),
                   "Grt_Ca": c4("Ca(Grt)"), "Grt_Mn": c4("Mn(Grt)"), "Grt_Fe": c4("Fe(Grt)"),
                   "Grt_Mg": c4("Mg(Grt)")}).dropna(subset=["T"])
s4["Hbl_XFe"] = s4["Hbl_Fe"] / (s4["Hbl_Fe"] + s4["Hbl_Mg"])
s4["Pl_XAn"] = s4["Pl_Ca"] / (s4["Pl_Ca"] + s4["Pl_Na"] + s4["Pl_K"])
g4 = s4[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
s4["Grt_XGrs"], s4["Grt_XSps"] = s4["Grt_Ca"] / g4, s4["Grt_Mn"] / g4
for k, t in T.items():
    log.info("%s: %d experiments from %d studies; T %.0f-%.0f C, P %.1f-%.1f kbar", k, len(t),
             t["Study"].nunique(), t["T_exp"].min(), t["T_exp"].max(), t["P_exp"].min(), t["P_exp"].max())
log.info("S4 natural rocks: %d; T(GB00) %.0f-%.0f C, P(GBPQ) %.1f-%.1f kbar", len(s4),
         s4["T"].min(), s4["T"].max(), s4["P"].min(), s4["P"].max())

# =============================================================================
# 4. ACCURACY AGAINST THE EXPERIMENTS
# =============================================================================
rows, failed, store = [], [], {}
for k, (m, (tab, _, q, cal_year, grp)) in enumerate(METHODS.items()):
    d = T[tab]
    ref_col, band, lim = ("T_exp", BAND_T, PLAUSIBLE_T) if q == "T" else ("P_exp", BAND_P, PLAUSIBLE_P)
    bad = d[m].notna() & ~d[m].between(*lim)
    for i in d.index[bad]:
        failed.append(dict(Method=m, Study=d.at[i, "Study"], Run=d.at[i, "Run"], Value=d.at[i, m]))
    ok = (d[m].notna() & d[m].between(*lim) & d[ref_col].notna()).to_numpy()
    ref, est, g = d.loc[ok, ref_col].to_numpy(float), d.loc[ok, m].to_numpy(float), d.loc[ok, "Study"].to_numpy()
    indep = (d.loc[ok, "Study_year"] > cal_year).to_numpy()
    guess = loso_mean_guess(ref, g)
    store[m] = (ref, est, g, indep, q)
    a = agreement(ref, est, band)
    rng = np.random.default_rng(RANDOM_SEED + k)
    bmae, bbias, bguess = [], [], []
    for _ in range(N_BOOT):
        w = cluster_weights(g, rng)
        bmae.append(np.sum(w * np.abs(est - ref)) / w.sum())
        bbias.append(np.sum(w * (est - ref)) / w.sum())
        bguess.append(np.sum(w * np.abs(guess - ref)) / w.sum())
    bmae, bguess = np.array(bmae), np.array(bguess)
    diff = bmae - bguess
    row = dict(Method=m, Group=grp, Quantity=q, Table=tab, Calibration_year=cal_year,
               N_studies=len(set(g)), **a,
               Bias_CI_low=np.percentile(bbias, 2.5), Bias_CI_high=np.percentile(bbias, 97.5),
               MAE_CI_low=np.percentile(bmae, 2.5), MAE_CI_high=np.percentile(bmae, 97.5),
               MAE_mean_guess=np.abs(guess - ref).mean(),
               Beats_mean_guess=bool(np.percentile(diff, 97.5) < 0),
               N_independent=int(indep.sum()),
               N_impossible_negative=int((est < 0).sum()) if q == "P" else 0)
    if indep.sum() >= 5:
        ai = agreement(ref[indep], est[indep], band)
        row.update(MAE_independent=ai["MAE"], Bias_independent=ai["Bias"],
                   Within_band_independent_pct=ai["Within_band_pct"])
    if (~indep).sum() >= 5:
        row.update(MAE_possibly_in_calibration=np.abs(est[~indep] - ref[~indep]).mean())
    rows.append(row)
res = pd.DataFrame(rows)
failed = pd.DataFrame(failed)
unit = {"T": "C", "P": "kbar"}
log.info("ACCURACY AGAINST EXPERIMENTS (band: +/-%g C, +/-%g kbar):\n%s", BAND_T, BAND_P,
         res[["Method", "Quantity", "N", "N_studies", "r", "Bias", "SD", "MAE", "MAE_CI_low",
              "MAE_CI_high", "CCC", "Within_band_pct", "MAE_mean_guess", "Beats_mean_guess",
              "N_independent", "MAE_independent"]].round(2).to_string(index=False))
log.info("Implausible outputs removed: %d", len(failed))

# =============================================================================
# 5. COVERAGE: EXPERIMENTS VS NATURAL ROCKS (S4)
# =============================================================================
cov_rows = []
for var, lab in (("T_exp", "Temperature (C)"), ("P_exp", "Pressure (kbar)"), ("Hbl_Si", "Si(Hbl) apfu"),
                 ("Hbl_Al", "Al(Hbl) apfu"), ("Hbl_XFe", "Fe/(Fe+Mg) Hbl"), ("Pl_XAn", "An(Pl)"),
                 ("Grt_XGrs", "Grs(Grt)"), ("Grt_XSps", "Sps(Grt)")):
    nat = s4[{"T_exp": "T", "P_exp": "P"}.get(var, var)].dropna()
    for tab, d in T.items():
        if var not in d or d[var].notna().sum() == 0:
            continue
        e = d[var].dropna()
        lo, hi = e.min(), e.max()
        cov_rows.append(dict(Variable=lab, Experiments=tab, Exp_min=lo, Exp_max=hi,
                             Exp_median=e.median(), Natural_min=nat.min(), Natural_max=nat.max(),
                             Natural_median=nat.median(),
                             Pct_natural_inside_exp_range=100 * nat.between(lo, hi).mean()))
cov = pd.DataFrame(cov_rows)
log.info("COVERAGE (share of S4 natural rocks inside the experimental range):\n%s",
         cov.round(2).to_string(index=False))

# =============================================================================
# 6. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
R = res.set_index("Method")


def parity(ax, m, letter):
    ref, est, g, indep, q = store[m]
    band, u = (BAND_T, "\u00b0C") if q == "T" else (BAND_P, "kbar")
    lo = min(ref.min(), est.min()) - (30 if q == "T" else 1)
    hi = max(ref.max(), est.max()) + (30 if q == "T" else 1)
    line = np.array([lo, hi])
    ax.scatter(ref[indep], est[indep], s=30, color=COL[m], edgecolor="k", lw=0.4,
               label="study after calibration (independent)")
    ax.scatter(ref[~indep], est[~indep], s=30, facecolor="white", edgecolor=COL[m], lw=1.2,
               label="study before calibration")
    ax.plot(line, line, "k--", lw=1.3)
    ax.plot(line, line + band, ":", color="0.4")
    ax.plot(line, line - band, ":", color="0.4")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), title=f"({letter}) {m}",
           xlabel=f"Experimental {'T' if q == 'T' else 'P'} ({u})",
           ylabel=f"Calculated {'T' if q == 'T' else 'P'} ({u})")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    r = R.loc[m]
    ax.text(0.03, 0.97, f"N = {int(r['N'])} ({int(r['N_studies'])} studies)\nBias = {r['Bias']:+.{0 if q == 'T' else 2}f} {u}\n"
                        f"MAE = {r['MAE']:.{0 if q == 'T' else 2}f} {u}\nCCC = {r['CCC']:.2f}\n"
                        f"Within \u00b1{band:g} = {r['Within_band_pct']:.0f}%\n"
                        f"Mean guess MAE = {r['MAE_mean_guess']:.{0 if q == 'T' else 2}f}",
            transform=ax.transAxes, va="top", fontsize=8.5, bbox=dict(fc="white", ec="0.6"))


# Fig 1 — Grt-Hbl thermometers vs experiments (S1)
ms = [m for m in METHODS if METHODS[m][0] == "S1"]
fig, axes = plt.subplots(2, 3, figsize=(16, 11))
for ax, m, L in zip(axes.ravel(), ms, "abcdef"):
    parity(ax, m, L)
axes[1, 2].legend(fontsize=8, loc="lower right")
fig.suptitle("Step 18.1 \u2014 Garnet\u2013hornblende thermometers against experimental temperature "
             "(Table S1)", fontsize=15, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig1_GrtHbl_thermometers_vs_experiments.{ext}", dpi=300)
plt.close(fig)

# Fig 2a / 2b — Hbl-Pl / Hbl thermometers and barometers vs experiments (S2), as two figures
#   so that thermometers and barometers can be shown and discussed separately
HBL_FIGS = [("Fig2a_Hbl_thermometers_vs_experiments",
             ["Hbl-Pl90", "Hbl-Pl94", "Hbl-Pl21", "Hbl97-T"], (21, 6.1),
             "Hornblende\u2013plagioclase and hornblende thermometers against experimental "
             "temperature (Table S2; T calculated at experimental P)"),
            ("Fig2b_Hbl_barometers_vs_experiments",
             ["Hbl-Pl07-P", "Hbl-Pl15-P", "Hbl97-P"], (16, 6.3),
             "Hornblende\u2013plagioclase and hornblende barometers against experimental "
             "pressure\n(Table S2; P calculated at experimental T)")]
for name, ms, size, title in HBL_FIGS:
    fig, axes = plt.subplots(1, len(ms), figsize=size)
    for ax, m, L in zip(axes, ms, "abcd"):
        parity(ax, m, L)
    h = [plt.Line2D([], [], ls="", marker="o", ms=7, mfc="0.35", mec="k"),
         plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec="0.35", mew=1.3)]
    lab = ["Filled: study published after the method's calibration (independent test)",
           "Open: earlier study (may have been used to calibrate it)"]
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=2, fontsize=10.5,
               frameon=False)
    fig.suptitle("Step 18.1 \u2014 " + title, fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.90 if "\n" in title else 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

# Fig 3 — summary: MAE with CI vs the mean-guess baseline
fig, axes = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw=dict(width_ratios=[10, 3]))
for ax, q, u in ((axes[0], "T", "\u00b0C"), (axes[1], "P", "kbar")):
    d = res[res["Quantity"] == q].reset_index(drop=True)
    x = np.arange(len(d))
    ax.bar(x, d["MAE"], 0.6, color=[COL[m] for m in d["Method"]], edgecolor="k", lw=0.4,
           label="MAE vs experiment")
    ax.errorbar(x, d["MAE"], yerr=[d["MAE"] - d["MAE_CI_low"], d["MAE_CI_high"] - d["MAE"]],
                fmt="none", ecolor="k", capsize=3)
    ax.scatter(x, d["MAE_mean_guess"], marker="_", s=900, color="#c0392b", lw=2.5, zorder=5,
               label="'guess the mean' baseline")
    for xi, b in zip(x, d["Beats_mean_guess"]):
        ax.text(xi, 0.02 * ax.get_ylim()[1] if False else 0, "", ha="center")
    ax.axhline(BAND_T if q == "T" else BAND_P, color="0.4", ls=":", lw=1.2,
               label=f"\u00b1{BAND_T if q == 'T' else BAND_P:g} {u}")
    ax.set_xticks(x)
    ax.set_xticklabels(d["Method"], rotation=35, ha="right")
    ax.set_ylabel(f"MAE against experiment ({u}), 95% CI")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    top = ax.get_ylim()[1]
    for xi, (b, n) in enumerate(zip(d["Beats_mean_guess"], d["N"])):
        ax.text(xi, top * 0.97, ("beats guess*" if b else "not better\nthan guess") + f"\nn={n}",
                ha="center", va="top", fontsize=7.5, color="#1e8449" if b else "#c0392b")
axes[0].set_title("(a) Thermometers")
axes[1].set_title("(b) Barometers (S2)")
axes[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
fig.suptitle("Step 18.1 \u2014 Which methods recover the experimental conditions?", fontsize=15,
             weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig3_summary_MAE_vs_mean_guess.{ext}", dpi=300)
plt.close(fig)

# Fig 4 — coverage of natural rocks by experiments
fig, axes = plt.subplots(1, 4, figsize=(22, 5.6))
ax = axes[0]
ax.scatter(s4["T"], s4["P"], s=22, color="0.55", label="S4 natural rocks (GB00, GBPQ)")
ax.scatter(s1["T_exp"], s1["P_exp"], s=34, marker="s", color="#9467bd", edgecolor="k", lw=0.4,
           label="S1 Grt-Hbl experiments")
ax.scatter(s2["T_exp"], s2["P_exp"], s=34, marker="^", color="#17becf", edgecolor="k", lw=0.4,
           label="S2 Hbl-Pl experiments")
ax.set(xlabel="Temperature (\u00b0C)", ylabel="Pressure (kbar)", title="(a) P\u2013T coverage")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax = axes[1]
ax.scatter(s4["Hbl_Si"], s4["Hbl_Al"], s=22, color="0.55", label="S4")
ax.scatter(s1["Hbl_Si"], s1["Hbl_Al"], s=34, marker="s", color="#9467bd", edgecolor="k", lw=0.4, label="S1")
ax.scatter(s2["Hbl_Si"], s2["Hbl_Al"], s=34, marker="^", color="#17becf", edgecolor="k", lw=0.4, label="S2")
ax.set(xlabel="Si (Hbl, apfu)", ylabel="Al (Hbl, apfu)", title="(b) Hornblende composition")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax = axes[2]
bins = np.linspace(0, 1, 21)
ax.hist(s4["Pl_XAn"].dropna(), bins=bins, alpha=0.6, color="0.55", label="S4", density=True)
ax.hist(s2["Pl_XAn"].dropna(), bins=bins, alpha=0.6, color="#17becf", label="S2", density=True)
ax.set(xlabel="An (plagioclase)", ylabel="density", title="(c) Plagioclase An")
ax.legend(fontsize=8)
ax = axes[3]
ax.scatter(s4["Grt_XGrs"], s4["Grt_XSps"], s=22, color="0.55", label="S4")
ax.scatter(s1["Grt_XGrs"], s1["Grt_XSps"], s=34, marker="s", color="#9467bd", edgecolor="k", lw=0.4, label="S1")
ax.set(xlabel="Grs (garnet)", ylabel="Sps (garnet)", title="(d) Garnet composition")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.suptitle("Step 18.1 \u2014 Do the experiments cover the natural rocks of Table S4?", fontsize=15,
             weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.91))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig4_experiments_vs_natural_coverage.{ext}", dpi=300)
plt.close(fig)
log.info("Figures saved: %s", FIG)

# =============================================================================
# 7. KEY FINDINGS AND WORKBOOK
# =============================================================================
findings = []
for q, u, nd in (("T", "C", 0), ("P", "kbar", 2)):
    d = res[res["Quantity"] == q].sort_values("MAE")
    for _, r in d.iterrows():
        txt = (f"{r['Method']}: MAE {r['MAE']:.{nd}f} {u} (CI {r['MAE_CI_low']:.{nd}f}-{r['MAE_CI_high']:.{nd}f}), "
               f"bias {r['Bias']:+.{nd}f}, CCC {r['CCC']:.2f}, {r['Within_band_pct']:.0f}% within "
               f"+/-{BAND_T if q == 'T' else BAND_P:g} {u}; mean-guess MAE {r['MAE_mean_guess']:.{nd}f} -> "
               + ("significantly better than guessing" if r["Beats_mean_guess"] else
                  "not significantly better than guessing"))
        if r["N_impossible_negative"]:
            txt += f"; {int(r['N_impossible_negative'])} negative (impossible) pressures"
        if pd.notna(r.get("MAE_independent", np.nan)):
            txt += f"; independent studies only (n={int(r['N_independent'])}): MAE {r['MAE_independent']:.{nd}f}"
        findings.append(txt + ".")
for f in findings:
    log.info("FINDING: %s", f)

readme = pd.DataFrame({"Item": ["Purpose", "Reference", "Fixed mode", "Mean guess", "Independent",
                                "CIs", "Caveats"], "Description": [
    "Test thermometers (S1, S2) and PH/Hbl barometers (S2) against known experimental conditions",
    "Experimental T and P (true values)",
    "Thermometers computed at experimental P; barometers at experimental T (values from S1/S2)",
    "Leave-one-study-out mean of the experimental T (or P): the 'no method' baseline; "
    "'beats' = 95% CI of (MAE method - MAE guess) entirely below 0",
    "Runs from studies published after the method's calibration year; earlier runs MAY have been "
    "in the calibration data set (not checked run by run)",
    f"Publication-cluster bootstrap ({N_BOOT}) by study",
    "Experiments are mostly high-T igneous/melting runs; natural S4 rocks are 500-800 C "
    "metamorphic rocks: see Coverage sheet and Fig 4"]})
with pd.ExcelWriter(OUT / "Step18_1_Experimental_Validation.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    res.to_excel(xw, sheet_name="Accuracy_vs_experiments", index=False)
    cov.to_excel(xw, sheet_name="Coverage_vs_natural", index=False)
    (failed if len(failed) else pd.DataFrame({"Note": ["none"]})).to_excel(
        xw, sheet_name="Failed_outputs", index=False)
    for k, d in T.items():
        d.drop(columns=[c for c in d.columns if c.endswith("_Hbl") and "O" in c]).to_excel(
            xw, sheet_name=f"{k}_data", index=False)
log.info("Workbook saved: %s", OUT)
