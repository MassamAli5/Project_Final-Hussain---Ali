# -*- coding: utf-8 -*-
"""
STEP 16.1 — GBPQ BAROMETER BASELINE: VALIDATION AGAINST GASP (Table S3)
=======================================================================
Self-contained script for Spyder: save in the project folder, press F5.

Purpose
-------
GBPQ (Wu et al. 2004) is the pressure baseline used to compare the GHPQ,
PH and Hbl geobarometers. Here GBPQ is validated against the experimentally
calibrated GASP geobarometer (Holdaway 2001) on 2084 Al2SiO5-bearing
metapelites, each iterated with the GB00 geothermometer.

Compared: GBPQ-Mg, GBPQ-Fe and GBPQ average  vs  GASP.

Statistics
----------
N, Pearson r and p, MAE, RMSE, bias, SD of differences, Bland-Altman 95 %
limits of agreement, OLS regression, Lin's concordance (CCC), and 95 %
publication-cluster bootstrap CIs (whole papers resampled, because samples
from one paper are not independent). The difference is also tested against
temperature and pressure, and summarised by Al2SiO5 assemblage.

Inputs   data/raw/S3.xls  (and data/raw/S4.xls for the P-T window of the natural rocks)
Outputs  results/Step16_1_Baseline_Validation/
         Step16_1_Baseline_Validation.xlsx
         Step16_1_Baseline_Validation.log
         baseline_uncertainty.json          (used by later steps)
         figures/Fig16_1_GASP_vs_GBPQ.png / .pdf / .tiff
"""

# =============================================================================
# 0. IMPORTS
# =============================================================================
import json
import logging
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# 1. SETTINGS
# =============================================================================
# Project folder that contains the "data" folder (S3.xls, S4.xls).
# Change this line if your project is somewhere else.
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step

S3_FILE = BASE_DIR / "data" / "raw" / "S3.xls"
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
OUT = BASE_DIR / "results" / "Step16_1_Baseline_Validation"
FIG = BASE_DIR / "figures" / OUT.name

RANDOM_SEED = 20261219
N_BOOT = 2000              # publication-cluster bootstrap iterations
AGREEMENT_BAND = 1.0       # +/- kbar lines on the parity plots
HIST_BINS = 40

COMPARISONS = [            # (column, label used in tables and figure)
    ("P_GBPQ_Mg", "GBPQ-Mg"),
    ("P_GBPQ_Fe", "GBPQ-Fe"),
    ("P_GBPQ_Avg", "GBPQ average"),
]

# S3 header labels, verified before renaming (header is on the 2nd row)
S3_HEADER_ROW = 1
S3_SPEC = [
    ("Source", "Source"), ("Rock", "Rock"), ("Sample", "Sample"),
    ("Al2SiO5", "Al2SiO5"), ("Opaque", "Opaque"),
    ("T (GB00)", "T_GASP_pair"), ("P (GASP)", "P_GASP"),
    ("T (GB00)", "T_GBPQ_pair"), ("P (GBPQ-Mg)", "P_GBPQ_Mg"), ("P (GBPQ-Fe)", "P_GBPQ_Fe"),
    ("Fe(Bt)", "Bt_Fe"), ("Mg(Bt)", "Bt_Mg"), ("AlVI(Bt)", "Bt_AlVI"), ("Ti(Bt)", "Bt_Ti"),
    ("Ca(Pl)", "Pl_Ca"), ("Na(Pl)", "Pl_Na"), ("K(Pl)", "Pl_K"),
    ("Fe(Grt)", "Grt_Fe"), ("Mg(Grt)", "Grt_Mg"), ("Ca(Grt)", "Grt_Ca"), ("Mn(Grt)", "Grt_Mn"),
]
S4_HEADER_ROW = 1
S4_SPEC_PREFIX = [
    ("Source", "Source"), ("Rock", "Rock"), ("Sample", "Sample"),
    ("Al2SiO5", "Al2SiO5"), ("Opaque", "Opaque"),
    ("T(GB00)", "REF_T_GB00"), ("P(GBPQ)(ave)", "REF_P_GBPQ"),
]

# =============================================================================
# 2. HELPER FUNCTIONS
# =============================================================================
def setup_logger(out_dir, name):
    for _d in (out_dir, FIG, LOG_DIR): _d.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(name)
    lg.handlers.clear()
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for h in (logging.FileHandler(LOG_DIR / f"{name}.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def norm_label(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read_verified_table(path, header_row, spec, prefix_only=False):
    """Read the table, check each header label against `spec`, rename."""
    raw = pd.read_excel(path, header=None)
    hdr = raw.iloc[header_row]
    named = [i for i in range(raw.shape[1])
             if pd.notna(hdr.iloc[i]) and str(hdr.iloc[i]).strip() != ""]
    if prefix_only:
        named = named[:len(spec)]
    if len(named) != len(spec):
        raise ValueError(f"{path.name}: {len(named)} labelled columns, expected {len(spec)}")
    for i, (expected, new) in zip(named, spec):
        if norm_label(hdr.iloc[i]) != norm_label(expected):
            raise ValueError(f"{path.name} col {i}: found '{hdr.iloc[i]}', expected '{expected}'")
    df = raw.iloc[header_row + 1:, named].copy()
    df.columns = [new for _, new in spec]
    df = df.reset_index(drop=True)
    for c in df.columns:
        if c not in {"Source", "Rock", "Sample", "Al2SiO5", "Opaque"}:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.copy()


def publication_key(s):
    """'Zeh A and Holness MB (2003) ...' -> 'zeh_2003'."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().strip()
    m = re.search(r"(?<!\d)(19|20)\d{2}[a-z]?(?!\d)", s)
    year = m.group(0) if m else "nd"
    first = re.split(r"[\s,\.\(]+", re.sub(r"^[^A-Za-z]+", "", s))[0].lower()
    return f"{first}_{year}"


def title_stub(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    m = re.search(r"(?<!\d)(19|20)\d{2}[a-z]?(?!\d)\)?\.?", s)
    return re.sub(r"[^a-z]", "", (s[m.end():] if m else "").lower())[:30]


def assign_publication_keys(sources):
    """Same first author + year but different titles -> separate papers."""
    base = sources.map(publication_key)
    keys = base.copy()
    for k in base.unique():
        idx = base.index[base == k]
        stubs = sources[idx].map(title_stub)
        titled = sorted({t for t in stubs if len(t) >= 10})
        if len(titled) > 1:
            lab = {t: f"{k}_{chr(97 + i)}" for i, t in enumerate(titled)}
            keys[idx] = [lab.get(t, k) for t in stubs]
    return keys


def compare(ref, est):
    """All agreement statistics of `est` (GBPQ) against `ref` (GASP)."""
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    d = est - ref
    r, p = stats.pearsonr(ref, est)
    reg = stats.linregress(ref, est)
    bias, sd = d.mean(), d.std(ddof=1)
    cov = np.mean((ref - ref.mean()) * (est - est.mean()))
    ccc = 2 * cov / (ref.var() + est.var() + (ref.mean() - est.mean()) ** 2)
    return dict(N=len(d), Pearson_r=r, Pearson_p=p,
                MAE_kbar=np.abs(d).mean(), RMSE_kbar=np.sqrt((d ** 2).mean()),
                Bias_kbar=bias, Difference_SD_kbar=sd,
                Bland_Altman_Lower_LoA_kbar=bias - 1.96 * sd,
                Bland_Altman_Upper_LoA_kbar=bias + 1.96 * sd,
                Regression_slope=reg.slope, Regression_intercept=reg.intercept,
                Lin_CCC=ccc,
                Pct_within_0p5_kbar=100 * np.mean(np.abs(d) <= 0.5),
                Pct_within_1p0_kbar=100 * np.mean(np.abs(d) <= 1.0))


def cluster_bootstrap_ci(groups, ref, est, seed=RANDOM_SEED):
    """95 % CIs of bias, MAE and RMSE resampling whole publications."""
    rng = np.random.default_rng(seed)
    d = np.asarray(est, float) - np.asarray(ref, float)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    G = inv.max() + 1
    boot = np.empty((N_BOOT, 3))
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[inv]
        sw = w.sum()
        boot[b] = [(w * d).sum() / sw, (w * np.abs(d)).sum() / sw,
                   np.sqrt((w * d ** 2).sum() / sw)]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return dict(Bias_CI_low=lo[0], Bias_CI_high=hi[0], MAE_CI_low=lo[1],
                MAE_CI_high=hi[1], RMSE_CI_low=lo[2], RMSE_CI_high=hi[2])


def cluster_slope_ci(x, y, groups, seed=RANDOM_SEED):
    """OLS slope of y on x with a publication-cluster bootstrap 95 % CI."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(inv.max() + 1)]
    boot = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        boot.append(np.polyfit(x[pick], y[pick], 1)[0])
    return np.percentile(boot, [2.5, 97.5])


# =============================================================================
# 3. LOAD AND PREPARE DATA
# =============================================================================
STEP = "Step16_1_Baseline_Validation"
log = setup_logger(OUT, STEP)
log.info("=" * 78)
log.info("STEP 16.1 — GBPQ BASELINE VALIDATION AGAINST GASP (Table S3)")
log.info("=" * 78)

s3 = read_verified_table(S3_FILE, S3_HEADER_ROW, S3_SPEC)
n_raw = len(s3)
s3 = s3.dropna(subset=["Source", "P_GASP", "P_GBPQ_Mg", "P_GBPQ_Fe",
                       "T_GASP_pair", "T_GBPQ_pair"]).reset_index(drop=True)
s3["PubKey"] = assign_publication_keys(s3["Source"])
s3["P_GBPQ_Avg"] = s3[["P_GBPQ_Mg", "P_GBPQ_Fe"]].mean(axis=1)
s3["Mean_T_C"] = s3[["T_GASP_pair", "T_GBPQ_pair"]].mean(axis=1)
for col, lab in COMPARISONS:
    s3[f"Diff_{col}_minus_GASP"] = s3[col] - s3["P_GASP"]
log.info("Rows read: %d | complete paired observations: %d | publications: %d",
         n_raw, len(s3), s3["PubKey"].nunique())
log.info("Assemblages:\n%s", s3["Al2SiO5"].value_counts().to_string())

# =============================================================================
# 4. OVERALL COMPARISON (+ publication-cluster CIs)
# =============================================================================
overall = []
for col, lab in COMPARISONS:
    row = dict(Comparison=lab, N_publications=s3["PubKey"].nunique(),
               **compare(s3["P_GASP"], s3[col]))
    row.update(cluster_bootstrap_ci(s3["PubKey"], s3["P_GASP"], s3[col]))
    overall.append(row)
overall = pd.DataFrame(overall)
for _, r in overall.iterrows():
    log.info("%-13s N=%d | r=%.5f | MAE=%.5f | RMSE=%.5f (95%% CI %.3f-%.3f) | Bias=%+.5f",
             r["Comparison"], r["N"], r["Pearson_r"], r["MAE_kbar"], r["RMSE_kbar"],
             r["RMSE_CI_low"], r["RMSE_CI_high"], r["Bias_kbar"])

# =============================================================================
# 5. BY Al2SiO5 ASSEMBLAGE
# =============================================================================
by_lith = []
for lith, g in s3.groupby("Al2SiO5"):
    for col, lab in COMPARISONS:
        by_lith.append(dict(Lithology=lith, Comparison=lab,
                            N_publications=g["PubKey"].nunique(),
                            **compare(g["P_GASP"], g[col])))
by_lith = pd.DataFrame(by_lith)
log.info("Lithology-specific records: %d", len(by_lith))

# =============================================================================
# 6. DOES THE DIFFERENCE DEPEND ON TEMPERATURE OR PRESSURE?
# =============================================================================
dep = []
d_avg = s3["Diff_P_GBPQ_Avg_minus_GASP"]
for x, lab, unit in ((s3["Mean_T_C"], "Mean temperature of GASP and GBPQ", "kbar/degC"),
                     (s3["P_GASP"], "GASP pressure", "kbar/kbar")):
    reg = stats.linregress(x, d_avg)
    lo, hi = cluster_slope_ci(x, d_avg, s3["PubKey"])
    dep.append(dict(Predictor=lab, Pearson_r=reg.rvalue, p_value=reg.pvalue,
                    Slope=reg.slope, Intercept=reg.intercept, Unit=unit,
                    Slope_cluster_CI_low=lo, Slope_cluster_CI_high=hi,
                    Significant_cluster_CI=bool(lo > 0 or hi < 0)))
dependence = pd.DataFrame(dep)
log.info("Difference vs temperature / pressure:\n%s",
         dependence.round(6).to_string(index=False))

# =============================================================================
# 7. BASELINE UNCERTAINTY FOR LATER STEPS (P-T window of the S4 rocks)
# =============================================================================
s4 = read_verified_table(S4_FILE, S4_HEADER_ROW, S4_SPEC_PREFIX, prefix_only=True)
s4 = s4[s4["Source"].notna()]
win = s3["P_GASP"].between(s4["REF_P_GBPQ"].min(), s4["REF_P_GBPQ"].max()) & \
      s3["T_GASP_pair"].between(s4["REF_T_GB00"].min(), s4["REF_T_GB00"].max())
w_stats = compare(s3.loc[win, "P_GASP"], s3.loc[win, "P_GBPQ_Avg"])
w_ci = cluster_bootstrap_ci(s3.loc[win, "PubKey"], s3.loc[win, "P_GASP"],
                            s3.loc[win, "P_GBPQ_Avg"])
uncertainty = dict(
    GBPQ_vs_GASP_RMSE_all=float(overall.loc[2, "RMSE_kbar"]),
    GBPQ_vs_GASP_RMSE_S4_window=float(w_stats["RMSE_kbar"]),
    GBPQ_vs_GASP_RMSE_S4_window_CI=[float(w_ci["RMSE_CI_low"]), float(w_ci["RMSE_CI_high"])],
    N_S4_window=int(w_stats["N"]),
    S4_window_P_kbar=[float(s4["REF_P_GBPQ"].min()), float(s4["REF_P_GBPQ"].max())],
    S4_window_T_C=[float(s4["REF_T_GB00"].min()), float(s4["REF_T_GB00"].max())],
    GB00_T_difference_RMSE_C=float(np.sqrt(((s3["T_GBPQ_pair"] - s3["T_GASP_pair"]) ** 2).mean())),
)
with open(OUT / "baseline_uncertainty.json", "w", encoding="utf-8") as f:
    json.dump(uncertainty, f, indent=2)
log.info("GBPQ vs GASP inside the S4 P-T window: N=%d, RMSE=%.3f kbar",
         w_stats["N"], w_stats["RMSE_kbar"])

# =============================================================================
# 8. FIGURE (A1-A3 parity, B Bland-Altman, C histogram, D difference vs T)
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.0})
BLUE, RED, GREEN, PURPLE = "#2b7bb9", "#c62828", "#4caf50", "#9e8fd0"

fig = plt.figure(figsize=(20, 12.5))
gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.28)
lims = (min(s3["P_GASP"].min(), s3[["P_GBPQ_Mg", "P_GBPQ_Fe"]].min().min()) - 0.4,
        max(s3["P_GASP"].max(), s3[["P_GBPQ_Mg", "P_GBPQ_Fe"]].max().max()) + 0.4)
line = np.array(lims)
ylabels = {"P_GBPQ_Mg": "GBPQ-Mg pressure (kbar)", "P_GBPQ_Fe": "GBPQ-Fe pressure (kbar)",
           "P_GBPQ_Avg": "GBPQ average pressure (kbar)"}

for k, (col, lab) in enumerate(COMPARISONS):
    ax = fig.add_subplot(gs[0, k])
    st = overall.loc[k]
    ax.scatter(s3["P_GASP"], s3[col], s=12, color=BLUE, alpha=0.35, edgecolor="none")
    ax.plot(line, line, "k--", lw=2, label="1:1 identity line")
    ax.plot(line, line + AGREEMENT_BAND, ":", color=RED, lw=1.6,
            label=f"Upper boundary (+{AGREEMENT_BAND:.1f} kbar)")
    ax.plot(line, line - AGREEMENT_BAND, ":", color=RED, lw=1.6,
            label=f"Lower boundary (\u2212{AGREEMENT_BAND:.1f} kbar)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"A{k + 1}. {lab} versus GASP", fontsize=14, weight="bold")
    ax.set_xlabel("GASP pressure (kbar)", fontsize=12)
    ax.set_ylabel(ylabels[col], fontsize=12)
    ax.grid(alpha=0.25)
    ax.text(0.03, 0.97,
            f"N = {int(st['N']):,}\nr = {st['Pearson_r']:.4f}\nMAE = {st['MAE_kbar']:.3f} kbar\n"
            f"RMSE = {st['RMSE_kbar']:.3f} kbar\nBias = {st['Bias_kbar']:+.3f} kbar",
            transform=ax.transAxes, va="top", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6"))
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

# B. Bland-Altman (GBPQ average)
st = overall.loc[2]
ax = fig.add_subplot(gs[1, 0])
mean_p = (s3["P_GASP"] + s3["P_GBPQ_Avg"]) / 2
ax.scatter(mean_p, d_avg, s=12, color=BLUE, alpha=0.35, edgecolor="none")
ax.axhline(0, color="0.5", lw=1)
ax.axhline(st["Bias_kbar"], color="k", lw=2, label=f"Mean bias = {st['Bias_kbar']:+.3f} kbar")
ax.axhline(st["Bland_Altman_Lower_LoA_kbar"], color=RED, ls="--", lw=1.6,
           label=f"Lower 95% LoA = {st['Bland_Altman_Lower_LoA_kbar']:.3f}")
ax.axhline(st["Bland_Altman_Upper_LoA_kbar"], color=RED, ls="--", lw=1.6,
           label=f"Upper 95% LoA = {st['Bland_Altman_Upper_LoA_kbar']:+.3f}")
ax.set_title("B. Bland\u2013Altman agreement: GBPQ average", fontsize=14, weight="bold")
ax.set_xlabel("Mean of GASP and GBPQ average pressure (kbar)", fontsize=12)
ax.set_ylabel("GBPQ average \u2212 GASP (kbar)", fontsize=12)
ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
ax.grid(alpha=0.25)

# C. Histogram of differences
ax = fig.add_subplot(gs[1, 1])
ax.hist(d_avg, bins=HIST_BINS, color=GREEN, edgecolor="white", alpha=0.9)
ax.axvline(0, color="k", lw=2, label="Zero difference")
ax.axvline(st["Bias_kbar"], color=RED, ls="--", lw=2, label=f"Mean = {st['Bias_kbar']:+.3f} kbar")
ax.set_title("C. Distribution of paired pressure differences", fontsize=14, weight="bold")
ax.set_xlabel("GBPQ average \u2212 GASP (kbar)", fontsize=12)
ax.set_ylabel("Number of observations", fontsize=12)
ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)
ax.grid(alpha=0.25)

# D. Difference vs mean temperature
dt = dependence.loc[0]
ax = fig.add_subplot(gs[1, 2])
ax.scatter(s3["Mean_T_C"], d_avg, s=12, color=PURPLE, alpha=0.4, edgecolor="none")
ax.axhline(0, color="0.5", lw=1)
xt = np.linspace(s3["Mean_T_C"].min(), s3["Mean_T_C"].max(), 50)
ax.plot(xt, dt["Intercept"] + dt["Slope"] * xt, "k-", lw=2, label="Ordinary least-squares trend")
ax.text(0.03, 0.97, f"Pearson r = {dt['Pearson_r']:.4f}\np = {dt['p_value']:.4f}\n"
        f"Slope = {dt['Slope']:.5f} kbar/\u00b0C",
        transform=ax.transAxes, va="top", fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6"))
ax.set_title("D. Pressure difference versus temperature", fontsize=14, weight="bold")
ax.set_xlabel("Mean temperature of GASP and GBPQ (\u00b0C)", fontsize=12)
ax.set_ylabel("GBPQ average \u2212 GASP (kbar)", fontsize=12)
ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)
ax.grid(alpha=0.25)

fig.suptitle(f"GASP versus GBPQ pressure comparison \u2014 Table S3 (n = {len(s3):,})",
             fontsize=20, weight="bold", y=0.97)
for ext in ("png", "pdf", "tiff"):
    fig.savefig(FIG / f"Fig16_1_GASP_vs_GBPQ.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
log.info("Figure saved: %s", FIG / "Fig16_1_GASP_vs_GBPQ.png")

# =============================================================================
# 9. EXCEL WORKBOOK
# =============================================================================
readme = pd.DataFrame({"Item": [
    "Analysis", "Baseline", "Standard", "Data", "Observations", "Publications",
    "Clustering", "Bland-Altman", "Caveat"], "Value": [
    "GBPQ barometer baseline validated against GASP",
    "GBPQ (Wu et al. 2004): Mg, Fe and average formulations, iterated with GB00",
    "GASP (Holdaway 2001), iterated with GB00 (Holdaway 2000)",
    str(S3_FILE), len(s3), s3["PubKey"].nunique(),
    "CIs resample whole publications (first author + year), 2000 iterations",
    "Limits of agreement = bias +/- 1.96 SD of the differences",
    "GASP and GBPQ share garnet-grossular and plagioclase-anorthite components; "
    "their agreement is partly structural."]})
paired = s3[["PubKey", "Source", "Rock", "Sample", "Al2SiO5", "T_GASP_pair", "P_GASP",
             "T_GBPQ_pair", "P_GBPQ_Mg", "P_GBPQ_Fe", "P_GBPQ_Avg", "Mean_T_C",
             "Diff_P_GBPQ_Mg_minus_GASP", "Diff_P_GBPQ_Fe_minus_GASP",
             "Diff_P_GBPQ_Avg_minus_GASP"]]
xlsx = OUT / "Step16_1_Baseline_Validation.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    overall.to_excel(xw, sheet_name="Overall_Comparison", index=False)
    by_lith.to_excel(xw, sheet_name="Lithology_Comparison", index=False)
    dependence.to_excel(xw, sheet_name="Difference_vs_T_and_P", index=False)
    pd.DataFrame([{k: str(v) for k, v in uncertainty.items()}]).to_excel(
        xw, sheet_name="Baseline_uncertainty", index=False)
    paired.to_excel(xw, sheet_name="Paired_Observations", index=False)
log.info("Workbook saved: %s", xlsx)
log.info("STEP 16.1 COMPLETED")
