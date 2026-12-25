# -*- coding: utf-8 -*-
"""
STEP 18.5 — CALIBRATION CHARACTERISTICS THAT CONTROL PERFORMANCE
================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).
Needs the outputs of Steps 16.3, 17, 18.2, 18.3 and 18.4.

Answers the second half of the research question:
"... identify the mineral-chemistry AND CALIBRATION characteristics controlling performance".

PART 1  Calibration table for all 16 methods (type of calibration, year, number of
        calibrants, P-T range, stated uncertainty, composition limits), taken from the
        papers in the Geothermobarometers folder and the earlier step scripts.
        Items not found in a paper are marked "VERIFY".
PART 2  Coverage: what share of the 88 S4 rocks lies inside each method's calibration
        (P-T range at P GBPQ / T GB00, composition limits, both).
PART 3  Performance inside vs outside the published calibration (conventional error,
        publication-cluster bootstrap CI of the MAE difference), compared with the
        ML-defined domain of Steps 16.4/17/18.2/18.3.
PART 4  Across the 16 methods: does calibration type, coverage, age or stated
        uncertainty explain the relative error (MAE / mean-guess MAE, Step 18.4)?
        16 methods only -> descriptive statistics and Spearman correlations.

OUTPUT  results/Step18_5_Calibration_Characteristics/  (workbook, log, 3 figures)
"""

# =============================================================================
# 0. IMPORTS
# =============================================================================
import logging
import re
import sys
import time
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
OUTS = BASE_DIR / "results"
STEP = "Step18_5_Calibration_Characteristics"
OUT = OUTS / STEP
FIG = BASE_DIR / "figures" / OUT.name
RANDOM_SEED = 20261219
N_BOOT = 2000
INF = np.inf

def wb(step):
    return OUTS / step / f"{step}.xlsx"

S4_HEADER_ROW = 1
S4_LABELS = [
    ("Source", "Source"), ("Sample", "Sample"), ("T(GB00)", "T_GB00"), ("P(GBPQ)(ave)", "P_GBPQ"),
    ("Fe(Grt)", "Grt_Fe"), ("Mg(Grt)", "Grt_Mg"), ("Ca(Grt)", "Grt_Ca"), ("Mn(Grt)", "Grt_Mn"),
    ("Ca(Pl)", "Pl_Ca"), ("Na(Pl)", "Pl_Na"), ("K(Pl)", "Pl_K"),
    ("Si (Hbl)", "Hbl_Si"), ("Ti (Hbl)", "Hbl_Ti"), ("Al (Hbl)", "Hbl_Al"),
    ("Fe (Hbl)", "Hbl_Fe"), ("Mn (Hbl)", "Hbl_Mn"), ("Mg (Hbl)", "Hbl_Mg"),
    ("Ca (Hbl)", "Hbl_Ca"), ("Na (Hbl)", "Hbl_Na"), ("K (Hbl)", "Hbl_K"),
]

# -----------------------------------------------------------------------------
# PART 1 — calibration facts.  P range kbar, T range C (None = not stated / not found).
# Type: "Empirical (natural)", "Thermodynamic (natural assemblages)",
#       "Experimental", "Experimental + natural".
# Limits use cations as in S4 (Hbl 23 O, Grt 12 O, Pl 8 O) or mole fractions (Grt_XSps, Pl_XAn,
# Pl_XOr). Site-specific limits (NaA, NaM4, AlVI) need a structural formula and are listed in
# 'Limits_not_tested'.
# -----------------------------------------------------------------------------
CAL = {
 "GHPQ89": dict(Q="P", Ref="Kohn & Spear (1989)", Year=1989, Type="Empirical (natural)", N_cal=19,
     P=(3.5, 14.0), T=(520, 800), Unc="not stated as one value",
     Lim=[("Hbl_Si", 6.1, 6.6), ("Hbl_Ti", 0, 0.275), ("Hbl_Fe", 1.7, 2.8), ("Hbl_Ca", 1.5, 1.9),
          ("Hbl_K", 0, 0.4), ("Hbl_Al", 2.0, 3.2), ("Hbl_Mg", 0.975, 2.7), ("Hbl_Mn", 0, 0.05),
          ("Hbl_Na", 0.35, 0.6), ("Hbl_CaNaK", 2.1, 2.75), ("Grt_Mn", 0, 0.45), ("Pl_Ca", 0.15, 0.70)],
     NotTested="", Source="Step 16.2 script (paper Table 1; Hbl Mn limit to VERIFY)"),
 "GHPQ90": dict(Q="P", Ref="Kohn & Spear (1990)", Year=1990, Type="Empirical (natural)", N_cal=37,
     P=(2.5, 13.0), T=(500, 800), Unc="not stated as one value",
     Lim=[("Hbl_Al", 1.9, 3.75), ("Hbl_Ti", 0, 0.275), ("Hbl_Ca", 1.5, INF), ("Hbl_Na", 0.3, 0.6),
          ("Hbl_K", 0, 0.4), ("Hbl_XFe", 0.4, 0.6), ("Grt_Mn", 0, 0.45), ("Pl_Ca", 0.15, 0.70)],
     NotTested="", Source="Step 16.2 script (paper Table 5)"),
 "GHPQ00": dict(Q="P", Ref="Dale et al. (2000)", Year=2000, Type="Thermodynamic (natural assemblages)",
     N_cal=74, P=(4.0, 13.0), T=(500, 800), Unc="not stated as one value",
     Lim=[("Hbl_Ti", 0, 0.25), ("Hbl_Mn", 0, 0.12), ("Hbl_K", 0, 0.4)],
     NotTested="NaM4 <= 1.0", Source="Step 16.2 script (paper Conclusions)"),
 "Hbl-Pl07": dict(Q="P", Ref="Hbl-Pl barometer 2007 (paper not in folder)", Year=2007,
     Type="VERIFY", N_cal=np.nan, P=(1.0, 15.0), T=(650, 950), Unc="1 sigma ~0.8-2.0 kbar",
     Lim=[], NotTested="composition limits unknown", Source="Step 17 script; VERIFY all"),
 "Hbl-Pl15": dict(Q="P", Ref="Molina et al. (2015)", Year=2015, Type="Experimental", N_cal=np.nan,
     P=(None, None), T=(650, 1050), Unc="1 sigma ~1.5-2.3 kbar",
     Lim=[("Hbl_Ti", 0.02, INF), ("Hbl_Al", 0.05, INF)], NotTested="",
     Source="Step 17 script; P range to VERIFY"),
 "Hbl97-P": dict(Q="P", Ref="Gerya et al. (1997)", Year=1997, Type="Experimental + natural (VERIFY)",
     N_cal=np.nan, P=(None, None), T=(None, None), Unc="+/-1.2 kbar",
     Lim=[("Pl_XAn", 0.10, INF), ("Hbl_Ca", 1.5, INF)], NotTested="",
     Source="Step 17 script; paper is a scan, P-T range to VERIFY"),
 "Grt-Hbl84": dict(Q="T", Ref="Graham & Powell (1984)", Year=1984, Type="Empirical (natural)", N_cal=np.nan,
     P=(None, None), T=(None, 850), Unc="not stated as one value",
     Lim=[("Grt_XSps", 0, 0.10)], NotTested="low fO2; 'common hornblende' (qualitative)",
     Source="paper text: T < 850 C, XSps < 0.1"),
 "Grt-Hbl85Pe": dict(Q="T", Ref="Perchuk et al. (1985)", Year=1985, Type="Empirical (natural)", N_cal=np.nan,
     P=(None, None), T=(500, None), Unc="not stated",
     Lim=[("Grt_XSps", 0, 0.10)], NotTested="'very low Mn' taken as XSps < 0.1 (VERIFY)",
     Source="paper text: ideal Fe-Mg above 500 C, low-Mn garnet"),
 "Grt-Hbl85Po": dict(Q="T", Ref="Powell (1985), applied to the Graham & Powell set", Year=1985,
     Type="Empirical (natural)", N_cal=np.nan, P=(None, None), T=(None, 850), Unc="not stated",
     Lim=[("Grt_XSps", 0, 0.10)], NotTested="restrictions assumed as in Graham & Powell 1984 (VERIFY)",
     Source="paper text (Table 4 uses the Graham & Powell 1984 calibrants)"),
 "Grt-Hbl90": dict(Q="T", Ref="Perchuk & Lavrent'yeva (1990)", Year=1990, Type="Experimental",
     N_cal=np.nan, P=(None, None), T=(None, None), Unc="not found",
     Lim=[], NotTested="paper not in folder", Source="reference from Grt-Hbl spreadsheet; VERIFY"),
 "Grt-Hbl00D": dict(Q="T", Ref="Dale et al. (2000)", Year=2000, Type="Thermodynamic (natural assemblages)",
     N_cal=74, P=(4.0, 13.0), T=(500, 800), Unc="not stated as one value",
     Lim=[("Hbl_Ti", 0, 0.25), ("Hbl_Mn", 0, 0.12), ("Hbl_K", 0, 0.4)], NotTested="NaM4 <= 1.0",
     Source="same calibration as GHPQ00"),
 "Grt-Hbl00R": dict(Q="T", Ref="Ravna (2000)", Year=2000, Type="Experimental + natural", N_cal=np.nan,
     P=(None, None), T=(None, None), Unc="not found",
     Lim=[], NotTested="paper not in folder", Source="title: synthetic and natural systems; VERIFY ranges"),
 "Hbl-Pl90": dict(Q="T", Ref="Blundy & Holland (1990)", Year=1990, Type="Experimental + natural",
     N_cal=np.nan, P=(1.0, 23.0), T=(500, 1100), Unc="+/-75 C (stated)",
     Lim=[("Hbl_Si", 0, 7.8), ("Pl_XAn", 0, 0.92)], NotTested="",
     Source="paper text: 500-1100 C, Si < 7.8, An < 92; experiments 1-23 kbar"),
 "Hbl-Pl94": dict(Q="T", Ref="Holland & Blundy (1994)", Year=1994, Type="Experimental + natural",
     N_cal=np.nan, P=(1.0, 15.0), T=(400, 1000), Unc="+/-35-40 C (stated)",
     Lim=[("Pl_XAn", 0.10, 0.90), ("Hbl_Si", 6.0, 7.7)], NotTested="NaA > 0.02; AlVI < 1.8",
     Source="paper text: 400-1000 C, 1-15 kbar, An 0.1-0.9, Si 6.0-7.7"),
 "Hbl-Pl21": dict(Q="T", Ref="Molina et al. (2021)", Year=2021, Type="Experimental", N_cal=np.nan,
     P=(None, None), T=(None, None), Unc="+/-50 C, 1 sigma (stated)",
     Lim=[("Hbl_Ca", 1.2, INF), ("Hbl_Ti", 0, 0.4), ("Hbl_K", 0, 0.25), ("Pl_XAn", 0.18, INF),
          ("Pl_XOr", 0, 0.11)], NotTested="NaM4 0.06-0.50; Den parameter",
     Source="paper text: optimal region of use"),
 "Hbl97-T": dict(Q="T", Ref="Gerya et al. (1997)", Year=1997, Type="Experimental + natural (VERIFY)",
     N_cal=np.nan, P=(None, None), T=(None, None), Unc="not found (scan)",
     Lim=[("Pl_XAn", 0.10, INF), ("Hbl_Ca", 1.5, INF)], NotTested="",
     Source="as Hbl97-P; VERIFY"),
}
METHOD_ORDER = list(CAL)
# rock-level conventional values: (step workbook, sheet, column)
ROCK_SRC = {
    "GHPQ89": ("Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ89"),
    "GHPQ90": ("Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ90"),
    "GHPQ00": ("Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ00"),
    "Hbl-Pl07": ("Step17_PH_Hbl_Barometers", "Rock_level_data", "P_HP07"),
    "Hbl-Pl15": ("Step17_PH_Hbl_Barometers", "Rock_level_data", "P_HP15"),
    "Hbl97-P": ("Step17_PH_Hbl_Barometers", "Rock_level_data", "P_Hbl97"),
    "Grt-Hbl84": ("Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_84"),
    "Grt-Hbl85Pe": ("Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_85Pe"),
    "Grt-Hbl85Po": ("Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_85Po"),
    "Grt-Hbl90": ("Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_90"),
    "Grt-Hbl00D": ("Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_00D"),
    "Grt-Hbl00R": ("Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_00R"),
    "Hbl-Pl90": ("Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP90"),
    "Hbl-Pl94": ("Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP94"),
    "Hbl-Pl21": ("Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP21"),
    "Hbl97-T": ("Step18_3_HblPl_Thermometers", "Rock_level_data", "T_Hbl97"),
}
BAND = {"P": 1.0, "T": 50.0}
UNIT = {"P": "kbar", "T": "\u00b0C"}
TYPE_COLORS = {"Empirical (natural)": "#8e44ad", "Thermodynamic (natural assemblages)": "#16a085",
               "Experimental": "#2980b9", "Experimental + natural": "#d35400", "Unknown": "#95a5a6"}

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


def read_s4(path):
    raw = pd.read_excel(path, header=None)
    hdr = [norm_label(h) for h in raw.iloc[S4_HEADER_ROW]]
    out = {}
    for label, new in S4_LABELS:
        hits = [i for i, h in enumerate(hdr) if h == norm_label(label)]
        if not hits:
            raise ValueError(f"S4: column '{label}' not found")
        out[new] = raw.iloc[S4_HEADER_ROW + 1:, hits[0]].to_numpy()
    df = pd.DataFrame(out)
    for c in df.columns:
        if c not in ("Source", "Sample"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[df["Source"].notna()].reset_index(drop=True)


def cluster_weights(groups, rng):
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    return np.bincount(rng.integers(0, G, G), minlength=G)[inv].astype(float)


def boot_mae_diff(abs_err, inside, groups, seed):
    """Cluster-bootstrap CI of MAE(inside) - MAE(outside)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(N_BOOT):
        w = cluster_weights(groups, rng)
        wi, wo = w * inside, w * ~inside
        if wi.sum() > 0 and wo.sum() > 0:
            d.append((wi * abs_err).sum() / wi.sum() - (wo * abs_err).sum() / wo.sum())
    return np.percentile(d, [2.5, 97.5]) if len(d) > 100 else (np.nan, np.nan)


def in_range(x, lo, hi):
    lo = -INF if lo is None else lo
    hi = INF if hi is None else hi
    return (x >= lo) & (x <= hi)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


# =============================================================================
# 3. LOAD DATA
# =============================================================================
log = setup_logger(OUT, STEP)
t0 = time.time()
log.info("=" * 78)
log.info("STEP 18.5 — CALIBRATION CHARACTERISTICS THAT CONTROL PERFORMANCE")
log.info("=" * 78)
df = read_s4(S4_FILE)
gsum = df[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
df["Grt_XSps"] = df["Grt_Mn"] / gsum
plsum = df["Pl_Ca"] + df["Pl_Na"] + df["Pl_K"]
df["Pl_XAn"], df["Pl_XOr"] = df["Pl_Ca"] / plsum, df["Pl_K"] / plsum
df["Hbl_XFe"] = df["Hbl_Fe"] / (df["Hbl_Fe"] + df["Hbl_Mg"])
df["Hbl_CaNaK"] = df["Hbl_Ca"] + df["Hbl_Na"] + df["Hbl_K"]
cache = {}
for m, (step, sheet, col) in ROCK_SRC.items():
    if (step, sheet) not in cache:
        cache[(step, sheet)] = pd.read_excel(wb(step), sheet_name=sheet)
    r = cache[(step, sheet)]
    assert (r["Sample"].astype(str).values == df["Sample"].astype(str).values).all(), f"row order {step}"
    df[f"V_{m}"] = r[col].to_numpy(float)
groups = cache[("Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P")]["PubKey"].to_numpy()
syn = pd.read_excel(wb("Step18_4_Synthesis_All_Methods"), sheet_name="Synthesis_table").set_index("Method")
log.info("Rocks: %d | publications: %d | methods: %d", len(df), len(set(groups)), len(CAL))

# =============================================================================
# 4. PART 1 + 2 — CALIBRATION TABLE AND COVERAGE OF THE S4 ROCKS
# =============================================================================
cal_rows, cov_rows, lim_rows, inside_mask = [], [], [], {}
for m, c in CAL.items():
    ok = np.isfinite(df[f"V_{m}"]).to_numpy()
    pt = (in_range(df["P_GBPQ"], *c["P"]) & in_range(df["T_GB00"], *c["T"])).to_numpy()
    comp = np.ones(len(df), bool)
    for f, lo, hi in c["Lim"]:
        inside = in_range(df[f], lo, hi).to_numpy()
        comp &= inside
        lim_rows.append(dict(Method=m, Criterion=f, Min=lo, Max=hi,
                             Pct_S4_rocks_inside=100 * inside[ok].mean()))
    both = pt & comp
    inside_mask[m] = both
    has_pt = any(v is not None for v in c["P"] + c["T"])
    cov_rows.append(dict(Method=m, N=int(ok.sum()),
                         Pct_inside_PT=100 * pt[ok].mean() if has_pt else np.nan,
                         Pct_inside_composition=100 * comp[ok].mean() if c["Lim"] else np.nan,
                         Pct_inside_both=100 * both[ok].mean() if (has_pt or c["Lim"]) else np.nan,
                         Limits_known=("P-T and composition" if has_pt and c["Lim"] else
                                       "P-T only" if has_pt else "composition only" if c["Lim"]
                                       else "none")))
    fmt = lambda r: "-" if r == (None, None) else f"{'' if r[0] is None else r[0]} to {'' if r[1] is None else r[1]}"
    cal_rows.append(dict(Method=m, Quantity=c["Q"], Reference=c["Ref"], Year=c["Year"],
                         Calibration_type=c["Type"], N_calibrants=c["N_cal"],
                         P_range_kbar=fmt(c["P"]), T_range_C=fmt(c["T"]), Stated_uncertainty=c["Unc"],
                         Composition_limits_tested="; ".join(
                             f"{f} {'' if lo in (0, -INF) else f'>= {lo}'}{' ' if lo not in (0, -INF) and hi != INF else ''}"
                             f"{'' if hi == INF else f'<= {hi}'}" for f, lo, hi in c["Lim"]) or "-",
                         Limits_not_tested=c["NotTested"] or "-", Source_of_facts=c["Source"]))
caltab = pd.DataFrame(cal_rows)
cov = pd.DataFrame(cov_rows)
limtab = pd.DataFrame(lim_rows)
log.info("PART 1 — calibration table:\n%s", caltab[["Method", "Year", "Calibration_type", "N_calibrants",
                                                   "P_range_kbar", "T_range_C", "Stated_uncertainty"]]
         .to_string(index=False))
log.info("PART 2 — coverage of S4 rocks:\n%s", cov.round(1).to_string(index=False))

# =============================================================================
# 5. PART 3 — PERFORMANCE INSIDE VS OUTSIDE THE PUBLISHED CALIBRATION
# =============================================================================
io_rows = []
for k, m in enumerate(CAL):
    q = CAL[m]["Q"]
    ref = df["P_GBPQ" if q == "P" else "T_GB00"].to_numpy(float)
    ok = np.isfinite(df[f"V_{m}"]).to_numpy()
    ae = np.abs(df[f"V_{m}"].to_numpy(float) - ref)[ok]
    ins, g = inside_mask[m][ok], groups[ok]
    row = dict(Method=m, Quantity=q, N=int(ok.sum()), N_inside=int(ins.sum()), N_outside=int((~ins).sum()))
    if ins.sum() >= 5 and (~ins).sum() >= 5:
        lo, hi = boot_mae_diff(ae, ins, g, RANDOM_SEED + k)
        row.update(MAE_inside=ae[ins].mean(), MAE_outside=ae[~ins].mean(),
                   MAE_difference=ae[ins].mean() - ae[~ins].mean(), Diff_CI_low=lo, Diff_CI_high=hi,
                   Within_band_inside_pct=100 * np.mean(ae[ins] <= BAND[q]),
                   Within_band_outside_pct=100 * np.mean(ae[~ins] <= BAND[q]),
                   Inside_significantly_better=bool(hi < 0))
    else:
        row.update(MAE_inside=ae[ins].mean() if ins.any() else np.nan,
                   Within_band_inside_pct=100 * np.mean(ae[ins] <= BAND[q]) if ins.any() else np.nan,
                   Note="fewer than 5 rocks in one domain: no test")
    row.update(Within_band_all_pct=100 * np.mean(ae <= BAND[q]),
               Within_band_ML_domain_pct=syn.loc[m, "Within_band_ML_domain_pct"],
               N_ML_domain=syn.loc[m, "N_ML_domain"])
    io_rows.append(row)
io = pd.DataFrame(io_rows)
log.info("PART 3 — inside vs outside published calibration (conventional error):\n%s",
         io.round(2).to_string(index=False))

# =============================================================================
# 6. PART 4 — DO CALIBRATION CHARACTERISTICS EXPLAIN PERFORMANCE ACROSS METHODS?
# =============================================================================
meth = caltab[["Method", "Quantity", "Year", "Calibration_type"]].merge(cov, on="Method")
meth["Type_group"] = meth["Calibration_type"].str.replace(r"\s*\(VERIFY\)", "", regex=True) \
    .replace({"VERIFY": "Unknown"})
meth = meth.merge(syn[["RelErr_conventional", "RelErr_ML_corrected", "Lab_RelErr", "CCC_conventional",
                       "Pearson_r", "Verdict"]].reset_index(), on="Method")
meth["Lab_to_nature_gap"] = meth["RelErr_conventional"] - meth["Lab_RelErr"]
by_type = meth.groupby("Type_group").agg(
    N_methods=("Method", "size"), Methods=("Method", ", ".join),
    Median_RelErr_nature=("RelErr_conventional", "median"),
    Median_RelErr_lab=("Lab_RelErr", "median"),
    Median_lab_to_nature_gap=("Lab_to_nature_gap", "median"),
    Median_r_with_reference=("Pearson_r", "median")).reset_index()
cor_rows = []
for x, lab_ in (("Pct_inside_both", "Coverage of S4 by calibration (%)"),
                ("Pct_inside_composition", "Coverage by composition limits (%)"),
                ("Year", "Year of calibration")):
    for y, ylab in (("RelErr_conventional", "Relative error in nature"),
                    ("Pearson_r", "Correlation with reference")):
        d = meth[[x, y]].dropna()
        rho, p = stats.spearmanr(d[x], d[y]) if len(d) >= 5 else (np.nan, np.nan)
        cor_rows.append(dict(Characteristic=lab_, Performance=ylab, N_methods=len(d),
                             Spearman_rho=rho, p_value=p))
cor = pd.DataFrame(cor_rows)
log.info("PART 4 — by calibration type:\n%s", by_type.round(2).to_string(index=False))
log.info("PART 4 — correlations across methods (descriptive; 16 methods):\n%s",
         cor.round(3).to_string(index=False))

# =============================================================================
# 7. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
order = METHOD_ORDER
yy = np.arange(len(order))[::-1]

# Fig 1 — coverage
C = cov.set_index("Method").loc[order]
fig, ax = plt.subplots(figsize=(12, 8.5))
h = 0.26
for j, (col, colr, lab_) in enumerate((("Pct_inside_PT", "#5dade2", "Inside calibration P-T range"),
                                       ("Pct_inside_composition", "#58d68d", "Inside composition limits"),
                                       ("Pct_inside_both", "#1f618d", "Inside both"))):
    vals = C[col].to_numpy(float)
    ax.barh(yy + (1 - j) * h, np.nan_to_num(vals), h, color=colr, edgecolor="k", lw=0.3, label=lab_)
    for y_, v in zip(yy + (1 - j) * h, vals):
        ax.text((0 if np.isnan(v) else v) + 1, y_, "not stated" if np.isnan(v) else f"{v:.0f}%",
                va="center", fontsize=7, color="0.4" if np.isnan(v) else "k")
ax.set_yticks(yy)
ax.set_yticklabels([f"{m}  ({CAL[m]['Year']})" for m in order], fontsize=10)
ax.axhline(yy[len([m for m in order if CAL[m]['Q'] == 'P'])] + 0.5, color="k", lw=0.8)
ax.set_xlim(0, 115)
ax.set_ylim(-2.6, len(order) - 0.3)
ax.set_xlabel("Share of the S4 natural rocks (%)")
ax.set_title("How much of the natural dataset lies inside each published calibration?")
ax.legend(fontsize=9, loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
save(fig, "Fig1_calibration_coverage")

# Fig 2 — reliability inside published limits vs ML domain
I = io.set_index("Method").loc[order]
fig, ax = plt.subplots(figsize=(12, 8.5))
for j, (col, colr, lab_) in enumerate((("Within_band_all_pct", "#bdc3c7", "All rocks"),
                                       ("Within_band_inside_pct", "#1f618d", "Inside published calibration"),
                                       ("Within_band_ML_domain_pct", "#e67e22", "Inside ML-defined domain"))):
    vals = I[col].to_numpy(float)
    ax.barh(yy + (1 - j) * h, np.nan_to_num(vals), h, color=colr, edgecolor="k", lw=0.3, label=lab_)
    for y_, v in zip(yy + (1 - j) * h, vals):
        if np.isnan(v):
            ax.text(1, y_, "n/a", va="center", fontsize=7, color="0.4")
ax.set_yticks(yy)
ax.set_yticklabels([f"{m}  (\u00b1{BAND[CAL[m]['Q']]:g} {UNIT[CAL[m]['Q']]})" for m in order], fontsize=10)
ax.axhline(yy[len([m for m in order if CAL[m]['Q'] == 'P'])] + 0.5, color="k", lw=0.8)
ax.set_xlim(0, 100)
ax.set_ylim(-2.6, len(order) - 0.3)
ax.set_xlabel("Rocks within the reliability band of the reference (%)")
ax.set_title("Published calibration limits vs ML-defined domain: which identifies reliable results?")
ax.legend(fontsize=9, loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
save(fig, "Fig2_published_vs_ML_domain")

# Fig 3 — calibration type and coverage vs performance
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
types = [t for t in TYPE_COLORS if t in set(meth["Type_group"])]
ax = axes[0]
for i, t in enumerate(types):
    d = meth[meth["Type_group"] == t]
    for col, mk, off in (("Lab_RelErr", "s", -0.15), ("RelErr_conventional", "o", 0.15)):
        ax.scatter(np.full(len(d), i + off), d[col], s=70, marker=mk, color=TYPE_COLORS[t],
                   edgecolor="k", alpha=0.9 if mk == "o" else 0.5, zorder=3)
    prev = None
    for _, r in d.sort_values("RelErr_conventional").iterrows():
        dy = 0
        if prev is not None and abs(r["RelErr_conventional"] - prev) < 0.06:
            dy = 7
        prev = r["RelErr_conventional"]
        ax.annotate(r["Method"], (i + 0.15, r["RelErr_conventional"]), xytext=(5, dy),
                    textcoords="offset points", fontsize=7.5, va="center")
ax.axhline(1, color="#c0392b", ls="--", lw=1.2)
ax.set_xticks(range(len(types)))
ax.set_xticklabels([t.replace(" (", "\n(") for t in types], fontsize=9)
ax.set_xlim(-0.6, len(types) - 0.2)
ax.set_ylabel("Relative error (MAE / mean-guess MAE)")
ax.set_title("(a) Calibration type: lab (squares) vs nature (circles)")
ax.grid(axis="y", alpha=0.3)
ax = axes[1]
d = meth.dropna(subset=["Pct_inside_both"])
for _, r in d.iterrows():
    ax.scatter(r["Pct_inside_both"], r["RelErr_conventional"], s=80, color=TYPE_COLORS[r["Type_group"]],
               edgecolor="k", marker="s" if r["Quantity"] == "P" else "o", zorder=3)
    ax.annotate(r["Method"], (r["Pct_inside_both"], r["RelErr_conventional"]),
                xytext=(6, -12) if r["Method"] == "Grt-Hbl85Po" else (5, 4),
                textcoords="offset points", fontsize=8)
cr = cor[(cor["Characteristic"].str.startswith("Coverage of")) & (cor["Performance"] == "Relative error in nature")].iloc[0]
ax.text(0.40, 0.80, f"Spearman \u03c1 = {cr['Spearman_rho']:.2f} (p = {cr['p_value']:.2f}, n = {cr['N_methods']})",
        transform=ax.transAxes, va="top", fontsize=9, bbox=dict(fc="white", ec="0.6"))
ax.axhline(1, color="#c0392b", ls="--", lw=1.2)
ax.set_xlabel("S4 rocks inside the published calibration (%)")
ax.set_ylabel("Relative error in natural rocks")
ax.set_title("(b) Coverage of the natural data vs performance")
ax.grid(alpha=0.3)
hd = [plt.Line2D([], [], marker="o", ls="", color=TYPE_COLORS[t], mec="k", ms=8, label=t) for t in types]
hd += [plt.Line2D([], [], marker="s", ls="", color="0.6", mec="k", ms=8, label="barometer / lab"),
       plt.Line2D([], [], marker="o", ls="", color="0.6", mec="k", ms=8, label="thermometer / nature")]
fig.legend(handles=hd, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Part 4 \u2014 Do calibration characteristics explain performance? (red line = mean guess)",
             fontsize=13, weight="bold")
fig.tight_layout(rect=(0, 0.09, 1, 0.94))
save(fig, "Fig3_calibration_type_and_coverage")
log.info("Figures saved: %s", FIG)

# =============================================================================
# 8. FINDINGS AND WORKBOOK
# =============================================================================
findings = []
for _, r in cov.iterrows():
    findings.append(f"{r['Method']}: {r['Pct_inside_both']:.0f}% of S4 rocks inside its published calibration "
                    f"({r['Limits_known']})." if pd.notna(r["Pct_inside_both"]) else
                    f"{r['Method']}: no published limits available to test.")
for _, r in io.iterrows():
    if pd.notna(r.get("MAE_difference", np.nan)):
        findings.append(f"{r['Method']}: MAE inside {r['MAE_inside']:.2f} vs outside {r['MAE_outside']:.2f} "
                        f"(difference CI {r['Diff_CI_low']:.2f} to {r['Diff_CI_high']:.2f}); within band: "
                        f"inside {r['Within_band_inside_pct']:.0f}%, ML domain {r['Within_band_ML_domain_pct']:.0f}%.")
for _, r in by_type.iterrows():
    findings.append(f"Type '{r['Type_group']}' ({r['N_methods']} methods): median relative error nature "
                    f"{r['Median_RelErr_nature']:.2f}, lab {r['Median_RelErr_lab']:.2f}.")
for f in findings:
    log.info("FINDING: %s", f)
verify = caltab[caltab.apply(lambda r: "VERIFY" in " ".join(map(str, r.values)), axis=1)][
    ["Method", "Reference", "Calibration_type", "P_range_kbar", "T_range_C", "Limits_not_tested", "Source_of_facts"]]
readme = pd.DataFrame({"Item": ["Purpose", "Facts", "Coverage", "Inside vs outside", "Across methods",
                                "Caveats"], "Description": [
    "Which calibration characteristics control the performance of the 16 methods",
    "From the papers in the Geothermobarometers folder and Steps 16.2/17; 'VERIFY' marks facts not "
    "confirmed from a paper (see sheet To_verify)",
    "S4 rocks inside the calibration P-T range (P GBPQ, T GB00), the testable composition limits, and both",
    f"Conventional error inside vs outside the published calibration; publication-cluster bootstrap "
    f"({N_BOOT}) CI of the MAE difference; compared with the ML domain (Steps 16.4, 17, 18.2, 18.3)",
    "16 methods only: medians by calibration type and Spearman correlations are descriptive",
    "Site-specific limits (NaA, NaM4, AlVI) not tested; several P-T ranges not stated in the papers"]})
with pd.ExcelWriter(OUT / f"{STEP}.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    caltab.to_excel(xw, sheet_name="P1_Calibration_table", index=False)
    limtab.to_excel(xw, sheet_name="P1_Composition_limits", index=False)
    cov.to_excel(xw, sheet_name="P2_Coverage_of_S4", index=False)
    io.to_excel(xw, sheet_name="P3_Inside_vs_outside", index=False)
    meth.to_excel(xw, sheet_name="P4_Methods_and_performance", index=False)
    by_type.to_excel(xw, sheet_name="P4_By_calibration_type", index=False)
    cor.to_excel(xw, sheet_name="P4_Correlations", index=False)
    verify.to_excel(xw, sheet_name="To_verify", index=False)
log.info("Workbook saved: %s", OUT / f"{STEP}.xlsx")
log.info("STEP 18.5 COMPLETED in %.0f s", time.time() - t0)
