# -*- coding: utf-8 -*-
"""
STEP 18.4 — SYNTHESIS: ALL 16 GEOTHERMOBAROMETERS ON ONE COMMON SCALE
=====================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).
Needs the outputs of Steps 16.2, 16.3, 16.4, 17, 18.1, 18.2 and 18.3.

PART A  Common controls for the six barometers (computed here, as in 18.2/18.3):
        - mean-pressure guess (no barometer; mean P GBPQ of the training publications)
        - chemistry-only ML (RF+XGB predict P GBPQ from mineral chemistry and T GB00,
          never seeing the barometer)
        both out-of-publication (nested GroupKFold, 5 x 3 outer, 4 inner).
PART B  The same paired tests for all 16 methods (publication-cluster bootstrap,
        Holm correction over all tests):
          conventional vs guess, ML-corrected vs guess, ML-corrected vs chemistry-only.
PART C  One synthesis table and a verdict for every method:
          A  Usable as published   conventional significantly beats the guess and CCC >= 0.6
          B  Correctable with ML   ML-corrected significantly beats the guess AND
                                   significantly beats chemistry-only ML (method adds information)
          C  Usable only inside the ML domain   applicability rule AUC CI above 0.5
          D  No demonstrated skill none of the above (not significant after Holm correction)
        The first verdict that applies is given; every flag is also listed.

Relative error = MAE / MAE of the mean guess (1 = no better than guessing),
so barometers (kbar) and thermometers (C) share one scale.

OUTPUT  results/Step18_4_Synthesis_All_Methods/  (workbook, log, 3 figures)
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
from matplotlib.colors import ListedColormap
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
OUTS = BASE_DIR / "results"
STEP = "Step18_4_Synthesis_All_Methods"
OUT = OUTS / STEP
FIG = BASE_DIR / "figures" / OUT.name

RANDOM_SEED = 20261219
N_BOOT = 2000
OUTER_FOLDS, INNER_FOLDS, REPEATS = 5, 4, 3
N_JOBS = -1
CCC_OK = 0.6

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
HBL = ["Hbl_Si", "Hbl_Al", "Hbl_Ti", "Hbl_XFe", "Hbl_Mn", "Hbl_Ca", "Hbl_Na", "Hbl_K"]
GRT = ["Grt_XAlm", "Grt_XPrp", "Grt_XGrs", "Grt_XSps"]
# chemistry-only inputs = the ML inputs of each step without the method's own value
CHEM_GHPQ = GRT + ["Pl_XAn"] + HBL + ["T_GB00"]          # Step 16 feature set
CHEM_PH = ["Pl_XAn"] + HBL + ["T_GB00"]                  # Step 17 feature set

# method id -> (quantity, family, source, workbook column of conventional value, key in that step,
#               Step 18.1 name or None)
BAROMETERS = {
    "GHPQ89":   ("P", "Grt-Hbl-Pl-Qtz barometer", "16", "P_GHPQ89", "GHPQ89", None),
    "GHPQ90":   ("P", "Grt-Hbl-Pl-Qtz barometer", "16", "P_GHPQ90", "GHPQ90", None),
    "GHPQ00":   ("P", "Grt-Hbl-Pl-Qtz barometer", "16", "P_GHPQ00", "GHPQ00", None),
    "Hbl-Pl07": ("P", "Hbl-Pl / Hbl barometer", "17", "P_HP07", "Hbl-Pl07", "Hbl-Pl07-P"),
    "Hbl-Pl15": ("P", "Hbl-Pl / Hbl barometer", "17", "P_HP15", "Hbl-Pl15", "Hbl-Pl15-P"),
    "Hbl97-P":  ("P", "Hbl-Pl / Hbl barometer", "17", "P_Hbl97", "Hbl97", "Hbl97-P"),
}
THERMOMETERS = {
    "Grt-Hbl84":   ("T", "Grt-Hbl thermometer", "18.2", "T_84", "Grt-Hbl84", "Grt-Hbl84"),
    "Grt-Hbl85Pe": ("T", "Grt-Hbl thermometer", "18.2", "T_85Pe", "Grt-Hbl85Pe", "Grt-Hbl85Pe"),
    "Grt-Hbl85Po": ("T", "Grt-Hbl thermometer", "18.2", "T_85Po", "Grt-Hbl85Po", "Grt-Hbl85Po"),
    "Grt-Hbl90":   ("T", "Grt-Hbl thermometer", "18.2", "T_90", "Grt-Hbl90", "Grt-Hbl90"),
    "Grt-Hbl00D":  ("T", "Grt-Hbl thermometer", "18.2", "T_00D", "Grt-Hbl00D", "Grt-Hbl00D"),
    "Grt-Hbl00R":  ("T", "Grt-Hbl thermometer", "18.2", "T_00R", "Grt-Hbl00R", "Grt-Hbl00R"),
    "Hbl-Pl90":    ("T", "Hbl-Pl / Hbl thermometer", "18.3", "T_HP90", "Hbl-Pl90", "Hbl-Pl90"),
    "Hbl-Pl94":    ("T", "Hbl-Pl / Hbl thermometer", "18.3", "T_HP94", "Hbl-Pl94", "Hbl-Pl94"),
    "Hbl-Pl21":    ("T", "Hbl-Pl / Hbl thermometer", "18.3", "T_HP21", "Hbl-Pl21", "Hbl-Pl21"),
    "Hbl97-T":     ("T", "Hbl-Pl / Hbl thermometer", "18.3", "T_Hbl97", "Hbl97", "Hbl97-T"),
}
METHODS = {**BAROMETERS, **THERMOMETERS}
BAND = {"P": 1.0, "T": 50.0}
UNIT = {"P": "kbar", "T": "\u00b0C"}
VERDICT_COLORS = {"A": "#1e8449", "B": "#2e86c1", "C": "#f39c12", "D": "#c0392b"}
VERDICT_TEXT = {"A": "A  Usable as published", "B": "B  Correctable with ML",
                "C": "C  Usable only inside ML domain", "D": "D  No demonstrated skill"}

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


def boot_means(groups, M, seed):
    rng = np.random.default_rng(seed)
    out = np.empty((N_BOOT, M.shape[1]))
    for b in range(N_BOOT):
        w = cluster_weights(groups, rng)[:, None]
        out[b] = (w * M).sum(0) / w.sum()
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def tuned(name, X, y, g, seed):
    if name == "RandomForest":
        est = RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=1)
        grid = {"min_samples_leaf": [2, 4, 6], "max_features": [0.33, 0.66]}
    else:
        est = XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8,
                           colsample_bytree=0.8, random_state=seed, n_jobs=1, verbosity=0)
        grid = {"max_depth": [2, 3], "min_child_weight": [2, 5]}
    gs = GridSearchCV(clone(est), grid, cv=GroupKFold(n_splits=INNER_FOLDS),
                      scoring="neg_mean_squared_error", n_jobs=N_JOBS)
    gs.fit(X, y, groups=g)
    return gs.best_estimator_


def controls(X, y, g):
    """Out-of-publication mean guess and chemistry-only ML prediction of the reference."""
    guess = np.zeros((REPEATS, len(y)))
    chem = np.zeros((REPEATS, len(y)))
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, y, g):
            assert not set(g[tr]) & set(g[te]), "publication leakage"
            guess[rep, te] = y[tr].mean()
            chem[rep, te] = np.mean([tuned(n, X[tr], y[tr], g[tr], RANDOM_SEED + rep).predict(X[te])
                                     for n in ("RandomForest", "XGBoost")], axis=0)
    return guess.mean(0), chem.mean(0)


def pval(d):
    return 2 * stats.norm.sf(abs(d.mean() / d.std(ddof=1)))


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
log.info("STEP 18.4 — SYNTHESIS OF ALL 16 GEOTHERMOBAROMETERS")
log.info("=" * 78)
s4 = read_s4(S4_FILE)
gsum = s4[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
for c, el in zip(GRT, ["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]):
    s4[c] = s4[el] / gsum
s4["Pl_XAn"] = s4["Pl_Ca"] / (s4["Pl_Ca"] + s4["Pl_Na"] + s4["Pl_K"])
s4["Hbl_XFe"] = s4["Hbl_Fe"] / (s4["Hbl_Fe"] + s4["Hbl_Mg"])

rock = {
    "16": pd.read_excel(wb("Step16_3_GHPQ_ML_Correction"), sheet_name="Rock_level_corrected_P"),
    "17": pd.read_excel(wb("Step17_PH_Hbl_Barometers"), sheet_name="Rock_level_data"),
    "18.2": pd.read_excel(wb("Step18_2_GrtHbl_Thermometers"), sheet_name="Rock_level_data"),
    "18.3": pd.read_excel(wb("Step18_3_HblPl_Thermometers"), sheet_name="Rock_level_data"),
}
for k, r in rock.items():   # every step used the same S4 rows in the same order
    assert len(r) == len(s4) and (r["Sample"].astype(str).values == s4["Sample"].astype(str).values).all(), \
        f"row order of Step {k} differs from S4"
groups = rock["16"]["PubKey"].to_numpy()
lab = pd.read_excel(wb("Step18_1_Experimental_Validation"), sheet_name="Accuracy_vs_experiments").set_index("Method")
log.info("Rocks: %d | publications: %d", len(s4), len(set(groups)))

# =============================================================================
# 4. PART A — CONTROLS FOR THE SIX BAROMETERS
# =============================================================================
arrays = {}     # method -> dict(ref, conv, guess, chem, ml) on all 88 rows (NaN where missing)
y_P, y_T = s4["P_GBPQ"].to_numpy(float), s4["T_GB00"].to_numpy(float)
for k, (m, (q, fam, src, col, key, _)) in enumerate(BAROMETERS.items()):
    t1 = time.time()
    r = rock[src]
    conv = r[col].to_numpy(float)
    ml = r[f"{key}__ML correction (RF+XGB)"].to_numpy(float)
    ok = np.isfinite(conv) & np.isfinite(ml)
    feats = CHEM_GHPQ if src == "16" else CHEM_PH
    X = s4.loc[ok, feats].to_numpy(float)
    gs_, ch_ = controls(X, y_P[ok], groups[ok])
    guess, chem = np.full(len(s4), np.nan), np.full(len(s4), np.nan)
    guess[ok], chem[ok] = gs_, ch_
    arrays[m] = dict(ref=y_P, conv=conv, guess=guess, chem=chem, ml=ml)
    log.info("%s: controls computed (%d rocks) in %.0f s", m, ok.sum(), time.time() - t1)

for m, (q, fam, src, col, key, _) in THERMOMETERS.items():
    r = rock[src]
    arrays[m] = dict(ref=y_T, conv=r[col].to_numpy(float),
                     guess=r[f"{key}__Mean-temperature guess"].to_numpy(float),
                     chem=r[f"{key}__Chemistry-only ML (no thermometer)"].to_numpy(float),
                     ml=r[f"{key}__ML correction (RF+XGB)"].to_numpy(float))

# =============================================================================
# 5. PART B — COMMON PAIRED TESTS
# =============================================================================
rows, tests = [], []
for k, (m, (q, fam, src, col, key, labname)) in enumerate(METHODS.items()):
    a = arrays[m]
    ok = np.isfinite(a["conv"]) & np.isfinite(a["ml"]) & np.isfinite(a["chem"]) & np.isfinite(a["guess"])
    ref, g = a["ref"][ok], groups[ok]
    E = {s: a[s][ok] - ref for s in ("conv", "guess", "chem", "ml")}
    A = np.column_stack([np.abs(E[s]) for s in ("conv", "guess", "chem", "ml")])
    B = boot_means(g, A, RANDOM_SEED + k)
    mae = A.mean(0)
    est = a["conv"][ok]
    cov = np.mean((ref - ref.mean()) * (est - est.mean()))
    ccc = 2 * cov / (ref.var() + est.var() + (ref.mean() - est.mean()) ** 2)
    row = dict(Method=m, Quantity=q, Family=fam, Unit=UNIT[q], N=int(ok.sum()),
               N_publications=len(set(g)), Pearson_r=np.corrcoef(ref, est)[0, 1],
               Bias=E["conv"].mean(), MAE_conventional=mae[0], CCC_conventional=ccc,
               Within_band_conventional_pct=100 * np.mean(np.abs(E["conv"]) <= BAND[q]),
               MAE_mean_guess=mae[1], MAE_chemistry_only=mae[2], MAE_ML_corrected=mae[3],
               Within_band_ML_pct=100 * np.mean(np.abs(E["ml"]) <= BAND[q]))
    for j, s in enumerate(("conventional", "chemistry_only", "ML_corrected")):
        jj = [0, 2, 3][j]
        ratio = B[:, jj] / B[:, 1]
        row[f"RelErr_{s}"] = mae[jj] / mae[1]
        row[f"RelErr_{s}_CI_low"], row[f"RelErr_{s}_CI_high"] = np.percentile(ratio, [2.5, 97.5])
    rows.append(row)
    for name, i, j in (("Conventional vs mean guess", 0, 1), ("ML-corrected vs mean guess", 3, 1),
                       ("ML-corrected vs chemistry-only ML", 3, 2)):
        d = B[:, i] - B[:, j]
        tests.append(dict(Method=m, Comparison=name, MAE_first=mae[i], MAE_second=mae[j],
                          Difference=mae[i] - mae[j], Diff_CI_low=np.percentile(d, 2.5),
                          Diff_CI_high=np.percentile(d, 97.5), p_value=pval(d)))
syn = pd.DataFrame(rows)
tests = pd.DataFrame(tests)
tests["p_Holm"] = holm(tests["p_value"])
tests["Significantly_better"] = (tests["Difference"] < 0) & (tests["p_Holm"] < 0.05)
tests["Significantly_worse"] = (tests["Difference"] > 0) & (tests["p_Holm"] < 0.05)
log.info("PART B — paired tests (Holm over %d tests):\n%s", len(tests),
         tests.round(3).to_string(index=False))

# =============================================================================
# 6. PART C — ADD SKILL, RULES, LAB RESULTS AND VERDICTS
# =============================================================================
skill = pd.concat([
    pd.read_excel(wb("Step16_2_GHPQ_Accuracy_ML"), sheet_name="P2_ML_skill")
      .query("Model == 'ML_ensemble'"),
    pd.read_excel(wb("Step17_PH_Hbl_Barometers"), sheet_name="P2_ML_skill")
      .query("Model == 'ML correction (RF+XGB)'").replace({"Version": {"Hbl97": "Hbl97-P"}}),
    pd.read_excel(wb("Step18_2_GrtHbl_Thermometers"), sheet_name="P2_ML_skill")
      .query("Model == 'ML correction (RF+XGB)'"),
    pd.read_excel(wb("Step18_3_HblPl_Thermometers"), sheet_name="P2_ML_skill")
      .query("Model == 'ML correction (RF+XGB)'").replace({"Version": {"Hbl97": "Hbl97-T"}}),
]).set_index("Version")
auc_parts = [("Step16_4_GHPQ_Applicability", "Rule_quality_AUC", "Published_vs_ML_domain", {}),
             ("Step17_PH_Hbl_Barometers", "P4_Rule_quality_AUC", "P4_Published_vs_ML_domain",
              {"Hbl97": "Hbl97-P"}),
             ("Step18_2_GrtHbl_Thermometers", "P4_Rule_quality_AUC", "P4_ML_domain", {}),
             ("Step18_3_HblPl_Thermometers", "P4_Rule_quality_AUC", "P4_ML_domain", {"Hbl97": "Hbl97-T"})]
auc, dom = [], []
for step, s_auc, s_dom, ren in auc_parts:
    auc.append(pd.read_excel(wb(step), sheet_name=s_auc).replace({"Version": ren}))
    dom.append(pd.read_excel(wb(step), sheet_name=s_dom).replace({"Version": ren}))
auc = pd.concat(auc).set_index("Version")
dom = pd.concat(dom)
dom_rel = dom[dom["Domain"].str.startswith("ML: predicted reliable")].set_index("Version")
dom_inp = dom[dom["Domain"].str.lower().str.startswith("inside published")].set_index("Version")

T = tests.set_index(["Method", "Comparison"])
verd = []
for _, r in syn.iterrows():
    m = r["Method"]
    labname = METHODS[m][5]
    f = dict(
        Tracks_reference=bool(r["Pearson_r"] >= 0.5),
        Conventional_beats_guess=bool(T.loc[(m, "Conventional vs mean guess"), "Significantly_better"]),
        Conventional_worse_than_guess=bool(T.loc[(m, "Conventional vs mean guess"), "Significantly_worse"]),
        CCC_ok=bool(r["CCC_conventional"] >= CCC_OK),
        ML_corrected_beats_guess=bool(T.loc[(m, "ML-corrected vs mean guess"), "Significantly_better"]),
        Method_adds_info_beyond_chemistry=bool(
            T.loc[(m, "ML-corrected vs chemistry-only ML"), "Significantly_better"]),
        Rule_better_than_chance=bool(auc.loc[m, "AUC_CI_low"] > 0.5) if m in auc.index else False,
    )
    lab_ok = labname is not None and labname in lab.index
    f["Lab_beats_guess"] = bool(lab.loc[labname, "Beats_mean_guess"]) if lab_ok else np.nan
    if f["Conventional_beats_guess"] and f["CCC_ok"]:
        v = "A"
    elif f["ML_corrected_beats_guess"] and f["Method_adds_info_beyond_chemistry"]:
        v = "B"
    elif f["Rule_better_than_chance"]:
        v = "C"
    else:
        v = "D"
    extra = dict(
        ML_skill=skill.loc[m, "Skill"] if m in skill.index else np.nan,
        Rule_AUC=auc.loc[m, "AUC"] if m in auc.index else np.nan,
        Rule_AUC_CI_low=auc.loc[m, "AUC_CI_low"] if m in auc.index else np.nan,
        Within_band_ML_domain_pct=dom_rel.loc[m, "Pct_within"] if m in dom_rel.index else np.nan,
        N_ML_domain=dom_rel.loc[m, "N"] if m in dom_rel.index else np.nan,
        Within_band_published_domain_pct=dom_inp.loc[m, "Pct_within"] if m in dom_inp.index else np.nan,
        Lab_MAE=lab.loc[labname, "MAE"] if lab_ok else np.nan,
        Lab_MAE_mean_guess=lab.loc[labname, "MAE_mean_guess"] if lab_ok else np.nan,
        Lab_RelErr=lab.loc[labname, "MAE"] / lab.loc[labname, "MAE_mean_guess"] if lab_ok else np.nan,
        Lab_CCC=lab.loc[labname, "CCC"] if lab_ok else np.nan)
    verd.append(dict(Method=m, **f, **extra, Verdict=v, Verdict_text=VERDICT_TEXT[v]))
verd = pd.DataFrame(verd)
syn = syn.merge(verd, on="Method")
log.info("PART C — synthesis:\n%s", syn[["Method", "N", "Pearson_r", "MAE_conventional", "MAE_mean_guess",
                                         "MAE_chemistry_only", "MAE_ML_corrected", "RelErr_conventional",
                                         "RelErr_ML_corrected", "ML_skill", "Rule_AUC", "Lab_RelErr",
                                         "Verdict"]].round(2).to_string(index=False))
FLAGS = ["Lab_beats_guess", "Tracks_reference", "Conventional_beats_guess", "CCC_ok",
         "ML_corrected_beats_guess", "Method_adds_info_beyond_chemistry", "Rule_better_than_chance"]
log.info("PART C — flags:\n%s", syn[["Method"] + FLAGS + ["Verdict"]].to_string(index=False))

# =============================================================================
# 7. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
order = list(METHODS)
S = syn.set_index("Method").loc[order]
ypos = np.arange(len(order))[::-1].astype(float)
ypos[len(BAROMETERS):] -= 0.8          # small gap between barometers and thermometers
Y = dict(zip(order, ypos))

# Fig 1 — relative error, all methods
fig, ax = plt.subplots(figsize=(13, 9.5))
for m in order:
    r = S.loc[m]
    y = Y[m]
    ax.plot([r["RelErr_conventional"], r["RelErr_ML_corrected"]], [y, y], color="0.75", lw=2, zorder=1)
    for key, col, mk, lab_, dy in (("conventional", "#7f8c8d", "o", "Conventional (as published)", 0.12),
                                   ("ML_corrected", "#e67e22", "o", "ML-corrected", -0.12)):
        ax.errorbar(r[f"RelErr_{key}"], y + dy,
                    xerr=[[r[f"RelErr_{key}"] - r[f"RelErr_{key}_CI_low"]],
                          [r[f"RelErr_{key}_CI_high"] - r[f"RelErr_{key}"]]],
                    fmt=mk, color=col, ms=8, capsize=2, lw=1, label=lab_ if m == order[0] else None,
                    zorder=3)
    ax.plot(r["RelErr_chemistry_only"], y, "D", color="#5dade2", ms=7, mec="k", mew=0.5,
            label="Chemistry-only ML (no method)" if m == order[0] else None, zorder=4)
    ax.text(3.08, y, VERDICT_TEXT[r["Verdict"]].split("  ")[0], ha="center", va="center", fontsize=11,
            weight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", fc=VERDICT_COLORS[r["Verdict"]], ec="none"))
ax.axvline(1, color="#c0392b", ls="--", lw=1.4, label="Mean guess (no method) = 1")
ax.set_yticks([Y[m] for m in order])
ax.set_yticklabels([f"{m}  ({UNIT[S.loc[m, 'Quantity']]})" for m in order], fontsize=10.5)
ax.set_xlim(0, 3.25)
ax.axhline((Y[order[len(BAROMETERS) - 1]] + Y[order[len(BAROMETERS)]]) / 2, color="k", lw=0.8)
ax.text(2.95, Y[order[0]] + 0.55, "Barometers (vs GBPQ)", ha="right", fontsize=10, style="italic")
ax.text(2.95, Y[order[len(BAROMETERS)]] + 0.55, "Thermometers (vs GB00)", ha="right", fontsize=10,
        style="italic")
ax.set_xlabel("Relative error = MAE / MAE of the mean guess   (<1 better than guessing, 95% CI)")
ax.set_title("Synthesis \u2014 all geothermobarometers on one scale (S4 natural rocks, out-of-publication)")
ax.grid(axis="x", alpha=0.3)
h, l = ax.get_legend_handles_labels()
h += [plt.Rectangle((0, 0), 1, 1, color=c) for c in VERDICT_COLORS.values()]
l += list(VERDICT_TEXT.values())
ax.legend(h, l, fontsize=9, loc="lower right", ncol=2, framealpha=0.95)
ax.set_ylim(min(ypos) - 3.2, max(ypos) + 1.1)
fig.tight_layout()
save(fig, "Fig1_relative_error_all_methods")

# Fig 2 — lab vs nature
L = S[S["Lab_RelErr"].notna()]
LABEL_OFFSET = {"Hbl-Pl15": (-8, -14), "Hbl-Pl90": (6, 6)}
fig, ax = plt.subplots(figsize=(12, 8))
for m, r in L.iterrows():
    col = VERDICT_COLORS[r["Verdict"]]
    ax.scatter(r["Lab_RelErr"], r["RelErr_conventional"], s=110, color=col, edgecolor="k",
               marker="s" if r["Quantity"] == "P" else "o", zorder=3)
    off = LABEL_OFFSET.get(m, (6, 5))
    ax.annotate(m, (r["Lab_RelErr"], r["RelErr_conventional"]), xytext=off,
                textcoords="offset points", fontsize=9, ha="right" if off[0] < 0 else "left")
lim = max(L["Lab_RelErr"].max(), L["RelErr_conventional"].max()) * 1.1
ax.axvline(1, color="0.4", ls="--", lw=1)
ax.axhline(1, color="0.4", ls="--", lw=1)
ax.plot([0, lim], [0, lim], ":", color="0.6")
ax.set(xlim=(0, lim), ylim=(0, lim),
       xlabel="Experiments (S1/S2): MAE / mean-guess MAE",
       ylabel="Natural rocks (S4): MAE / mean-guess MAE")
for x_, y_, t_ in ((0.05, 0.05, "good in lab\ngood in nature"), (0.05, 0.95, "good in lab\nfails in nature"),
                   (0.95, 0.05, "fails in lab\ngood in nature"), (0.95, 0.95, "fails in both")):
    ax.text(x_, y_, t_, transform=ax.transAxes, ha="left" if x_ < 0.5 else "right",
            va="bottom" if y_ < 0.5 else "top", fontsize=9, color="0.35", style="italic")
h = [plt.Line2D([], [], marker="s", ls="", color="0.5", mec="k", ms=9, label="Barometer"),
     plt.Line2D([], [], marker="o", ls="", color="0.5", mec="k", ms=9, label="Thermometer")]
h += [plt.Line2D([], [], marker="o", ls="", color=c, ms=9, label=VERDICT_TEXT[k])
      for k, c in VERDICT_COLORS.items()]
ax.legend(handles=h, fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5))
ax.set_title("Do the methods transfer from experiments to natural rocks?")
ax.grid(alpha=0.25)
fig.tight_layout()
save(fig, "Fig2_lab_vs_nature")

# Fig 3 — evidence matrix
COLS = {"Lab_beats_guess": "Beats guess\nin experiments", "Tracks_reference": "Tracks reference\n(r \u2265 0.5)",
        "Conventional_beats_guess": "Beats guess\nin nature", "CCC_ok": f"Agreement\n(CCC \u2265 {CCC_OK})",
        "ML_corrected_beats_guess": "ML-corrected\nbeats guess",
        "Method_adds_info_beyond_chemistry": "Adds information\nbeyond chemistry",
        "Rule_better_than_chance": "Applicability rule\nAUC > 0.5"}
M = np.full((len(order), len(COLS)), np.nan)
for i, m in enumerate(order):
    for j, c in enumerate(COLS):
        v = S.loc[m, c]
        M[i, j] = np.nan if pd.isna(v) else float(v)
fig, ax = plt.subplots(figsize=(13, 9))
cmap = ListedColormap(["#f5b7b1", "#a9dfbf"])
ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(len(order)):
    for j in range(len(COLS)):
        t = "n/a" if np.isnan(M[i, j]) else ("yes" if M[i, j] else "no")
        ax.text(j, i, t, ha="center", va="center", fontsize=9, color="0.5" if t == "n/a" else "k")
ax.set_xticks(range(len(COLS)))
ax.set_xticklabels(COLS.values(), fontsize=9)
ax.xaxis.tick_top()
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=10)
ax.axhline(len(BAROMETERS) - 0.5, color="k", lw=1.5)
for i, m in enumerate(order):
    v = S.loc[m, "Verdict"]
    ax.text(len(COLS) - 0.35, i, VERDICT_TEXT[v], ha="left", va="center", fontsize=9.5, weight="bold",
            color=VERDICT_COLORS[v])
ax.set_xlim(-0.5, len(COLS) + 2.3)
ax.set_title("Evidence for each method (S4: out-of-publication; Holm-corrected tests)", pad=50)
fig.tight_layout()
save(fig, "Fig3_evidence_matrix")
log.info("Figures saved: %s", FIG)

# =============================================================================
# 8. KEY FINDINGS AND WORKBOOK
# =============================================================================
findings = []
for v in "ABCD":
    ms = syn.loc[syn["Verdict"] == v, "Method"].tolist()
    findings.append(f"{VERDICT_TEXT[v]}: {', '.join(ms) if ms else 'none'}.")
for _, r in syn.iterrows():
    findings.append(
        f"{r['Method']}: relative error conventional {r['RelErr_conventional']:.2f}, chemistry-only "
        f"{r['RelErr_chemistry_only']:.2f}, ML-corrected {r['RelErr_ML_corrected']:.2f}"
        + (f"; experiments {r['Lab_RelErr']:.2f}" if pd.notna(r["Lab_RelErr"]) else "")
        + f"; verdict {r['Verdict']}.")
for f in findings:
    log.info("FINDING: %s", f)

readme = pd.DataFrame({"Item": ["Purpose", "Reference", "Relative error", "Controls", "Tests", "Verdicts",
                                "Caveats"], "Description": [
    "Rank all 16 methods with the same criteria and the same out-of-publication validation",
    "Pressure: GBPQ (validated against GASP, Step 16.1); temperature: GB00",
    "MAE / MAE of the mean guess (no method). 1 = no better than guessing; comparable across P and T",
    "Mean guess and chemistry-only ML: barometers computed here, thermometers from Steps 18.2/18.3. "
    "ML-corrected values from Steps 16.3, 17, 18.2, 18.3",
    f"Publication-cluster bootstrap ({N_BOOT}); Holm over all {len(tests)} tests",
    "A usable as published (beats guess and CCC >= 0.6); B correctable with ML (ML-corrected beats guess "
    "and beats chemistry-only ML); C usable only inside the ML domain (rule AUC CI > 0.5); D no demonstrated "
    "skill (no test significant after Holm over all tests; not proof that the method is wrong)",
    "Chemistry-only ML can partly rebuild the reference: GBPQ uses garnet + plagioclase and GB00 uses "
    "garnet, which are also ML inputs, so 'adds information beyond chemistry' is a strict test. "
    "Barometer controls use other CV splits than the ML-corrected values (both out-of-publication)."]})
with pd.ExcelWriter(OUT / f"{STEP}.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    syn.to_excel(xw, sheet_name="Synthesis_table", index=False)
    syn[["Method", "Quantity"] + FLAGS + ["Verdict", "Verdict_text"]].to_excel(
        xw, sheet_name="Evidence_flags", index=False)
    tests.to_excel(xw, sheet_name="Paired_tests", index=False)
    rl = pd.DataFrame({"PubKey": groups, "Sample": s4["Sample"]})
    for m in BAROMETERS:
        rl[f"{m}__Mean-pressure guess"] = arrays[m]["guess"]
        rl[f"{m}__Chemistry-only ML"] = arrays[m]["chem"]
    rl.to_excel(xw, sheet_name="Barometer_controls_rocks", index=False)
log.info("Workbook saved: %s", OUT / f"{STEP}.xlsx")
log.info("STEP 18.4 COMPLETED in %.0f s", time.time() - t0)
