# -*- coding: utf-8 -*-
"""
STEP 16.2 — GHPQ89, GHPQ90 AND GHPQ00 (AVERAGES) AGAINST THE GBPQ BASELINE
          PART 1: accuracy and precision
          PART 2: machine learning explains the error
===========================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).

Project question
----------------
Can machine learning be used to evaluate and compare the accuracy, precision
and geological applicability of conventional geothermobarometers for
Hbl + Pl + Qtz +/- Grt assemblages, and identify the mineral-chemistry and
calibration characteristics controlling their performance?

PART 1 — ACCURACY AND PRECISION (conventional, no ML)
    Error  e = P(GHPQ version) - P(GBPQ)   for the 88 rocks of Table S4.
    Accuracy  = bias (mean e): systematic over/under-estimation.
    Precision = SD of e and the Bland-Altman 95 % limits of agreement.
    Also MAE, RMSE, Lin's concordance, OLS slope; 95 % CIs by resampling
    whole publications. Accuracy is also split into rocks inside / outside
    the published calibration limits (P-T range and mineral compositions).

PART 2 — ML EXPLAINS THE ERROR
    Target    : e (the error of each GHPQ version against GBPQ).
    Inputs    : mineral chemistry (garnet, plagioclase, hornblende),
                temperature (T GB00; P GBPQ is excluded because it is
                part of the target by construction),
                calibration characteristics (how far the rock lies outside
                the calibration P-T range; how many of the published
                composition limits it violates).
    Models    : Random Forest and XGBoost (their average = the "ML error
                model"), Ridge regression (linear check), and a null model
                that only predicts the mean error (= the bias).
    Validation: nested GroupKFold by publication (outer 5 folds x 3
                repeats, inner 4 folds for tuning): every prediction is for
                a publication the model never saw.
    Reading the result
      * ML skill > 0  -> part of the error is SYSTEMATIC and controlled by
                         chemistry / conditions; SHAP shows which.
      * ML skill <= 0 -> beyond the bias the error is random scatter
                         (a precision limit), not explained by the inputs.
    Error budget: total squared error = bias^2 + ML-explained + unexplained.

OUTPUT  results/Step16_2_GHPQ_Accuracy_ML/
        Step16_2_GHPQ_Accuracy_ML.xlsx  (tables + Key_findings sheet)
        figures/Fig1 ... Fig6 (300 dpi PNG; Fig1-Fig4 also PDF)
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
from matplotlib.patches import Patch
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import shap

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
OUT = BASE_DIR / "results" / "Step16_2_GHPQ_Accuracy_ML"
FIG = BASE_DIR / "figures" / OUT.name

RANDOM_SEED = 20261219
N_BOOT = 2000
OUTER_FOLDS, INNER_FOLDS, REPEATS = 5, 4, 3
N_JOBS = -1
PLAUSIBLE_P = (0.0, 25.0)      # kbar; outside = failed calculation -> excluded
BAND = 1.0                     # +/- kbar band in parity plots

VERSIONS = {                   # label -> S4 column (barometer at T GB00)
    "GHPQ89": "P_GHPQ89",
    "GHPQ90": "P_GHPQ90",
    "GHPQ00": "P_GHPQ00",
}
COLORS = {"GHPQ89": "#d1495b", "GHPQ90": "#2e86ab", "GHPQ00": "#3b9c5a"}

# Published calibration P-T ranges (kbar, degC)
CALIB_PT = {
    "GHPQ89": (3.5, 14.0, 520.0, 800.0),   # Kohn & Spear (1989): 19 samples
    "GHPQ90": (2.5, 13.0, 500.0, 800.0),   # Kohn & Spear (1990): 37 samples
    "GHPQ00": (4.0, 13.0, 500.0, 800.0),   # Dale et al. (2000): 74 samples
}
INF = np.inf
# Published composition limits (feature, min, max).
# Hbl cations per 23 O, Grt per 12 O, Pl per 8 O, as in the papers.
CALIB_COMP = {
    "GHPQ89": [  # Kohn & Spear 1989, limits listed with Table 1  (!!! VERIFY Hbl Mn)
        ("Hbl_Si", 6.1, 6.6), ("Hbl_Ti", 0.0, 0.275), ("Hbl_Fe", 1.7, 2.8),
        ("Hbl_Ca", 1.5, 1.9), ("Hbl_K", 0.0, 0.4), ("Hbl_Al", 2.0, 3.2),
        ("Hbl_Mg", 0.975, 2.7), ("Hbl_Mn", 0.0, 0.05), ("Hbl_Na", 0.35, 0.6),
        ("Hbl_CaNaK", 2.1, 2.75), ("Grt_Mn", 0.0, 0.45), ("Pl_Ca", 0.15, 0.70)],
    "GHPQ90": [  # Kohn & Spear 1990, Table 5
        ("Hbl_Al", 1.9, 3.75), ("Hbl_Ti", 0.0, 0.275), ("Hbl_Ca", 1.5, INF),
        ("Hbl_Na", 0.3, 0.6), ("Hbl_K", 0.0, 0.4), ("Hbl_XFe", 0.4, 0.6),
        ("Grt_Mn", 0.0, 0.45), ("Pl_Ca", 0.15, 0.70)],
    "GHPQ00": [  # Dale et al. 2000, Conclusions (NaM4 <= 1.0 not tested)
        ("Hbl_Ti", 0.0, 0.25), ("Hbl_Mn", 0.0, 0.12), ("Hbl_K", 0.0, 0.4)],
}

# S4 columns used (header label in row 2 of the file -> new name)
S4_HEADER_ROW = 1
S4_LABELS = [   # (label in S4, new name); first column with that label is used
                # (cation columns come before the oxide columns in S4)
    ("T(GB00)", "T_GB00"), ("P(GBPQ)(ave)", "P_GBPQ"),
    ("P(GHPQ89ave)", "P_GHPQ89"), ("P(GHPQ90ave)", "P_GHPQ90"),
    ("P(GHPQ00-Dale-ave)", "P_GHPQ00"),
    ("Fe(Grt)", "Grt_Fe"), ("Mg(Grt)", "Grt_Mg"), ("Ca(Grt)", "Grt_Ca"), ("Mn(Grt)", "Grt_Mn"),
    ("Ca(Pl)", "Pl_Ca"), ("Na(Pl)", "Pl_Na"), ("K(Pl)", "Pl_K"),
    ("Si (Hbl)", "Hbl_Si"), ("Ti (Hbl)", "Hbl_Ti"), ("Al (Hbl)", "Hbl_Al"),
    ("Fe (Hbl)", "Hbl_Fe"), ("Mn (Hbl)", "Hbl_Mn"), ("Mg (Hbl)", "Hbl_Mg"),
    ("Ca (Hbl)", "Hbl_Ca"), ("Na (Hbl)", "Hbl_Na"), ("K (Hbl)", "Hbl_K"),
]

# ML inputs and how they are shown in tables / figures
FEATURES = {
    "Grt_XAlm": ("Alm (Grt)", "Garnet"), "Grt_XPrp": ("Prp (Grt)", "Garnet"),
    "Grt_XGrs": ("Grs (Grt)", "Garnet"), "Grt_XSps": ("Sps (Grt)", "Garnet"),
    "Pl_XAn": ("An (Pl)", "Plagioclase"),
    "Hbl_Si": ("Si (Hbl)", "Hornblende"), "Hbl_Al": ("Al (Hbl)", "Hornblende"),
    "Hbl_Ti": ("Ti (Hbl)", "Hornblende"), "Hbl_XFe": ("Fe/(Fe+Mg) (Hbl)", "Hornblende"),
    "Hbl_Mn": ("Mn (Hbl)", "Hornblende"), "Hbl_Ca": ("Ca (Hbl)", "Hornblende"),
    "Hbl_Na": ("Na (Hbl)", "Hornblende"), "Hbl_K": ("K (Hbl)", "Hornblende"),
    "T_GB00": ("T (GB00)", "P-T conditions"),
    # P(GBPQ) is deliberately NOT an input: the error is P(GHPQ) - P(GBPQ), so
    # P(GBPQ) would predict part of the error by construction (range compression,
    # already measured by the OLS slope in Part 1).
    "Calib_P_outside": ("P outside calib. range", "Calibration"),
    "Calib_T_outside": ("T outside calib. range", "Calibration"),
    "Calib_n_violations": ("No. of composition limits violated", "Calibration"),
}
GROUP_COLORS = {"Garnet": "#c0392b", "Plagioclase": "#8e44ad", "Hornblende": "#27ae60",
                "P-T conditions": "#2c3e50", "Calibration": "#e67e22"}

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
    """Read S4 and pick the needed columns by their header labels.
    The first occurrence of each label is used (the fixed-input block)."""
    raw = pd.read_excel(path, header=None)
    hdr = [norm_label(h) for h in raw.iloc[S4_HEADER_ROW]]
    out = {}
    for label, new in [("Source", "Source"), ("Sample", "Sample"), ("Rock", "Rock")] + S4_LABELS:
        hits = [i for i, h in enumerate(hdr) if h == norm_label(label)]
        if not hits:
            raise ValueError(f"S4: column '{label}' not found")
        out[new] = raw.iloc[S4_HEADER_ROW + 1:, hits[0]].to_numpy()
    df = pd.DataFrame(out)
    for c in df.columns:
        if c not in ("Source", "Sample", "Rock"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[df["Source"].notna()].reset_index(drop=True)


def publication_key(s):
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
    """First author + year; same key with different titles -> _a, _b."""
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


def agreement(ref, est):
    """Accuracy and precision of `est` against the GBPQ reference."""
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    e = est - ref
    bias, sd = e.mean(), e.std(ddof=1)
    cov = np.mean((ref - ref.mean()) * (est - est.mean()))
    slope, icpt = np.polyfit(ref, est, 1)
    return dict(N=len(e), Bias=bias, SD=sd, LoA_low=bias - 1.96 * sd, LoA_high=bias + 1.96 * sd,
                MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e ** 2)),
                Pearson_r=stats.pearsonr(ref, est)[0],
                Lin_CCC=2 * cov / (ref.var() + est.var() + (ref.mean() - est.mean()) ** 2),
                OLS_slope=slope, OLS_intercept=icpt,
                Within_1kbar_pct=100 * np.mean(np.abs(e) <= 1.0))


def cluster_weights(groups, rng):
    """Publication-cluster bootstrap: how often each row is drawn."""
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    return np.bincount(rng.integers(0, G, G), minlength=G)[inv].astype(float)


def bootstrap_agreement_ci(groups, e, seed):
    """95 % CIs of Bias, SD, MAE and RMSE of an error vector e."""
    rng = np.random.default_rng(seed)
    out = np.empty((N_BOOT, 4))
    for b in range(N_BOOT):
        w = cluster_weights(groups, rng)
        sw = w.sum()
        m = (w * e).sum() / sw
        out[b] = [m, np.sqrt((w * (e - m) ** 2).sum() / sw), (w * np.abs(e)).sum() / sw,
                  np.sqrt((w * e ** 2).sum() / sw)]
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    return {f"{k}_CI_low": l for k, l in zip(("Bias", "SD", "MAE", "RMSE"), lo)} | \
           {f"{k}_CI_high": h for k, h in zip(("Bias", "SD", "MAE", "RMSE"), hi)}


def make_models(seed):
    return {
        "Ridge": (make_pipeline(StandardScaler(), Ridge()),
                  {"ridge__alpha": np.logspace(-2, 3, 11)}),
        "RandomForest": (RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=1),
                         {"min_samples_leaf": [2, 4, 6], "max_features": [0.33, 0.66]}),
        "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, n_jobs=1,
                                 verbosity=0),
                    {"max_depth": [2, 3], "min_child_weight": [2, 5]}),
        "Null": (DummyRegressor(strategy="mean"), None),
    }


def fit_tuned(name, X, y, g, seed, n_splits):
    est, grid = make_models(seed)[name]
    if grid is None:
        return clone(est).fit(X, y)
    gs = GridSearchCV(clone(est), grid, cv=GroupKFold(n_splits=n_splits),
                      scoring="neg_mean_squared_error", n_jobs=N_JOBS)
    gs.fit(X, y, groups=g)
    return gs.best_estimator_


def nested_oof(X, y, groups):
    """Out-of-publication predictions of every model, averaged over repeats."""
    names = ("Ridge", "RandomForest", "XGBoost", "Null")
    preds = {n: np.zeros((REPEATS, len(y))) for n in names}
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, y, groups):
            assert not set(groups[tr]) & set(groups[te]), "publication leakage"
            for n in names:
                model = fit_tuned(n, X[tr], y[tr], groups[tr], RANDOM_SEED + rep, INNER_FOLDS)
                preds[n][rep, te] = model.predict(X[te])
    oof = {n: p.mean(0) for n, p in preds.items()}
    oof["ML_ensemble"] = (oof["RandomForest"] + oof["XGBoost"]) / 2
    return oof


def skill_with_ci(groups, y, pred, null, seed):
    """Skill = 1 - MSE(model)/MSE(null), with publication-cluster 95 % CI."""
    s = 1 - np.mean((y - pred) ** 2) / np.mean((y - null) ** 2)
    rng = np.random.default_rng(seed)
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        w = cluster_weights(groups, rng)
        boot[b] = 1 - (w * (y - pred) ** 2).sum() / (w * (y - null) ** 2).sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return s, lo, hi, np.mean(boot <= 0)


def stats_box(ax, text, loc=(0.03, 0.97)):
    ax.text(*loc, text, transform=ax.transAxes, va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6"))


# =============================================================================
# 3. LOAD DATA AND BUILD INPUTS
# =============================================================================
STEP = "Step16_2_GHPQ_Accuracy_ML"
log = setup_logger(OUT, STEP)
t0 = time.time()
log.info("=" * 78)
log.info("STEP 16.2 — GHPQ89 / 90 / 00 vs GBPQ: accuracy, precision and ML error analysis")
log.info("=" * 78)

df = read_s4(S4_FILE)
df["PubKey"] = assign_publication_keys(df["Source"])
log.info("Rocks: %d | publications: %d", len(df), df["PubKey"].nunique())

# mineral end-members and ratios
gsum = df[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
df["Grt_XAlm"], df["Grt_XPrp"] = df["Grt_Fe"] / gsum, df["Grt_Mg"] / gsum
df["Grt_XGrs"], df["Grt_XSps"] = df["Grt_Ca"] / gsum, df["Grt_Mn"] / gsum
df["Pl_XAn"] = df["Pl_Ca"] / (df["Pl_Ca"] + df["Pl_Na"] + df["Pl_K"])
df["Hbl_XFe"] = df["Hbl_Fe"] / (df["Hbl_Fe"] + df["Hbl_Mg"])
df["Hbl_CaNaK"] = df["Hbl_Ca"] + df["Hbl_Na"] + df["Hbl_K"]

# failed conventional calculations
failed = []
for v, col in VERSIONS.items():
    bad = df[col].notna() & ~df[col].between(*PLAUSIBLE_P)
    failed += [dict(Version=v, Sample=df.loc[i, "Sample"], PubKey=df.loc[i, "PubKey"],
                    P_kbar=df.loc[i, col]) for i in np.where(bad)[0]]
    df.loc[bad, col] = np.nan
failed = pd.DataFrame(failed, columns=["Version", "Sample", "PubKey", "P_kbar"])
log.info("Failed (implausible) outputs excluded: %d", len(failed))


def calibration_features(v):
    """Rock position relative to the calibration of version v."""
    pmin, pmax, tmin, tmax = CALIB_PT[v]
    p, t = df["P_GBPQ"], df["T_GB00"]
    p_out = np.maximum(0, np.maximum(pmin - p, p - pmax))
    t_out = np.maximum(0, np.maximum(tmin - t, t - tmax))
    viol = pd.DataFrame({f"{f}": ~df[f].between(lo, hi) for f, lo, hi in CALIB_COMP[v]})
    return p_out, t_out, viol


# =============================================================================
# 4. PART 1 — ACCURACY AND PRECISION
# =============================================================================
y_ref = df["P_GBPQ"].to_numpy(float)
groups_all = df["PubKey"].to_numpy()
part1, domain_rows, viol_rows = [], [], []
for k, (v, col) in enumerate(VERSIONS.items()):
    est = df[col].to_numpy(float)
    ok = np.isfinite(est)
    e = est[ok] - y_ref[ok]
    row = dict(Version=v, N_publications=len(set(groups_all[ok])), **agreement(y_ref[ok], est[ok]))
    row |= bootstrap_agreement_ci(groups_all[ok], e, RANDOM_SEED + k)
    part1.append(row)

    p_out, t_out, viol = calibration_features(v)
    in_pt = (p_out == 0) & (t_out == 0)
    in_comp = ~viol.any(axis=1)
    for lab, mask in (("All rocks", np.ones(len(df), bool)),
                      ("Inside calibration P-T range", in_pt),
                      ("Outside calibration P-T range", ~in_pt),
                      ("Inside all composition limits", in_comp),
                      ("Violating >= 1 composition limit", ~in_comp),
                      ("Inside P-T range AND composition limits", in_pt & in_comp)):
        m = np.asarray(mask) & ok
        if m.sum() >= 3:
            ee = est[m] - y_ref[m]
            domain_rows.append(dict(Version=v, Subset=lab, N=int(m.sum()),
                                    N_publications=len(set(groups_all[m])),
                                    Bias=ee.mean(), SD=ee.std(ddof=1), MAE=np.abs(ee).mean(),
                                    RMSE=np.sqrt(np.mean(ee ** 2)),
                                    Within_1kbar_pct=100 * np.mean(np.abs(ee) <= 1)))
        else:
            domain_rows.append(dict(Version=v, Subset=lab, N=int(m.sum())))
    for f, lo, hi in CALIB_COMP[v]:
        bad = viol[f].to_numpy() & ok
        viol_rows.append(dict(Version=v, Criterion=f"{lo:g} <= {f} <= {hi:g}",
                              N_violating=int(bad.sum()),
                              Pct_violating=100 * bad.sum() / ok.sum(),
                              MAE_violating=np.abs(est[bad] - y_ref[bad]).mean() if bad.any() else np.nan,
                              MAE_compliant=np.abs(est[~bad & ok] - y_ref[~bad & ok]).mean()))
part1 = pd.DataFrame(part1)
domain = pd.DataFrame(domain_rows)
violations = pd.DataFrame(viol_rows)
log.info("PART 1 — accuracy (bias) and precision (SD) against GBPQ:\n%s",
         part1[["Version", "N", "Bias", "Bias_CI_low", "Bias_CI_high", "SD", "MAE", "RMSE",
                "Lin_CCC", "Within_1kbar_pct"]].round(3).to_string(index=False))
log.info("Inside vs outside the calibration:\n%s",
         domain.round(3).to_string(index=False))

# =============================================================================
# 5. PART 2 — ML EXPLAINS THE ERROR OF EACH VERSION
# =============================================================================
part2, budget, shap_feat, shap_group, shap_store = [], [], [], [], {}
feat_cols = list(FEATURES)
for k, (v, col) in enumerate(VERSIONS.items()):
    t1 = time.time()
    p_out, t_out, viol = calibration_features(v)
    df["Calib_P_outside"], df["Calib_T_outside"] = p_out, t_out
    df["Calib_n_violations"] = viol.sum(axis=1)
    ok = df[col].notna().to_numpy()
    X = df.loc[ok, feat_cols].to_numpy(float)
    e = (df.loc[ok, col] - df.loc[ok, "P_GBPQ"]).to_numpy(float)
    g = groups_all[ok]
    if np.isnan(X).any():
        raise ValueError(f"{v}: missing ML inputs")

    oof = nested_oof(X, e, g)
    df.loc[ok, f"Error_{v}"] = e
    df.loc[ok, f"ML_predicted_error_{v}"] = oof["ML_ensemble"]
    for n in ("Ridge", "RandomForest", "XGBoost", "ML_ensemble"):
        s, lo, hi, p = skill_with_ci(g, e, oof[n], oof["Null"], RANDOM_SEED + 10 * k)
        part2.append(dict(Version=v, Model=n, N=len(e), N_publications=len(set(g)),
                          RMSE_error_prediction=np.sqrt(np.mean((e - oof[n]) ** 2)),
                          RMSE_null=np.sqrt(np.mean((e - oof["Null"]) ** 2)),
                          Skill=s, Skill_CI_low=lo, Skill_CI_high=hi, p_skill_le_0=p,
                          Systematic_error_detected=bool(lo > 0)))

    # error budget (kbar^2): bias^2 + explained by ML + unexplained
    mse_null = np.mean((e - oof["Null"]) ** 2)
    mse_ml = np.mean((e - oof["ML_ensemble"]) ** 2)
    explained = max(0.0, mse_null - mse_ml)
    parts = dict(Bias_sq=np.mean(e) ** 2, ML_explained=explained,
                 Unexplained=mse_null - explained)
    tot = sum(parts.values())
    budget.append(dict(Version=v, **{f"{a}_kbar2": b for a, b in parts.items()},
                       **{f"{a}_pct": 100 * b / tot for a, b in parts.items()}))

    # SHAP on the final ensemble (average of RF and XGBoost SHAP values)
    Xdf = pd.DataFrame(X, columns=feat_cols)
    svs, base = [], []
    for n in ("RandomForest", "XGBoost"):
        model = fit_tuned(n, X, e, g, RANDOM_SEED, OUTER_FOLDS)
        ex = shap.TreeExplainer(model)
        svs.append(ex.shap_values(Xdf))
        base.append(float(np.ravel(ex.expected_value)[0]))
    sv = (svs[0] + svs[1]) / 2
    shap_store[v] = shap.Explanation(values=sv, base_values=np.full(len(e), np.mean(base)),
                                     data=X, feature_names=[FEATURES[f][0] for f in feat_cols])
    imp = np.abs(sv).mean(0)
    rf_xgb_agree = stats.spearmanr(np.abs(svs[0]).mean(0), np.abs(svs[1]).mean(0))[0]
    for j, f in enumerate(feat_cols):
        rho = (stats.spearmanr(X[:, j], sv[:, j])[0]
               if np.ptp(X[:, j]) > 0 and np.ptp(sv[:, j]) > 0 else np.nan)
        shap_feat.append(dict(Version=v, Feature=FEATURES[f][0], Group=FEATURES[f][1],
                              Mean_abs_SHAP_kbar=imp[j],
                              Direction=("no effect" if np.isnan(rho) else
                                         "higher value -> GHPQ reads higher" if rho > 0
                                         else "higher value -> GHPQ reads lower"),
                              Spearman_value_vs_SHAP=rho,
                              RF_XGB_importance_agreement=rf_xgb_agree))
    log.info("%s: ML ensemble skill %.2f | RF-XGB importance agreement rho=%.2f | %.0f s",
             v, part2[-1]["Skill"], rf_xgb_agree, time.time() - t1)

part2 = pd.DataFrame(part2)
budget = pd.DataFrame(budget)
shap_feat = (pd.DataFrame(shap_feat)
             .sort_values(["Version", "Mean_abs_SHAP_kbar"], ascending=[True, False]))
shap_feat["Rank"] = shap_feat.groupby("Version").cumcount() + 1
shap_group = shap_feat.groupby(["Version", "Group"])["Mean_abs_SHAP_kbar"].sum().reset_index()
shap_group["Share_pct"] = 100 * shap_group["Mean_abs_SHAP_kbar"] / \
    shap_group.groupby("Version")["Mean_abs_SHAP_kbar"].transform("sum")
log.info("PART 2 — can ML predict each version's error? (skill vs null = bias only)\n%s",
         part2.round(3).to_string(index=False))
log.info("Error budget:\n%s", budget.round(3).to_string(index=False))
log.info("Top 5 SHAP features:\n%s",
         shap_feat[shap_feat["Rank"] <= 5][["Version", "Rank", "Feature", "Mean_abs_SHAP_kbar",
                                            "Direction"]].round(3).to_string(index=False))

# =============================================================================
# 6. FIGURES (manuscript / PPT ready)
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.0,
                     "axes.titleweight": "bold"})
vers = list(VERSIONS)

# Fig 1 — parity (accuracy) and Bland-Altman (precision)
fig, axes = plt.subplots(2, 3, figsize=(17, 11))
lims = (0.0, 20.0)
line = np.array(lims)
for c, v in enumerate(vers):
    est = df[VERSIONS[v]].to_numpy(float)
    ok = np.isfinite(est)
    r = part1.set_index("Version").loc[v]
    ax = axes[0, c]
    ax.scatter(y_ref[ok], est[ok], s=32, color=COLORS[v], alpha=0.8, edgecolor="white", lw=0.5)
    ax.plot(line, line, "k--", lw=1.5, label="1:1 line")
    ax.plot(line, line + BAND, ":", color="0.35", lw=1.2, label=f"\u00b1{BAND:g} kbar")
    ax.plot(line, line - BAND, ":", color="0.35", lw=1.2)
    ax.plot(line, r["OLS_intercept"] + r["OLS_slope"] * line, "-", color=COLORS[v], lw=1.6,
            label="OLS fit")
    n_off = int(np.sum(ok & ((est < lims[0]) | (est > lims[1]))))
    ax.set(xlim=lims, ylim=lims, xlabel="GBPQ pressure (kbar)",
           ylabel=f"{v} average pressure (kbar)", title=f"({'abc'[c]}) {v} vs GBPQ")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    stats_box(ax, f"N = {int(r['N'])}\nBias = {r['Bias']:+.2f} kbar\nMAE = {r['MAE']:.2f} kbar\n"
                  f"RMSE = {r['RMSE']:.2f} kbar\nCCC = {r['Lin_CCC']:.2f}"
                  + (f"\n{n_off} off-scale" if n_off else ""))
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1, c]
    m = (y_ref[ok] + est[ok]) / 2
    ax.scatter(m, est[ok] - y_ref[ok], s=32, color=COLORS[v], alpha=0.8, edgecolor="white", lw=0.5)
    ax.axhline(0, color="0.5", lw=1)
    ax.axhline(r["Bias"], color="k", lw=1.8, label=f"Bias {r['Bias']:+.2f}")
    ax.axhline(r["LoA_low"], color="k", ls="--", lw=1.2,
               label=f"95% LoA {r['LoA_low']:+.2f} / {r['LoA_high']:+.2f}")
    ax.axhline(r["LoA_high"], color="k", ls="--", lw=1.2)
    ax.set(xlabel="Mean of GHPQ and GBPQ (kbar)", ylabel=f"{v} \u2212 GBPQ (kbar)",
           title=f"({'def'[c]}) {v}: precision (SD = {r['SD']:.2f} kbar)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
ylo = min(a.get_ylim()[0] for a in axes[1])
yhi = max(a.get_ylim()[1] for a in axes[1])
for a in axes[1]:
    a.set_ylim(ylo, yhi)
fig.suptitle("Part 1 \u2014 Accuracy and precision of the GHPQ barometers against GBPQ "
             f"(Table S4, n = {len(df)})", fontsize=16, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig1_GHPQ_accuracy_precision.{ext}", dpi=300)
plt.close(fig)

# Fig 2 — accuracy-precision summary (one point per version, ideal = origin)
fig, ax = plt.subplots(figsize=(7, 6))
for _, r in part1.iterrows():
    v = r["Version"]
    ax.errorbar(r["Bias"], r["SD"],
                xerr=[[r["Bias"] - r["Bias_CI_low"]], [r["Bias_CI_high"] - r["Bias"]]],
                yerr=[[r["SD"] - r["SD_CI_low"]], [r["SD_CI_high"] - r["SD"]]],
                fmt="o", ms=11, color=COLORS[v], ecolor=COLORS[v], capsize=4, lw=1.5)
    ax.annotate(f"{v}\nMAE {r['MAE']:.2f}", (r["Bias"], r["SD"]), xytext=(10, 8),
                textcoords="offset points", fontsize=10, weight="bold", color=COLORS[v])
ax.axvline(0, color="0.5", lw=1)
ax.scatter([0], [0], marker="*", s=250, color="gold", edgecolor="k", zorder=5,
           label="Ideal (no bias, no scatter)")
ax.set(xlabel="Accuracy: bias against GBPQ (kbar)", ylabel="Precision: SD of differences (kbar)",
       title="Accuracy versus precision (95 % CI)")
ax.set_xlim(min(-2, part1["Bias_CI_low"].min() - 0.5), max(2, part1["Bias_CI_high"].max() + 1.2))
ax.set_ylim(0, part1["SD_CI_high"].max() * 1.15)
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig2_accuracy_vs_precision.{ext}", dpi=300)
plt.close(fig)

# Fig 3 — Can ML explain the error? (skill + error budget)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
ax = axes[0]
models = ["Ridge", "RandomForest", "XGBoost", "ML_ensemble"]
mcol = {"Ridge": "#95a5a6", "RandomForest": "#3b7ea1", "XGBoost": "#d4a24c",
        "ML_ensemble": "#2c3e50"}
w = 0.2
for i, mname in enumerate(models):
    d = part2[part2["Model"] == mname].set_index("Version").loc[vers]
    x = np.arange(len(vers)) + (i - 1.5) * w
    ax.bar(x, d["Skill"], w, color=mcol[mname], label=mname.replace("_", " "))
    ax.errorbar(x, d["Skill"], yerr=[d["Skill"] - d["Skill_CI_low"], d["Skill_CI_high"] - d["Skill"]],
                fmt="none", ecolor="k", lw=1, capsize=2)
ax.axhline(0, color="k", lw=1)
ax.set_ylim(-0.6, 1.0)      # very wide Ridge CIs are cut at -0.6 (full values in workbook)
ax.set_xticks(range(len(vers)))
ax.set_xticklabels(vers)
ax.set_ylabel("Out-of-publication skill\n1 \u2212 MSE(ML) / MSE(bias only)")
ax.set_title("(a) Can ML predict each barometer's error?")
ax.legend(fontsize=9, ncol=2)
ax.grid(axis="y", alpha=0.3)
ax.text(0.01, 0.02, "> 0: error is systematic and explained by the inputs\n"
        "\u2264 0: error beyond the bias is random scatter", transform=ax.transAxes, fontsize=8.5,
        color="0.3")

ax = axes[1]
bcols = {"Bias_sq": "#7f8c8d", "ML_explained": "#e67e22", "Unexplained": "#d5dbdb"}
blab = {"Bias_sq": "Constant bias", "ML_explained": "Explained by chemistry / conditions (ML)",
        "Unexplained": "Unexplained (random scatter)"}
left = np.zeros(len(vers))
bd = budget.set_index("Version").loc[vers]
for part in ("Bias_sq", "ML_explained", "Unexplained"):
    vals = bd[f"{part}_pct"].to_numpy()
    ax.barh(vers, vals, left=left, color=bcols[part], edgecolor="white", label=blab[part])
    for yy, (l, val) in enumerate(zip(left, vals)):
        if val >= 6:
            ax.text(l + val / 2, yy, f"{val:.0f}%", ha="center", va="center", fontsize=10,
                    weight="bold")
    left += vals
for yy, v in enumerate(vers):
    ax.text(101, yy, f"RMSE {part1.set_index('Version').loc[v, 'RMSE']:.2f} kbar",
            va="center", fontsize=9)
ax.set_xlim(0, 125)
ax.invert_yaxis()
ax.set_xlabel("Share of total squared error (%)")
ax.set_title("(b) Error budget of each barometer")
ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2)
fig.suptitle("Part 2 \u2014 Machine-learning analysis of the GHPQ error (P GHPQ \u2212 P GBPQ)",
             fontsize=15, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig3_ML_error_skill_and_budget.{ext}", dpi=300)
plt.close(fig)

# Fig 4 — which characteristics control the error? (top 10 mean |SHAP|)
fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
for ax, v in zip(axes, vers):
    d = shap_feat[(shap_feat["Version"] == v) & (shap_feat["Rank"] <= 10)].iloc[::-1]
    ax.barh(d["Feature"], d["Mean_abs_SHAP_kbar"], color=d["Group"].map(GROUP_COLORS))
    sk = part2[(part2["Version"] == v) & (part2["Model"] == "ML_ensemble")].iloc[0]
    flag = "" if sk["Systematic_error_detected"] else "\n(skill CI includes 0: interpret with care)"
    ax.set_title(f"{v}  (ML skill {sk['Skill']:.2f}){flag}", fontsize=12)
    ax.set_xlabel("Mean |SHAP| (kbar of error)")
    ax.grid(axis="x", alpha=0.3)
axes[0].legend(handles=[Patch(color=c, label=l) for l, c in GROUP_COLORS.items()],
               fontsize=9, loc="lower right")
fig.suptitle("Part 2 \u2014 Mineral-chemistry and calibration characteristics controlling "
             "the GHPQ error (SHAP, RF + XGBoost)", fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig4_SHAP_importance.{ext}", dpi=300)
plt.close(fig)

# Fig 5 — SHAP beeswarm, one per version (direction of each effect)
for v in vers:
    fig, ax = plt.subplots(figsize=(9, 6.5))
    shap.plots.beeswarm(shap_store[v], max_display=12, ax=ax, show=False, plot_size=None)
    ax.set_xlabel(f"SHAP value: contribution to {v} \u2212 GBPQ error (kbar)")
    ax.set_title(f"{v}: how each input shifts the pressure error", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / f"Fig5_SHAP_beeswarm_{v}.png", dpi=300)
    plt.close(fig)

# Fig 6 — dependence of the error on the top-2 inputs of each version
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
for c, v in enumerate(vers):
    ex = shap_store[v]
    top = np.argsort(-np.abs(ex.values).mean(0))[:2]
    for r, j in enumerate(top):
        ax = axes[r, c]
        ax.scatter(ex.data[:, j], ex.values[:, j], s=30, color=COLORS[v], alpha=0.8,
                   edgecolor="white", lw=0.5)
        ax.axhline(0, color="0.5", lw=1)
        ax.set(xlabel=ex.feature_names[j], ylabel="SHAP (kbar of error)",
               title=f"{v}: {ex.feature_names[j]}")
        ax.grid(alpha=0.25)
fig.suptitle("Part 2 \u2014 How the two most important inputs change each barometer's error",
             fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
fig.savefig(FIG / "Fig6_SHAP_dependence_top2.png", dpi=300)
plt.close(fig)
log.info("Figures saved: %s", FIG)

# =============================================================================
# 7. KEY FINDINGS (plain sentences for the manuscript / slides)
# =============================================================================
findings = []
best = part1.sort_values("MAE").iloc[0]
findings.append(f"Most accurate GHPQ version against GBPQ: {best['Version']} "
                f"(MAE {best['MAE']:.2f} kbar, 95% CI {best['MAE_CI_low']:.2f}-{best['MAE_CI_high']:.2f}).")
for _, r in part1.iterrows():
    findings.append(
        f"{r['Version']}: bias {r['Bias']:+.2f} kbar (CI {r['Bias_CI_low']:+.2f} to "
        f"{r['Bias_CI_high']:+.2f}), precision SD {r['SD']:.2f} kbar, "
        f"{r['Within_1kbar_pct']:.0f}% of rocks within 1 kbar, CCC {r['Lin_CCC']:.2f}.")
for v in vers:
    sk = part2[(part2["Version"] == v) & (part2["Model"] == "ML_ensemble")].iloc[0]
    b = budget.set_index("Version").loc[v]
    top3 = ", ".join(shap_feat[(shap_feat["Version"] == v) & (shap_feat["Rank"] <= 3)]["Feature"])
    verdict = ("part of the error is systematic and predictable from the inputs"
               if sk["Systematic_error_detected"] else
               "beyond the bias, the error could not be predicted (random scatter)")
    findings.append(
        f"{v}: ML skill {sk['Skill']:.2f} (CI {sk['Skill_CI_low']:.2f} to {sk['Skill_CI_high']:.2f}); "
        f"{verdict}. Error budget: bias {b['Bias_sq_pct']:.0f}%, ML-explained "
        f"{b['ML_explained_pct']:.0f}%, unexplained {b['Unexplained_pct']:.0f}%. "
        f"Main controls (SHAP): {top3}.")
key_findings = pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings})
for f in findings:
    log.info("FINDING: %s", f)

# =============================================================================
# 8. WORKBOOK
# =============================================================================
readme = pd.DataFrame({"Item": [
    "Question", "Reference", "Versions", "Data", "Part 1", "Part 2 target", "Part 2 inputs",
    "Part 2 models", "Validation", "Skill", "Error budget", "SHAP", "Calibration limits",
    "Excluded", "Caveats"], "Description": [
    "Accuracy, precision and controls on the error of the GHPQ barometers",
    "P(GBPQ) average iterated with T(GB00), validated against GASP in Step 16.1",
    "GHPQ89 (Kohn & Spear 1989), GHPQ90 (Kohn & Spear 1990), GHPQ00 (Dale et al. 2000); "
    "averages only, computed at T(GB00)",
    f"Table S4: {len(df)} rocks, {df['PubKey'].nunique()} publications",
    "Bias (accuracy), SD and 95% limits of agreement (precision), MAE, RMSE, CCC; "
    "95% CIs by resampling whole publications",
    "Error = P(GHPQ) - P(GBPQ)",
    "Garnet Alm, Prp, Grs, Sps; plagioclase An; hornblende Si, Al, Ti, Fe/(Fe+Mg), Mn, Ca, Na, K; "
    "T(GB00); distance outside calibration P and T range; number of calibration "
    "composition limits violated (version-specific)",
    "Random Forest, XGBoost, their average (ML ensemble), Ridge, null (mean error = bias)",
    f"Nested GroupKFold by publication: outer {OUTER_FOLDS} x {REPEATS} repeats, inner {INNER_FOLDS}",
    "1 - MSE(model)/MSE(null); CI from publication-cluster bootstrap; "
    "systematic error detected if the CI lower bound > 0",
    "Total squared error split into bias^2, ML-explained and unexplained parts",
    "TreeExplainer on RF and XGBoost fitted to all rocks; ensemble SHAP = their average",
    "Sheet Calibration_limits; GHPQ89 Hbl Mn limit read from a poor scan: verify",
    f"Outputs outside {PLAUSIBLE_P} kbar (sheet Failed_outputs)",
    "88 rocks / 44 publications: modest power. GBPQ itself has ~0.45 kbar uncertainty "
    "(Step 16.1). All rocks contain biotite (needed for GBPQ)."]})
limits = pd.DataFrame([dict(Version=v, Criterion=f, Min=lo, Max=hi) for v in vers
                       for f, lo, hi in CALIB_COMP[v]] +
                      [dict(Version=v, Criterion="P range (kbar)", Min=CALIB_PT[v][0],
                            Max=CALIB_PT[v][1]) for v in vers] +
                      [dict(Version=v, Criterion="T range (degC)", Min=CALIB_PT[v][2],
                            Max=CALIB_PT[v][3]) for v in vers])
rock_cols = (["PubKey", "Source", "Sample", "Rock", "T_GB00", "P_GBPQ"] + list(VERSIONS.values())
             + [c for c in df.columns if c.startswith(("Error_", "ML_predicted_error_"))]
             + [f for f in FEATURES if not f.startswith("Calib_") and f != "T_GB00"])
xlsx = OUT / f"{STEP}.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    key_findings.to_excel(xw, sheet_name="Key_findings", index=False)
    part1.to_excel(xw, sheet_name="P1_Accuracy_Precision", index=False)
    domain.to_excel(xw, sheet_name="P1_Inside_vs_outside_calib", index=False)
    violations.to_excel(xw, sheet_name="P1_Composition_limits_effect", index=False)
    part2.to_excel(xw, sheet_name="P2_ML_skill", index=False)
    budget.to_excel(xw, sheet_name="P2_Error_budget", index=False)
    shap_feat.to_excel(xw, sheet_name="P2_SHAP_features", index=False)
    shap_group.to_excel(xw, sheet_name="P2_SHAP_by_group", index=False)
    limits.to_excel(xw, sheet_name="Calibration_limits", index=False)
    failed.to_excel(xw, sheet_name="Failed_outputs", index=False)
    df[rock_cols].to_excel(xw, sheet_name="Rock_level_data", index=False)
log.info("Workbook saved: %s", xlsx)
log.info("STEP 16.2 COMPLETED in %.0f s", time.time() - t0)
