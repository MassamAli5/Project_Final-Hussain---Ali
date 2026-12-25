# -*- coding: utf-8 -*-
"""
STEP 19 — GHPQ90 CORRECTION TOOL (for use in future studies)
=============================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).

Step 16.3 showed that an ML correction makes GHPQ90 (Kohn & Spear 1990) the
only barometer that is reliable in the natural rocks (MAE 1.43 -> 0.52 kbar,
out-of-publication). That result exists only inside the study. This script
turns it into a tool another petrologist can apply to a NEW rock:

  1  Final model      Random forest + XGBoost trained on all S4 rocks, saved to
                      a file (same inputs and settings as Step 16.3).
  2  Uncertainty      A prediction interval for every corrected pressure
                      (split-conformal, from the out-of-publication errors;
                      its coverage is checked on held-out publications).
  3  Domain check     Flags rocks that do not resemble the training rocks
                      (range check + Mahalanobis distance). Outside the
                      domain the correction must not be trusted.
  4  By-hand equation A short linear correction (few mineral-chemistry terms)
                      chosen by out-of-publication error, with bootstrap CIs.
  5  Excel calculator Enter mineral chemistry, T and P(GHPQ90): returns the
                      equation-corrected P, its interval and the domain flag.
                      The companion script GHPQ90_correct.py fills in the
                      ML-corrected P for the same sheet.

What the user must supply for each new rock (as in Table S4):
  garnet Fe, Mg, Ca, Mn; plagioclase Ca, Na, K; hornblende Si, Ti, Al, Fe,
  Mn, Mg, Ca, Na, K (cations per formula unit); temperature T (degC); and
  P(GHPQ90) = average of the Fe and Mg versions computed at that T.
The model was trained with T from GB00 (garnet-biotite, Holdaway 2000).

OUTPUT  results/Step19_GHPQ90_Correction_Tool/
"""

# =============================================================================
# 0. IMPORTS
# =============================================================================
import json
import logging
import re
import sys
import time
import unicodedata
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.base import clone
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
OUT = BASE_DIR / "results" / "Step19_GHPQ90_Correction_Tool"
FIG = BASE_DIR / "figures" / OUT.name

RANDOM_SEED = 20261219
N_BOOT = 2000
OUTER_FOLDS, INNER_FOLDS, REPEATS = 5, 4, 3
N_JOBS = -1
PLAUSIBLE_P = (0.0, 25.0)
LEVELS = (0.68, 0.90, 0.95)          # prediction-interval levels
RANGE_MARGIN = 0.10                  # 'caution' if outside training range by <= 10% of the range

CALIB_P = (2.5, 13.0)                # GHPQ90 calibration range (kbar)
CALIB_T = (500.0, 800.0)             # (degC)
INF = np.inf
CALIB_COMP = [("Hbl_Al", 1.9, 3.75), ("Hbl_Ti", 0.0, 0.275), ("Hbl_Ca", 1.5, INF),
              ("Hbl_Na", 0.3, 0.6), ("Hbl_K", 0.0, 0.4), ("Hbl_XFe", 0.4, 0.6),
              ("Grt_Mn", 0.0, 0.45), ("Pl_Ca", 0.15, 0.70)]

S4_HEADER_ROW = 1
S4_LABELS = [
    ("Source", "Source"), ("Sample", "Sample"), ("Rock", "Rock"),
    ("T(GB00)", "T"), ("P(GBPQ)(ave)", "P_GBPQ"), ("P(GHPQ90ave)", "P_GHPQ90"),
    ("Fe(Grt)", "Grt_Fe"), ("Mg(Grt)", "Grt_Mg"), ("Ca(Grt)", "Grt_Ca"), ("Mn(Grt)", "Grt_Mn"),
    ("Ca(Pl)", "Pl_Ca"), ("Na(Pl)", "Pl_Na"), ("K(Pl)", "Pl_K"),
    ("Si (Hbl)", "Hbl_Si"), ("Ti (Hbl)", "Hbl_Ti"), ("Al (Hbl)", "Hbl_Al"),
    ("Fe (Hbl)", "Hbl_Fe"), ("Mn (Hbl)", "Hbl_Mn"), ("Mg (Hbl)", "Hbl_Mg"),
    ("Ca (Hbl)", "Hbl_Ca"), ("Na (Hbl)", "Hbl_Na"), ("K (Hbl)", "Hbl_K"),
]
# raw inputs the user supplies (order = Excel input columns)
RAW_INPUTS = ["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn", "Pl_Ca", "Pl_Na", "Pl_K",
              "Hbl_Si", "Hbl_Ti", "Hbl_Al", "Hbl_Fe", "Hbl_Mn", "Hbl_Mg", "Hbl_Ca",
              "Hbl_Na", "Hbl_K", "T", "P_GHPQ90"]
RAW_LABELS = {"Grt_Fe": "Fe (Grt)", "Grt_Mg": "Mg (Grt)", "Grt_Ca": "Ca (Grt)", "Grt_Mn": "Mn (Grt)",
              "Pl_Ca": "Ca (Pl)", "Pl_Na": "Na (Pl)", "Pl_K": "K (Pl)",
              "Hbl_Si": "Si (Hbl)", "Hbl_Ti": "Ti (Hbl)", "Hbl_Al": "Al (Hbl)", "Hbl_Fe": "Fe (Hbl)",
              "Hbl_Mn": "Mn (Hbl)", "Hbl_Mg": "Mg (Hbl)", "Hbl_Ca": "Ca (Hbl)", "Hbl_Na": "Na (Hbl)",
              "Hbl_K": "K (Hbl)", "T": "T (°C)", "P_GHPQ90": "P GHPQ90 (kbar)"}
CHEM = ["Grt_XAlm", "Grt_XPrp", "Grt_XGrs", "Grt_XSps", "Pl_XAn",
        "Hbl_Si", "Hbl_Al", "Hbl_Ti", "Hbl_XFe", "Hbl_Mn", "Hbl_Ca", "Hbl_Na", "Hbl_K"]
FEATURES = CHEM + ["T", "P_GHPQ90", "Calib_P_outside", "Calib_T_outside", "Calib_n_violations"]
DOMAIN_VARS = CHEM + ["T", "P_GHPQ90"]

EQ_CANDIDATES = {
    "P only (linear recalibration)": ["P_GHPQ90"],
    "An": ["Pl_XAn"],
    "An + P": ["Pl_XAn", "P_GHPQ90"],
    "An + Si + Na": ["Pl_XAn", "Hbl_Si", "Hbl_Na"],
    "An + Si + Na + P": ["Pl_XAn", "Hbl_Si", "Hbl_Na", "P_GHPQ90"],
    "An + Si + Na + P + T": ["Pl_XAn", "Hbl_Si", "Hbl_Na", "P_GHPQ90", "T"],
    "An + Si + Na + Prp + P": ["Pl_XAn", "Hbl_Si", "Hbl_Na", "Grt_XPrp", "P_GHPQ90"],
}
EQ_TOLERANCE = 0.02     # prefer the shorter equation if within 0.02 kbar MAE of the best


# =============================================================================
# 2. HELPERS
# =============================================================================
def setup_logger(out_dir, name):
    for _d in (out_dir, FIG, LOG_DIR): _d.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(name)
    lg.handlers.clear(); lg.setLevel(logging.INFO); lg.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for h in (logging.FileHandler(LOG_DIR / f"{name}.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt); lg.addHandler(h)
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


def add_features(df):
    """Derived inputs exactly as in Step 16.3 (GHPQ90)."""
    d = df.copy()
    gsum = d[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
    d["Grt_XAlm"], d["Grt_XPrp"] = d["Grt_Fe"] / gsum, d["Grt_Mg"] / gsum
    d["Grt_XGrs"], d["Grt_XSps"] = d["Grt_Ca"] / gsum, d["Grt_Mn"] / gsum
    d["Pl_XAn"] = d["Pl_Ca"] / (d["Pl_Ca"] + d["Pl_Na"] + d["Pl_K"])
    d["Hbl_XFe"] = d["Hbl_Fe"] / (d["Hbl_Fe"] + d["Hbl_Mg"])
    p = d["P_GHPQ90"]
    d["Calib_P_outside"] = np.maximum(0, np.maximum(CALIB_P[0] - p, p - CALIB_P[1]))
    d["Calib_T_outside"] = np.maximum(0, np.maximum(CALIB_T[0] - d["T"], d["T"] - CALIB_T[1]))
    d["Calib_n_violations"] = sum((~d[f].between(lo, hi)).astype(int) for f, lo, hi in CALIB_COMP)
    return d


def metrics(ref, est):
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    e = est - ref
    cov = np.mean((ref - ref.mean()) * (est - est.mean()))
    return dict(N=len(e), Bias=e.mean(), MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e ** 2)),
                CCC=2 * cov / (ref.var() + est.var() + (ref.mean() - est.mean()) ** 2),
                Within_1kbar_pct=100 * np.mean(np.abs(e) <= 1.0))


def cluster_weights(groups, rng):
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    return np.bincount(rng.integers(0, G, G), minlength=G)[inv].astype(float)


def models(seed):
    return {
        "RandomForest": (RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=1),
                         {"min_samples_leaf": [2, 4, 6], "max_features": [0.33, 0.66]}),
        "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, n_jobs=1, verbosity=0),
                    {"max_depth": [2, 3], "min_child_weight": [2, 5]}),
    }


def tune_fit(name, X, y, g, seed):
    est, grid = models(seed)[name]
    gs = GridSearchCV(clone(est), grid, cv=GroupKFold(n_splits=INNER_FOLDS),
                      scoring="neg_mean_squared_error", n_jobs=N_JOBS)
    gs.fit(X, y, groups=g)
    return gs.best_estimator_, gs.best_params_


def conformal_q(abs_res, level):
    """Split-conformal quantile with the finite-sample correction."""
    a = np.sort(np.asarray(abs_res, float))
    n = len(a)
    k = int(np.ceil((n + 1) * level))
    return a[min(k, n) - 1]


def domain_fit(Xd):
    mu, sd = Xd.mean(0), Xd.std(0, ddof=1)
    Z = (Xd - mu) / sd
    cov = LedoitWolf().fit(Z).covariance_
    return mu, sd, np.linalg.inv(cov)


def domain_d2(Xd, mu, sd, inv):
    Z = (Xd - mu) / sd
    return np.einsum("ij,jk,ik->i", Z, inv, Z)


def range_excess(Xd, lo, hi):
    """Largest distance outside the training range, as a fraction of that range."""
    span = hi - lo
    below = np.maximum(0, lo - Xd) / span
    above = np.maximum(0, Xd - hi) / span
    return np.maximum(below, above).max(1)


def domain_status(d2, rex, d2_95, d2_99):
    out = np.where((rex > RANGE_MARGIN) | (d2 > d2_99), "Outside",
                   np.where((rex > 0) | (d2 > d2_95), "Caution", "Inside"))
    return out


# =============================================================================
# 3. LOAD DATA
# =============================================================================
STEP = "Step19_GHPQ90_Correction_Tool"
log = setup_logger(OUT, STEP)
t0 = time.time()
log.info("=" * 78)
log.info("STEP 19 — GHPQ90 CORRECTION TOOL")
log.info("=" * 78)

df = read_s4(S4_FILE)
df["PubKey"] = assign_publication_keys(df["Source"])
bad = df["P_GHPQ90"].notna() & ~df["P_GHPQ90"].between(*PLAUSIBLE_P)
df.loc[bad, "P_GHPQ90"] = np.nan
df = add_features(df)
ok = df["P_GHPQ90"].notna() & df[FEATURES].notna().all(axis=1) & df["P_GBPQ"].notna()
d = df[ok].reset_index(drop=True)
X = d[FEATURES].to_numpy(float)
P90 = d["P_GHPQ90"].to_numpy(float)
Pref = d["P_GBPQ"].to_numpy(float)
e = P90 - Pref
g = d["PubKey"].to_numpy()
log.info("Training rocks: %d | publications: %d", len(d), d["PubKey"].nunique())
log.info("As published: %s", {k: round(v, 3) for k, v in metrics(Pref, P90).items()})

# =============================================================================
# 4. OUT-OF-PUBLICATION PREDICTIONS (same design as Step 16.3)
# =============================================================================
log.info("Nested out-of-publication cross-validation (outer %d x %d, inner %d) ...",
         OUTER_FOLDS, REPEATS, INNER_FOLDS)
oof = {n: np.zeros((REPEATS, len(d))) for n in ("RandomForest", "XGBoost")}
fold_id = np.zeros((REPEATS, len(d)), int)
for rep in range(REPEATS):
    outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
    for f, (tr, te) in enumerate(outer.split(X, e, g)):
        assert not set(g[tr]) & set(g[te]), "publication leakage"
        fold_id[rep, te] = f
        for n in oof:
            est, _ = tune_fit(n, X[tr], e[tr], g[tr], RANDOM_SEED + rep)
            oof[n][rep, te] = est.predict(X[te])
pred_err = (oof["RandomForest"].mean(0) + oof["XGBoost"].mean(0)) / 2
P_ml_oof = P90 - pred_err
m_ml = metrics(Pref, P_ml_oof)
log.info("ML-corrected (out-of-publication): %s", {k: round(v, 3) for k, v in m_ml.items()})
log.info("(Step 16.3 reported MAE 0.52 kbar for the same design)")

# =============================================================================
# 5. PREDICTION INTERVALS (split-conformal) AND THEIR COVERAGE
# =============================================================================
res_ml = P_ml_oof - Pref
abs_res = np.abs(res_ml)
q_ml = {lv: conformal_q(abs_res, lv) for lv in LEVELS}
log.info("ML interval half-widths: %s", {f"{int(lv*100)}%": round(q, 3) for lv, q in q_ml.items()})

# coverage check: interval built from the other folds' errors, scored on the held-out fold
cov_rows = []
for lv in LEVELS:
    hits = []
    for rep in range(REPEATS):
        for f in range(OUTER_FOLDS):
            te = fold_id[rep] == f
            res_rep = np.abs((P90 - (oof["RandomForest"][rep] + oof["XGBoost"][rep]) / 2) - Pref)
            q = conformal_q(res_rep[~te], lv)
            hits.extend(list(res_rep[te] <= q))
    cov_rows.append(dict(Level=f"{int(lv*100)}%", Half_width_kbar=q_ml[lv],
                         Coverage_on_held_out_publications_pct=100 * np.mean(hits)))
coverage = pd.DataFrame(cov_rows)
log.info("Interval coverage on held-out publications:\n%s", coverage.round(3).to_string(index=False))

# =============================================================================
# 6. DOMAIN CHECK
# =============================================================================
Xd = d[DOMAIN_VARS].to_numpy(float)
lo_rng, hi_rng = Xd.min(0), Xd.max(0)
# out-of-publication distances: each publication measured against all the others
d2_lopo = np.zeros(len(d))
rex_lopo = np.zeros(len(d))
for pub in np.unique(g):
    te = g == pub
    mu_, sd_, inv_ = domain_fit(Xd[~te])
    d2_lopo[te] = domain_d2(Xd[te], mu_, sd_, inv_)
    rex_lopo[te] = range_excess(Xd[te], Xd[~te].min(0), Xd[~te].max(0))
d2_95, d2_99 = np.quantile(d2_lopo, 0.95), np.quantile(d2_lopo, 0.99)
mu_all, sd_all, inv_all = domain_fit(Xd)
status_lopo = domain_status(d2_lopo, rex_lopo, d2_95, d2_99)
dom_rows = []
for s in ("Inside", "Caution", "Outside"):
    m = status_lopo == s
    dom_rows.append(dict(Status=s, N=int(m.sum()),
                         MAE_ML_kbar=abs_res[m].mean() if m.any() else np.nan,
                         Within_1kbar_pct=100 * np.mean(abs_res[m] <= 1) if m.any() else np.nan))
domain_tab = pd.DataFrame(dom_rows)
log.info("Mahalanobis D2 thresholds (out-of-publication): 95%% = %.1f, 99%% = %.1f", d2_95, d2_99)
log.info("ML error by domain status (each publication judged against the others):\n%s",
         domain_tab.round(3).to_string(index=False))
rho_d2 = pd.Series(d2_lopo).corr(pd.Series(abs_res), method="spearman")
log.info("Spearman rho between distance and |error|: %.2f", rho_d2)

# =============================================================================
# 7. BY-HAND EQUATION (selected by out-of-publication error)
# =============================================================================
eq_rows = []
eq_oof = {}
for name, cols in EQ_CANDIDATES.items():
    Xe = d[cols].to_numpy(float)
    pr = np.zeros((REPEATS, len(d)))
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(Xe, e, g):
            pr[rep, te] = LinearRegression().fit(Xe[tr], e[tr]).predict(Xe[te])
    pc = P90 - pr.mean(0)
    eq_oof[name] = pc
    mm = metrics(Pref, pc)
    eq_rows.append(dict(Equation=name, Terms=len(cols), **mm))
eq_tab = pd.DataFrame(eq_rows).sort_values("MAE").reset_index(drop=True)
best_mae = eq_tab["MAE"].min()
chosen = eq_tab[eq_tab["MAE"] <= best_mae + EQ_TOLERANCE].sort_values(["Terms", "MAE"]).iloc[0]["Equation"]
eq_cols = EQ_CANDIDATES[chosen]
log.info("Equation candidates (out-of-publication):\n%s",
         eq_tab[["Equation", "Terms", "MAE", "RMSE", "CCC", "Within_1kbar_pct"]].round(3).to_string(index=False))
log.info("Chosen equation: %s", chosen)

Xe = d[eq_cols].to_numpy(float)
lr = LinearRegression().fit(Xe, e)
coef = np.r_[lr.intercept_, lr.coef_]
rng = np.random.default_rng(RANDOM_SEED)
boot = np.empty((N_BOOT, len(coef)))
for b in range(N_BOOT):
    w = cluster_weights(g, rng)
    lb = LinearRegression().fit(Xe, e, sample_weight=w)
    boot[b] = np.r_[lb.intercept_, lb.coef_]
ci = np.percentile(boot, [2.5, 97.5], axis=0)
coef_tab = pd.DataFrame({"Term": ["Intercept"] + eq_cols, "Coefficient": coef,
                         "CI95_low": ci[0], "CI95_high": ci[1]})
res_eq = eq_oof[chosen] - Pref
q_eq = {lv: conformal_q(np.abs(res_eq), lv) for lv in LEVELS}
m_eq = metrics(Pref, eq_oof[chosen])
log.info("Equation coefficients (predicted error, kbar):\n%s", coef_tab.round(4).to_string(index=False))
log.info("Equation interval half-widths: %s", {f"{int(lv*100)}%": round(q, 3) for lv, q in q_eq.items()})

# =============================================================================
# 8. FINAL MODELS ON ALL ROCKS + SAVE
# =============================================================================
final, params = {}, {}
for n in ("RandomForest", "XGBoost"):
    final[n], params[n] = tune_fit(n, X, e, g, RANDOM_SEED)
log.info("Final hyper-parameters: %s", params)

bundle = dict(
    models=final, features=FEATURES, raw_inputs=RAW_INPUTS, domain_vars=DOMAIN_VARS,
    calib=dict(P=CALIB_P, T=CALIB_T, comp=CALIB_COMP),
    interval_halfwidth={f"{int(lv*100)}": float(q) for lv, q in q_ml.items()},
    domain=dict(mu=mu_all, sd=sd_all, inv_cov=inv_all, d2_95=float(d2_95), d2_99=float(d2_99),
                range_lo=lo_rng, range_hi=hi_rng, range_margin=RANGE_MARGIN),
    equation=dict(name=chosen, terms=eq_cols, coef=coef,
                  interval_halfwidth={f"{int(lv*100)}": float(q) for lv, q in q_eq.items()}),
    info=dict(trained_on="Table S4, %d rocks, %d publications" % (len(d), d["PubKey"].nunique()),
              reference="P(GBPQ, Wu et al. 2004), validated against GASP (RMSE 0.44 kbar)",
              temperature="T(GB00, Holdaway 2000)", seed=RANDOM_SEED,
              oof_MAE=float(m_ml["MAE"]), created=time.strftime("%Y-%m-%d")),
)
joblib.dump(bundle, OUT / "GHPQ90_correction_model.joblib")
meta = {k: v for k, v in bundle.items() if k not in ("models", "domain")}
meta["equation"] = dict(meta["equation"], coef=[float(c) for c in coef])
meta["domain"] = dict(d2_95=float(d2_95), d2_99=float(d2_99),
                      range={v: [float(a), float(b)] for v, a, b in zip(DOMAIN_VARS, lo_rng, hi_rng)})
meta["performance_out_of_publication"] = {"as_published": metrics(Pref, P90), "ML": m_ml,
                                          "equation": m_eq}
json.dump(meta, open(OUT / "GHPQ90_tool_metadata.json", "w", encoding="utf-8"), indent=2, default=float)

# in-sample sanity check of the saved bundle
re_b = joblib.load(OUT / "GHPQ90_correction_model.joblib")
p_in = P90 - (re_b["models"]["RandomForest"].predict(X) + re_b["models"]["XGBoost"].predict(X)) / 2
log.info("Saved model reloaded; in-sample MAE %.3f kbar (optimistic, for checking only)",
         np.abs(p_in - Pref).mean())

# =============================================================================
# 9. WORKBOOK + FIGURE
# =============================================================================
perf = pd.DataFrame([dict(Estimate="As published", **metrics(Pref, P90)),
                     dict(Estimate="ML-corrected (RF+XGB)", **m_ml),
                     dict(Estimate=f"Equation-corrected ({chosen})", **m_eq)])
rocks = d[["Source", "Sample", "Rock", "PubKey"] + RAW_INPUTS + ["P_GBPQ"]].copy()
rocks["P_ML_corrected_oof"] = P_ml_oof
rocks["P_equation_corrected_oof"] = eq_oof[chosen]
rocks["Domain_D2_oof"] = d2_lopo
rocks["Domain_status_oof"] = status_lopo
ranges = pd.DataFrame({"Variable": DOMAIN_VARS, "Training_min": lo_rng, "Training_max": hi_rng,
                       "Mean": mu_all, "SD": sd_all})
with pd.ExcelWriter(OUT / f"{STEP}.xlsx") as xw:
    perf.to_excel(xw, sheet_name="Performance", index=False)
    coverage.to_excel(xw, sheet_name="Interval_coverage", index=False)
    domain_tab.to_excel(xw, sheet_name="Domain_check", index=False)
    eq_tab.to_excel(xw, sheet_name="Equation_candidates", index=False)
    coef_tab.to_excel(xw, sheet_name="Equation_coefficients", index=False)
    ranges.to_excel(xw, sheet_name="Training_ranges", index=False)
    rocks.to_excel(xw, sheet_name="Rocks_out_of_publication", index=False)

fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
lim = (2, 16)
q90 = q_ml[0.90]
ax[0].fill_between(lim, [lim[0] - q90, lim[1] - q90], [lim[0] + q90, lim[1] + q90],
                   color="#e67e22", alpha=0.15, label=f"90% interval (±{q90:.2f} kbar)")
ax[0].plot(lim, lim, "k--", lw=1)
ax[0].scatter(Pref, P90, s=22, c="0.65", label=f"As published (MAE {metrics(Pref, P90)['MAE']:.2f})")
ax[0].scatter(Pref, P_ml_oof, s=24, c="#e67e22", ec="k", lw=0.3,
              label=f"ML-corrected (MAE {m_ml['MAE']:.2f})")
ax[0].set(xlim=lim, ylim=lim, xlabel="P GBPQ (kbar)", ylabel="P GHPQ90 (kbar)",
          title="(a) Out-of-publication corrected pressures")
ax[0].legend(loc="upper left", fontsize=9, frameon=False)
cols = {"Inside": "#3b9c5a", "Caution": "#e1a100", "Outside": "#d1495b"}
for s, c in cols.items():
    m = status_lopo == s
    ax[1].scatter(d2_lopo[m], abs_res[m], s=26, c=c, ec="k", lw=0.3, label=f"{s} (n={m.sum()})")
ax[1].axvline(d2_95, color="0.4", ls=":", lw=1); ax[1].axvline(d2_99, color="0.4", ls="--", lw=1)
ax[1].axhline(q90, color="#e67e22", lw=1)
ax[1].set(xlabel="Mahalanobis D² to the other publications", ylabel="|ML-corrected − GBPQ| (kbar)",
          title=f"(b) Domain check (Spearman ρ = {rho_d2:.2f})")
ax[1].legend(fontsize=9, frameon=False)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "Fig1_tool_validation.png", dpi=300)
plt.close(fig)


# =============================================================================
# 10. EXCEL CALCULATOR
# =============================================================================
def build_calculator(path, examples):
    wb = Workbook()
    navy, blue, grey = "152E43", "0848A6", "5A6675"
    thin = Side(style="thin", color="C9D2DC")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    hfill = PatternFill("solid", fgColor="E8EEF5")
    infill = PatternFill("solid", fgColor="FFF8E6")
    outfill = PatternFill("solid", fgColor="EAF5EE")

    # --- constants sheet ------------------------------------------------------
    cs = wb.active
    cs.title = "Model constants"
    cs["A1"] = "Constants used by the Calculator sheet (do not edit)"; cs["A1"].font = Font(bold=True, size=12)
    cs["A3"], cs["B3"] = "Equation", chosen
    cs["A4"], cs["B4"] = "Intercept", float(coef[0])
    for i, (t, c) in enumerate(zip(eq_cols, coef[1:])):
        cs.cell(5 + i, 1, f"coef {t}"); cs.cell(5 + i, 2, float(c))
    r = 5 + len(eq_cols) + 1
    rows_const = {}
    for lab, val in (("Equation 90% half-width (kbar)", q_eq[0.90]),
                     ("ML 90% half-width (kbar)", q_ml[0.90]),
                     ("D2 threshold 95%", d2_95), ("D2 threshold 99%", d2_99),
                     ("Range margin", RANGE_MARGIN)):
        cs.cell(r, 1, lab); cs.cell(r, 2, float(val)); rows_const[lab] = r; r += 1
    r += 1
    cs.cell(r, 1, "Variable").font = Font(bold=True)
    for j, h in enumerate(["Min", "Max", "Mean", "SD"], start=2):
        cs.cell(r, j, h).font = Font(bold=True)
    rng_row0 = r + 1
    for i, v in enumerate(DOMAIN_VARS):
        cs.cell(rng_row0 + i, 1, v)
        for j, val in enumerate([lo_rng[i], hi_rng[i], mu_all[i], sd_all[i]], start=2):
            cs.cell(rng_row0 + i, j, float(val))
    inv_row0 = rng_row0 + len(DOMAIN_VARS) + 2
    cs.cell(inv_row0 - 1, 1, "Inverse covariance of standardised variables (Ledoit-Wolf)").font = Font(bold=True)
    k = len(DOMAIN_VARS)
    for i in range(k):
        for j in range(k):
            cs.cell(inv_row0 + i, 2 + j, float(inv_all[i, j]))
    cs.column_dimensions["A"].width = 34
    inv_ref = (f"'Model constants'!${get_column_letter(2)}${inv_row0}:"
               f"${get_column_letter(1 + k)}${inv_row0 + k - 1}")

    def C(lab):
        return f"'Model constants'!$B${rows_const[lab]}"

    # --- calculator sheet -----------------------------------------------------
    ws = wb.create_sheet("Calculator", 0)
    ws["A1"] = "GHPQ90 correction calculator"
    ws["A1"].font = Font(bold=True, size=15, color=navy)
    ws["A2"] = ("Enter one rock per row in the yellow columns (cations per formula unit, as in Table S4; "
                "T in °C; P GHPQ90 = mean of the Fe and Mg versions at that T). Green columns are calculated.")
    ws["A2"].font = Font(size=9.5, color=grey)
    ws["A3"] = (f"Out-of-publication accuracy against GBPQ: as published MAE {metrics(Pref, P90)['MAE']:.2f} kbar; "
                f"equation {m_eq['MAE']:.2f} kbar; ML {m_ml['MAE']:.2f} kbar (ML column is filled by GHPQ90_correct.py).")
    ws["A3"].font = Font(size=9.5, color=grey)
    HR = 5
    in_cols = ["Sample"] + RAW_INPUTS
    derived = ["XAlm", "XPrp", "XGrs", "XSps", "XAn", "XFe (Hbl)"]
    outs = ["Predicted error (kbar)", "P corrected, equation (kbar)", "90% interval ±",
            "P low", "P high", "Inputs outside training range", "Max range excess",
            "Mahalanobis D²", "Domain status", "P corrected, ML (kbar)", "ML 90% interval ±"]
    headers = [RAW_LABELS.get(c, c) for c in in_cols] + derived + outs
    for j, h in enumerate(headers, start=1):
        c = ws.cell(HR, j, h)
        c.font = Font(bold=True, size=9.5, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor=navy if j <= len(in_cols) else ("0F7C7B" if j <= len(in_cols) + len(derived) else blue))
        c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        c.border = border
    ws.row_dimensions[HR].height = 42
    col = {name: get_column_letter(i + 1) for i, name in enumerate(in_cols)}
    base = len(in_cols)
    dcol = {name: get_column_letter(base + i + 1) for i, name in enumerate(derived)}
    ocol = {name: get_column_letter(base + len(derived) + i + 1) for i, name in enumerate(outs)}
    var_cell = {"Grt_XAlm": dcol["XAlm"], "Grt_XPrp": dcol["XPrp"], "Grt_XGrs": dcol["XGrs"],
                "Grt_XSps": dcol["XSps"], "Pl_XAn": dcol["XAn"], "Hbl_XFe": dcol["XFe (Hbl)"],
                "Hbl_Si": col["Hbl_Si"], "Hbl_Al": col["Hbl_Al"], "Hbl_Ti": col["Hbl_Ti"],
                "Hbl_Mn": col["Hbl_Mn"], "Hbl_Ca": col["Hbl_Ca"], "Hbl_Na": col["Hbl_Na"],
                "Hbl_K": col["Hbl_K"], "T": col["T"], "P_GHPQ90": col["P_GHPQ90"]}
    N_ROWS = 60
    first = HR + 1
    for i in range(N_ROWS):
        r = first + i
        ex = examples[i] if i < len(examples) else None
        for name in in_cols:
            c = ws[f"{col[name]}{r}"]
            if ex is not None:
                c.value = ex[name]
            c.fill = infill; c.border = border
        G = lambda n: f"{col[n]}{r}"
        gs_ = f"({G('Grt_Fe')}+{G('Grt_Mg')}+{G('Grt_Ca')}+{G('Grt_Mn')})"
        blank = f'{col["P_GHPQ90"]}{r}=""'
        f = {
            "XAlm": f"{G('Grt_Fe')}/{gs_}", "XPrp": f"{G('Grt_Mg')}/{gs_}",
            "XGrs": f"{G('Grt_Ca')}/{gs_}", "XSps": f"{G('Grt_Mn')}/{gs_}",
            "XAn": f"{G('Pl_Ca')}/({G('Pl_Ca')}+{G('Pl_Na')}+{G('Pl_K')})",
            "XFe (Hbl)": f"{G('Hbl_Fe')}/({G('Hbl_Fe')}+{G('Hbl_Mg')})",
        }
        for name, fx in f.items():
            c = ws[f"{dcol[name]}{r}"]
            c.value = f'=IF({blank},"",{fx})'; c.number_format = "0.000"; c.border = border
        terms = [f"'Model constants'!$B$4"]
        for k_, t in enumerate(eq_cols):
            terms.append(f"'Model constants'!$B${5 + k_}*{var_cell[t]}{r}")
        pe = "+".join(terms)
        o = ocol
        ws[f"{o['Predicted error (kbar)']}{r}"] = f'=IF({blank},"",{pe})'
        ws[f"{o['P corrected, equation (kbar)']}{r}"] = f'=IF({blank},"",{G("P_GHPQ90")}-{o["Predicted error (kbar)"]}{r})'
        ws[f"{o['90% interval ±']}{r}"] = f'=IF({blank},"",{C("Equation 90% half-width (kbar)")})'
        ws[f"{o['P low']}{r}"] = f'=IF({blank},"",{o["P corrected, equation (kbar)"]}{r}-{o["90% interval ±"]}{r})'
        ws[f"{o['P high']}{r}"] = f'=IF({blank},"",{o["P corrected, equation (kbar)"]}{r}+{o["90% interval ±"]}{r})'
        # range check + Mahalanobis distance on standardised variables
        z_parts, out_parts, ex_parts = [], [], []
        for i_v, v in enumerate(DOMAIN_VARS):
            rr = rng_row0 + i_v
            x = f"{var_cell[v]}{r}"
            mn, mx = f"'Model constants'!$B${rr}", f"'Model constants'!$C${rr}"
            mean, sdv = f"'Model constants'!$D${rr}", f"'Model constants'!$E${rr}"
            z_parts.append(f"({x}-{mean})/{sdv}")
            out_parts.append(f"({x}<{mn})+({x}>{mx})")
            ex_parts.append(f"MAX(0,{mn}-{x},{x}-{mx})/({mx}-{mn})")
        ws[f"{o['Inputs outside training range']}{r}"] = f'=IF({blank},"",{"+".join(out_parts)})'
        ws[f"{o['Max range excess']}{r}"] = f'=IF({blank},"",MAX({",".join(ex_parts)}))'
        # z vector in helper cells far to the right (hidden), then D2 = z * invS * z'
        zc0 = base + len(derived) + len(outs) + 3
        for i_v, zp in enumerate(z_parts):
            ws.cell(r, zc0 + i_v, f'=IF({blank},0,{zp})')
        zr = f"{get_column_letter(zc0)}{r}:{get_column_letter(zc0 + k - 1)}{r}"
        ws[f"{o['Mahalanobis D²']}{r}"] = f'=IF({blank},"",SUMPRODUCT(MMULT({zr},{inv_ref}),{zr}))'
        ws[f"{o['Domain status']}{r}"] = (
            f'=IF({blank},"",IF(OR({o["Max range excess"]}{r}>{C("Range margin")},'
            f'{o["Mahalanobis D²"]}{r}>{C("D2 threshold 99%")}),"Outside",'
            f'IF(OR({o["Inputs outside training range"]}{r}>0,'
            f'{o["Mahalanobis D²"]}{r}>{C("D2 threshold 95%")}),"Caution","Inside")))')
        ws[f"{o['ML 90% interval ±']}{r}"] = f'=IF({blank},"",{C("ML 90% half-width (kbar)")})'
        for name in outs:
            c = ws[f"{o[name]}{r}"]
            c.fill = outfill; c.border = border
            c.number_format = "0.00" if "Inputs" not in name else "0"
        if True:
            for j in range(zc0, zc0 + k):
                ws.column_dimensions[get_column_letter(j)].hidden = True
    st = f"{ocol['Domain status']}{first}:{ocol['Domain status']}{first + N_ROWS - 1}"
    ws.conditional_formatting.add(st, CellIsRule(operator="equal", formula=['"Inside"'],
                                                 fill=PatternFill("solid", fgColor="C8EBD2")))
    ws.conditional_formatting.add(st, CellIsRule(operator="equal", formula=['"Caution"'],
                                                 fill=PatternFill("solid", fgColor="FCE7B2")))
    ws.conditional_formatting.add(st, CellIsRule(operator="equal", formula=['"Outside"'],
                                                 fill=PatternFill("solid", fgColor="F6C9CE")))
    for j in range(1, base + len(derived) + len(outs) + 1):
        ws.column_dimensions[get_column_letter(j)].width = 10.5
    ws.column_dimensions["A"].width = 16
    ws.freeze_panes = ws.cell(first, 2)

    # --- read-me sheet ----------------------------------------------------------
    rm = wb.create_sheet("Read me", 1)
    lines = [
        ("GHPQ90 correction tool — how to use it", True),
        ("", False),
        ("What it does", True),
        ("Corrects the GHPQ90 barometer (Kohn & Spear 1990) for its systematic, chemistry-dependent error, "
         "learned from 88 natural Hbl + Pl + Qtz + Grt rocks (44 publications, Table S4) against the GBPQ "
         "reference (Wu et al. 2004; checked against GASP, RMSE 0.44 kbar).", False),
        ("", False),
        ("Steps", True),
        ("1. Compute P(GHPQ90) with the original Kohn & Spear (1990) calibration (Fe and Mg versions, average) at your T.", False),
        ("2. Enter garnet, plagioclase and hornblende cations (per formula unit, as in Table S4), T and P(GHPQ90) "
         "in the yellow columns of the Calculator sheet.", False),
        ("3. Read the equation-corrected P, its 90% interval and the Domain status.", False),
        ("4. Optional: run  python GHPQ90_correct.py <this file>  to add the ML-corrected P (more accurate).", False),
        ("", False),
        ("Domain status", True),
        ("Inside  — the rock resembles the training rocks: the correction and its interval apply.", False),
        ("Caution — slightly outside the training range or unusual combination: report with care.", False),
        ("Outside — do not use the correction; report the uncorrected GHPQ90 with its published uncertainty.", False),
        ("", False),
        ("Valid for", True),
        ("Medium-grade garnet-bearing Hbl + Pl + Qtz rocks, about 500–800 °C and 4.5–13.5 kbar "
         "(metabasic and metapelitic rocks; calc-silicates indicative only).", False),
        ("", False),
        ("Limits", True),
        ("• 'Corrected' means closer to GBPQ, not necessarily to the true pressure; the reference has ±0.44 kbar uncertainty.", False),
        ("• Trained with T from GB00 (garnet–biotite). With T from another thermometer the interval may be wider.", False),
        ("• Equilibrium between garnet, hornblende and plagioclase rims is assumed.", False),
        ("", False),
        ("Performance (out-of-publication, i.e. on studies the model never saw)", True),
        (f"As published: MAE {metrics(Pref, P90)['MAE']:.2f} kbar, {metrics(Pref, P90)['Within_1kbar_pct']:.0f}% within ±1 kbar", False),
        (f"Equation ({chosen}): MAE {m_eq['MAE']:.2f} kbar, {m_eq['Within_1kbar_pct']:.0f}% within ±1 kbar, "
         f"90% interval ±{q_eq[0.90]:.2f} kbar", False),
        (f"ML (RF + XGBoost): MAE {m_ml['MAE']:.2f} kbar, {m_ml['Within_1kbar_pct']:.0f}% within ±1 kbar, "
         f"90% interval ±{q_ml[0.90]:.2f} kbar", False),
        ("", False),
        ("Example rows 1–3 are rocks from Table S4, so you can check the sheet works.", False),
    ]
    for i, (t, b) in enumerate(lines, start=1):
        c = rm.cell(i, 1, t)
        c.font = Font(bold=b, size=13 if i == 1 else 10.5, color=navy if b else "222222")
        c.alignment = Alignment(wrap_text=True, vertical="top")
    rm.column_dimensions["A"].width = 120
    wb.save(path)
    return first, ocol, col


examples = d.sample(3, random_state=RANDOM_SEED)
ex_rows = [dict(Sample=f"S4 example: {r.Sample}", **{c: float(getattr(r, c)) for c in RAW_INPUTS})
           for r in examples.itertuples()]
CALC = OUT / "GHPQ90_Correction_Calculator.xlsx"
first_row, ocol, icol = build_calculator(CALC, ex_rows)

# expected values for the example rows (to check the Excel formulas)
ex_df = add_features(pd.DataFrame(ex_rows))
ex_pe = coef[0] + ex_df[eq_cols].to_numpy(float) @ coef[1:]
ex_d2 = domain_d2(ex_df[DOMAIN_VARS].to_numpy(float), mu_all, sd_all, inv_all)
check = pd.DataFrame({"Sample": ex_df["Sample"], "P_GHPQ90": ex_df["P_GHPQ90"],
                      "P_equation_expected": ex_df["P_GHPQ90"] - ex_pe, "D2_expected": ex_d2})
check.to_csv(OUT / "calculator_expected_values.csv", index=False)
log.info("Excel calculator written; expected values for the example rows:\n%s", check.round(3).to_string(index=False))
log.info("Done in %.1f min.", (time.time() - t0) / 60)
