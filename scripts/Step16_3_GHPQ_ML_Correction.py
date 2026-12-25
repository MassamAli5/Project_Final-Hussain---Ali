# -*- coding: utf-8 -*-
"""
STEP 16.3 — PART 3: HOW MUCH CAN ML IMPROVE GHPQ89, GHPQ90 AND GHPQ00?
=====================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).

Idea
----
Part 2 showed that a large part of each GHPQ error (P GHPQ - P GBPQ) is
systematic and predictable from mineral chemistry. Here that is used:

    corrected P = P(GHPQ) - predicted error

The predicted error only uses information that is available when the
barometer is applied to a new rock (no GBPQ, no biotite chemistry):
    * garnet Alm, Prp, Grs, Sps; plagioclase An; hornblende Si, Al, Ti,
      Fe/(Fe+Mg), Mn, Ca, Na, K
    * T(GB00)  (the same temperature the fixed-mode GHPQ values use)
    * the GHPQ pressure itself
    * calibration characteristics: distance of the GHPQ P and T(GB00)
      outside the calibration range, number of composition limits violated

Correction ladder (each step adds something; all scored on the same rocks)
    0  Conventional        : the published GHPQ value, no correction
    1  Bias correction     : subtract the mean error of the training rocks
    2  Linear recalibration: error = a + b * P(GHPQ)   (fixes offset + slope)
    3  Ridge (all inputs)  : linear model with all inputs
    4  ML correction       : average of Random Forest and XGBoost (primary)
Steps 1-4 are trained and tested with nested GroupKFold by publication
(outer 5 folds x 3 repeats, inner 4 folds): every corrected value is for a
publication the model never saw.

So the question "does ML do better?" is answered against fair, simpler
alternatives, not only against the uncorrected barometer.

OUTPUT  results/Step16_3_GHPQ_ML_Correction/  (workbook, log, figures)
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

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
STEP16_1_JSON = BASE_DIR / "results" / "Step16_1_Baseline_Validation" / "baseline_uncertainty.json"
OUT = BASE_DIR / "results" / "Step16_3_GHPQ_ML_Correction"
FIG = BASE_DIR / "figures" / OUT.name

RANDOM_SEED = 20261219
N_BOOT = 2000
OUTER_FOLDS, INNER_FOLDS, REPEATS = 5, 4, 3
N_JOBS = -1
PLAUSIBLE_P = (0.0, 25.0)
BAND = 1.0

VERSIONS = {"GHPQ89": "P_GHPQ89", "GHPQ90": "P_GHPQ90", "GHPQ00": "P_GHPQ00"}
COLORS = {"GHPQ89": "#d1495b", "GHPQ90": "#2e86ab", "GHPQ00": "#3b9c5a"}

LADDER = ["Conventional", "Bias correction", "Linear recalibration",
          "Ridge (all inputs)", "ML correction (RF+XGB)"]
LADDER_COLORS = ["#bdc3c7", "#95a5a6", "#7f8c8d", "#5d6d7e", "#e67e22"]

CALIB_PT = {"GHPQ89": (3.5, 14.0, 520.0, 800.0),
            "GHPQ90": (2.5, 13.0, 500.0, 800.0),
            "GHPQ00": (4.0, 13.0, 500.0, 800.0)}
INF = np.inf
CALIB_COMP = {
    "GHPQ89": [("Hbl_Si", 6.1, 6.6), ("Hbl_Ti", 0.0, 0.275), ("Hbl_Fe", 1.7, 2.8),
               ("Hbl_Ca", 1.5, 1.9), ("Hbl_K", 0.0, 0.4), ("Hbl_Al", 2.0, 3.2),
               ("Hbl_Mg", 0.975, 2.7), ("Hbl_Mn", 0.0, 0.05), ("Hbl_Na", 0.35, 0.6),
               ("Hbl_CaNaK", 2.1, 2.75), ("Grt_Mn", 0.0, 0.45), ("Pl_Ca", 0.15, 0.70)],
    "GHPQ90": [("Hbl_Al", 1.9, 3.75), ("Hbl_Ti", 0.0, 0.275), ("Hbl_Ca", 1.5, INF),
               ("Hbl_Na", 0.3, 0.6), ("Hbl_K", 0.0, 0.4), ("Hbl_XFe", 0.4, 0.6),
               ("Grt_Mn", 0.0, 0.45), ("Pl_Ca", 0.15, 0.70)],
    "GHPQ00": [("Hbl_Ti", 0.0, 0.25), ("Hbl_Mn", 0.0, 0.12), ("Hbl_K", 0.0, 0.4)],
}

S4_HEADER_ROW = 1
S4_LABELS = [   # first column with each label is used (cations precede oxides)
    ("Source", "Source"), ("Sample", "Sample"), ("Rock", "Rock"),
    ("T(GB00)", "T_GB00"), ("P(GBPQ)(ave)", "P_GBPQ"),
    ("P(GHPQ89ave)", "P_GHPQ89"), ("P(GHPQ90ave)", "P_GHPQ90"),
    ("P(GHPQ00-Dale-ave)", "P_GHPQ00"),
    ("Fe(Grt)", "Grt_Fe"), ("Mg(Grt)", "Grt_Mg"), ("Ca(Grt)", "Grt_Ca"), ("Mn(Grt)", "Grt_Mn"),
    ("Ca(Pl)", "Pl_Ca"), ("Na(Pl)", "Pl_Na"), ("K(Pl)", "Pl_K"),
    ("Si (Hbl)", "Hbl_Si"), ("Ti (Hbl)", "Hbl_Ti"), ("Al (Hbl)", "Hbl_Al"),
    ("Fe (Hbl)", "Hbl_Fe"), ("Mn (Hbl)", "Hbl_Mn"), ("Mg (Hbl)", "Hbl_Mg"),
    ("Ca (Hbl)", "Hbl_Ca"), ("Na (Hbl)", "Hbl_Na"), ("K (Hbl)", "Hbl_K"),
]
CHEM = ["Grt_XAlm", "Grt_XPrp", "Grt_XGrs", "Grt_XSps", "Pl_XAn",
        "Hbl_Si", "Hbl_Al", "Hbl_Ti", "Hbl_XFe", "Hbl_Mn", "Hbl_Ca", "Hbl_Na", "Hbl_K"]
FEATURES = CHEM + ["T_GB00", "P_version", "Calib_P_outside", "Calib_T_outside",
                   "Calib_n_violations"]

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


def agreement(ref, est):
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    e = est - ref
    cov = np.mean((ref - ref.mean()) * (est - est.mean()))
    slope, icpt = np.polyfit(ref, est, 1)
    return dict(N=len(e), Bias=e.mean(), SD=e.std(ddof=1), MAE=np.abs(e).mean(),
                RMSE=np.sqrt(np.mean(e ** 2)),
                Lin_CCC=2 * cov / (ref.var() + est.var() + (ref.mean() - est.mean()) ** 2),
                OLS_slope=slope, OLS_intercept=icpt,
                Within_1kbar_pct=100 * np.mean(np.abs(e) <= 1.0))


def cluster_weights(groups, rng):
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    return np.bincount(rng.integers(0, G, G), minlength=G)[inv].astype(float)


def boot_abs_errors(groups, abs_err_matrix, seed):
    """Bootstrap MAE of several columns of |error| on the same rows."""
    rng = np.random.default_rng(seed)
    out = np.empty((N_BOOT, abs_err_matrix.shape[1]))
    for b in range(N_BOOT):
        w = cluster_weights(groups, rng)[:, None]
        out[b] = (w * abs_err_matrix).sum(0) / w.sum()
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


def make_models(seed):
    return {
        "Bias correction": (DummyRegressor(strategy="mean"), None),
        "Linear recalibration": (LinearRegression(), None),          # uses P_version only
        "Ridge (all inputs)": (make_pipeline(StandardScaler(), Ridge()),
                               {"ridge__alpha": np.logspace(-2, 3, 11)}),
        "RandomForest": (RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=1),
                         {"min_samples_leaf": [2, 4, 6], "max_features": [0.33, 0.66]}),
        "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, n_jobs=1,
                                 verbosity=0),
                    {"max_depth": [2, 3], "min_child_weight": [2, 5]}),
    }


def fit_predict(name, X_tr, y_tr, g_tr, X_te, seed, p_col):
    est, grid = make_models(seed)[name]
    if name == "Linear recalibration":
        X_tr, X_te = X_tr[:, [p_col]], X_te[:, [p_col]]
    if grid is None:
        return clone(est).fit(X_tr, y_tr).predict(X_te)
    gs = GridSearchCV(clone(est), grid, cv=GroupKFold(n_splits=INNER_FOLDS),
                      scoring="neg_mean_squared_error", n_jobs=N_JOBS)
    gs.fit(X_tr, y_tr, groups=g_tr)
    return gs.best_estimator_.predict(X_te)


def nested_error_predictions(X, e, groups, p_col):
    names = list(make_models(0))
    preds = {n: np.zeros((REPEATS, len(e))) for n in names}
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, e, groups):
            assert not set(groups[tr]) & set(groups[te]), "publication leakage"
            for n in names:
                preds[n][rep, te] = fit_predict(n, X[tr], e[tr], groups[tr], X[te],
                                                RANDOM_SEED + rep, p_col)
    out = {n: p.mean(0) for n, p in preds.items()}
    out["ML correction (RF+XGB)"] = (out["RandomForest"] + out["XGBoost"]) / 2
    return out


def stats_box(ax, text):
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6"))


# =============================================================================
# 3. LOAD DATA
# =============================================================================
STEP = "Step16_3_GHPQ_ML_Correction"
log = setup_logger(OUT, STEP)
t0 = time.time()
log.info("=" * 78)
log.info("STEP 16.3 — PART 3: ML-CORRECTED GHPQ89 / GHPQ90 / GHPQ00 PRESSURES")
log.info("=" * 78)

df = read_s4(S4_FILE)
df["PubKey"] = assign_publication_keys(df["Source"])
gsum = df[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
df["Grt_XAlm"], df["Grt_XPrp"] = df["Grt_Fe"] / gsum, df["Grt_Mg"] / gsum
df["Grt_XGrs"], df["Grt_XSps"] = df["Grt_Ca"] / gsum, df["Grt_Mn"] / gsum
df["Pl_XAn"] = df["Pl_Ca"] / (df["Pl_Ca"] + df["Pl_Na"] + df["Pl_K"])
df["Hbl_XFe"] = df["Hbl_Fe"] / (df["Hbl_Fe"] + df["Hbl_Mg"])
df["Hbl_CaNaK"] = df["Hbl_Ca"] + df["Hbl_Na"] + df["Hbl_K"]
for v, col in VERSIONS.items():
    bad = df[col].notna() & ~df[col].between(*PLAUSIBLE_P)
    df.loc[bad, col] = np.nan
log.info("Rocks: %d | publications: %d", len(df), df["PubKey"].nunique())

try:
    sigma_ref = json.load(open(STEP16_1_JSON, encoding="utf-8"))["GBPQ_vs_GASP_RMSE_S4_window"]
except (OSError, KeyError):
    sigma_ref = 0.444
log.info("GBPQ reference uncertainty (Step 16.1, RMSE vs GASP in S4 window): %.3f kbar", sigma_ref)

y_ref = df["P_GBPQ"].to_numpy(float)
groups_all = df["PubKey"].to_numpy()

# =============================================================================
# 4. CORRECTIONS (out-of-publication) FOR EACH VERSION
# =============================================================================
corrected = {}            # (version, ladder step) -> array over all rocks (NaN if absent)
for v, col in VERSIONS.items():
    t1 = time.time()
    pmin, pmax, tmin, tmax = CALIB_PT[v]
    p_v = df[col]
    df["P_version"] = p_v
    df["Calib_P_outside"] = np.maximum(0, np.maximum(pmin - p_v, p_v - pmax))
    df["Calib_T_outside"] = np.maximum(0, np.maximum(tmin - df["T_GB00"], df["T_GB00"] - tmax))
    df["Calib_n_violations"] = sum((~df[f].between(lo, hi)).astype(int)
                                   for f, lo, hi in CALIB_COMP[v])
    ok = p_v.notna().to_numpy()
    X = df.loc[ok, FEATURES].to_numpy(float)
    e = (p_v[ok] - df.loc[ok, "P_GBPQ"]).to_numpy(float)
    preds = nested_error_predictions(X, e, groups_all[ok], FEATURES.index("P_version"))
    full = np.full(len(df), np.nan)
    full[ok] = p_v[ok]
    corrected[(v, "Conventional")] = full
    for step in LADDER[1:]:
        arr = np.full(len(df), np.nan)
        arr[ok] = p_v[ok].to_numpy() - preds[step]
        corrected[(v, step)] = arr
        df[f"{v}__{step}"] = arr
    log.info("%s corrected (%d rocks) in %.0f s", v, ok.sum(), time.time() - t1)

# =============================================================================
# 5. PERFORMANCE OF EACH LADDER STEP (same rocks within a version)
# =============================================================================
perf, tests = [], []
for k, v in enumerate(VERSIONS):
    ok = np.isfinite(corrected[(v, "Conventional")])
    g = groups_all[ok]
    A = np.column_stack([np.abs(corrected[(v, s)][ok] - y_ref[ok]) for s in LADDER])
    B = boot_abs_errors(g, A, RANDOM_SEED + k)
    for j, s in enumerate(LADDER):
        m = agreement(y_ref[ok], corrected[(v, s)][ok])
        lo, hi = np.percentile(B[:, j], [2.5, 97.5])
        perf.append(dict(Version=v, Method=s, N_publications=len(set(g)), **m,
                         MAE_CI_low=lo, MAE_CI_high=hi,
                         MAE_reduction_vs_conventional_pct=100 * (1 - m["MAE"] / A[:, 0].mean())))
    # paired tests: ML vs conventional, ML vs each simpler correction
    jm = LADDER.index("ML correction (RF+XGB)")
    for j, s in enumerate(LADDER[:-1]):
        d = B[:, jm] - B[:, j]
        obs = A[:, jm].mean() - A[:, j].mean()
        p = 2 * stats.norm.sf(abs(d.mean() / d.std(ddof=1)))
        tests.append(dict(Version=v, Comparison=f"ML correction vs {s}",
                          MAE_ML=A[:, jm].mean(), MAE_other=A[:, j].mean(),
                          MAE_difference=obs, Diff_CI_low=np.percentile(d, 2.5),
                          Diff_CI_high=np.percentile(d, 97.5), p_value=p))
perf = pd.DataFrame(perf)
tests = pd.DataFrame(tests)
tests["p_Holm"] = holm(tests["p_value"])
tests["ML_significantly_better"] = (tests["MAE_difference"] < 0) & (tests["p_Holm"] < 0.05)
log.info("Correction ladder (vs GBPQ):\n%s",
         perf[["Version", "Method", "N", "Bias", "SD", "MAE", "MAE_CI_low", "MAE_CI_high",
               "RMSE", "Lin_CCC", "Within_1kbar_pct"]].round(3).to_string(index=False))
log.info("Paired tests (ML correction minus other; negative = ML better):\n%s",
         tests.round(4).to_string(index=False))

# =============================================================================
# 6. AFTER CORRECTION: WHICH VERSION IS BEST? (common rocks)
# =============================================================================
common = np.all([np.isfinite(corrected[(v, "Conventional")]) for v in VERSIONS], axis=0)
cols, names = [], []
for v in VERSIONS:
    for s in ("Conventional", "ML correction (RF+XGB)"):
        cols.append(np.abs(corrected[(v, s)][common] - y_ref[common]))
        names.append(f"{v} | {s}")
A = np.column_stack(cols)
B = boot_abs_errors(groups_all[common], A, RANDOM_SEED + 99)
ml_idx = [i for i, n in enumerate(names) if "ML" in n]
rank1 = np.bincount(np.array(ml_idx)[B[:, ml_idx].argmin(1)], minlength=len(names)) / N_BOOT
cohort = pd.DataFrame([dict(Method=n, N=int(common.sum()),
                            MAE=A[:, i].mean(), MAE_CI_low=np.percentile(B[:, i], 2.5),
                            MAE_CI_high=np.percentile(B[:, i], 97.5),
                            P_best_after_ML_correction=rank1[i] if i in ml_idx else np.nan)
                       for i, n in enumerate(names)]).sort_values("MAE")
log.info("Common rocks (N=%d):\n%s", common.sum(), cohort.round(3).to_string(index=False))

# =============================================================================
# 7. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
vers = list(VERSIONS)
P = perf.set_index(["Version", "Method"])

# Fig 7 — before / after parity
fig, axes = plt.subplots(2, 3, figsize=(17, 11.5))
lims = (0.0, 20.0)
line = np.array(lims)
for c, v in enumerate(vers):
    for r, s in enumerate(("Conventional", "ML correction (RF+XGB)")):
        ax = axes[r, c]
        est = corrected[(v, s)]
        ok = np.isfinite(est)
        m = P.loc[(v, s)]
        ax.fill_between(line, line - sigma_ref, line + sigma_ref, color="0.85", lw=0,
                        label=f"GBPQ uncertainty (\u00b1{sigma_ref:.2f})")
        ax.scatter(y_ref[ok], est[ok], s=32, alpha=0.85, edgecolor="white", lw=0.5,
                   color=COLORS[v] if r == 0 else "#e67e22")
        ax.plot(line, line, "k--", lw=1.4, label="1:1 line")
        ax.plot(line, line + BAND, ":", color="0.4", lw=1.1, label="\u00b11 kbar")
        ax.plot(line, line - BAND, ":", color="0.4", lw=1.1)
        n_off = int(np.sum(ok & ((est < lims[0]) | (est > lims[1]))))
        ax.set(xlim=lims, ylim=lims, xlabel="GBPQ pressure (kbar)",
               ylabel=f"{v} pressure (kbar)",
               title=f"({'abcdef'[r * 3 + c]}) {v} \u2014 "
                     f"{'conventional' if r == 0 else 'ML-corrected'}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        stats_box(ax, f"N = {int(m['N'])}\nBias = {m['Bias']:+.2f} kbar\nMAE = {m['MAE']:.2f} kbar\n"
                      f"RMSE = {m['RMSE']:.2f} kbar\nCCC = {m['Lin_CCC']:.2f}\n"
                      f"Within \u00b11 kbar = {m['Within_1kbar_pct']:.0f}%"
                      + (f"\n{n_off} off-scale" if n_off else ""))
        if r == 1 and c == 0:
            ax.legend(loc="lower right", fontsize=8.5)
fig.suptitle("Part 3 \u2014 GHPQ pressures before and after ML correction "
             "(out-of-publication predictions, Table S4)", fontsize=15, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig7_before_after_ML_correction.{ext}", dpi=300)
plt.close(fig)

# Fig 8 — correction ladder (MAE with 95 % CI)
fig, ax = plt.subplots(figsize=(13, 6))
w = 0.16
for j, s in enumerate(LADDER):
    d = perf[perf["Method"] == s].set_index("Version").loc[vers]
    x = np.arange(len(vers)) + (j - 2) * w
    ax.bar(x, d["MAE"], w, color=LADDER_COLORS[j], edgecolor="k", lw=0.4, label=s)
    ax.errorbar(x, d["MAE"], yerr=[d["MAE"] - d["MAE_CI_low"], d["MAE_CI_high"] - d["MAE"]],
                fmt="none", ecolor="k", lw=1, capsize=2)
ax.axhline(sigma_ref, color="#c0392b", ls="--", lw=1.3,
           label=f"GBPQ reference uncertainty ({sigma_ref:.2f} kbar)")
ax.set_xticks(range(len(vers)))
ax.set_xticklabels(vers, fontsize=12)
ax.set_ylabel("MAE against GBPQ (kbar), 95 % CI")
ax.set_title("How much does each correction improve the GHPQ barometers?")
ax.legend(fontsize=9, ncol=2)
ax.grid(axis="y", alpha=0.3)
for c, v in enumerate(vers):
    t = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Bias correction")].iloc[0]
    star = "*" if t["ML_significantly_better"] else "n.s."
    ax.text(c + 2 * w, P.loc[(v, LADDER[-1]), "MAE_CI_high"] + 0.15,
            f"vs bias corr.: {star}", ha="center", fontsize=8.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig8_correction_ladder.{ext}", dpi=300)
plt.close(fig)

# Fig 9 — distribution of absolute error before and after
fig, ax = plt.subplots(figsize=(10, 5.5))
data, labels, cols9 = [], [], []
for v in vers:
    for s, colr in (("Conventional", COLORS[v]), ("ML correction (RF+XGB)", "#e67e22")):
        est = corrected[(v, s)]
        ok = np.isfinite(est)
        data.append(np.abs(est[ok] - y_ref[ok]))
        labels.append(f"{v}\n{'conv.' if s == 'Conventional' else 'ML-corr.'}")
        cols9.append(colr)
bp = ax.boxplot(data, patch_artist=True, showfliers=True, widths=0.6)
for patch, colr in zip(bp["boxes"], cols9):
    patch.set_facecolor(colr)
    patch.set_alpha(0.75)
ax.set_xticks(range(1, len(labels) + 1))
ax.set_xticklabels(labels)
ax.axhline(1.0, color="0.3", ls=":", lw=1.2, label="1 kbar")
ax.axhline(sigma_ref, color="#c0392b", ls="--", lw=1.2, label="GBPQ uncertainty")
ax.set_ylabel("|P \u2212 P GBPQ| (kbar)")
ax.set_title("Absolute pressure error per rock, before and after ML correction")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig9_error_distribution_before_after.{ext}", dpi=300)
plt.close(fig)
log.info("Figures saved: %s", FIG)

# =============================================================================
# 8. KEY FINDINGS AND WORKBOOK
# =============================================================================
findings = []
for v in vers:
    c0, c4 = P.loc[(v, "Conventional")], P.loc[(v, LADDER[-1])]
    cb = P.loc[(v, "Bias correction")]
    t_conv = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Conventional")].iloc[0]
    t_bias = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Bias correction")].iloc[0]
    findings.append(
        f"{v}: MAE {c0['MAE']:.2f} -> {c4['MAE']:.2f} kbar after ML correction "
        f"({c4['MAE_reduction_vs_conventional_pct']:.0f}% lower; p_Holm {t_conv['p_Holm']:.3g}); "
        f"rocks within 1 kbar {c0['Within_1kbar_pct']:.0f}% -> {c4['Within_1kbar_pct']:.0f}%. "
        f"A simple bias correction alone gives MAE {cb['MAE']:.2f}; ML adds a further "
        f"{cb['MAE'] - c4['MAE']:.2f} kbar (p_Holm {t_bias['p_Holm']:.3g}).")
best = cohort[cohort["Method"].str.contains("ML")].iloc[0]
findings.append(f"After ML correction the most accurate version on the {int(best['N'])} common rocks "
                f"is {best['Method'].split(' |')[0]} (MAE {best['MAE']:.2f} kbar, probability best "
                f"{best['P_best_after_ML_correction']:.2f}).")
findings.append(f"The GBPQ reference itself carries ~{sigma_ref:.2f} kbar uncertainty (Step 16.1); "
                "MAE values close to this cannot be distinguished from perfect agreement.")
for f in findings:
    log.info("FINDING: %s", f)

readme = pd.DataFrame({"Item": [
    "Question", "Corrected pressure", "Inputs", "Not used", "Ladder", "Validation",
    "Statistics", "Caveats"], "Description": [
    "How much of the GHPQ error vs GBPQ can be removed, and does ML beat simpler corrections?",
    "P(GHPQ) - predicted error; predictions are out-of-publication",
    "Garnet Alm, Prp, Grs, Sps; Pl An; Hbl Si, Al, Ti, Fe/(Fe+Mg), Mn, Ca, Na, K; T(GB00); "
    "the GHPQ pressure; distance outside calibration P (from GHPQ P) and T; no. of composition "
    "limits violated",
    "P(GBPQ) and biotite chemistry (not available when GHPQ is applied to a new rock)",
    "Conventional; bias correction (mean training error); linear recalibration on P(GHPQ); "
    "Ridge (all inputs); ML correction = mean of Random Forest and XGBoost (primary)",
    f"Nested GroupKFold by publication: outer {OUTER_FOLDS} x {REPEATS} repeats, inner {INNER_FOLDS}",
    "Bias, SD, MAE, RMSE, CCC, % within 1 kbar; publication-cluster bootstrap CIs; paired "
    "bootstrap MAE tests with Holm correction",
    "88 rocks / 44 publications. Corrections are learnt against GBPQ in biotite-bearing rocks and "
    "use T(GB00); their use in biotite-free rocks needs an independent temperature and is an "
    "extrapolation."]})
rock_cols = ["PubKey", "Source", "Sample", "Rock", "T_GB00", "P_GBPQ"] + list(VERSIONS.values()) + \
            [c for c in df.columns if "__" in c]
xlsx = OUT / f"{STEP}.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    perf.to_excel(xw, sheet_name="Correction_ladder", index=False)
    tests.to_excel(xw, sheet_name="Paired_tests", index=False)
    cohort.to_excel(xw, sheet_name="Best_after_correction", index=False)
    df[rock_cols].to_excel(xw, sheet_name="Rock_level_corrected_P", index=False)
log.info("Workbook saved: %s", xlsx)
log.info("STEP 16.3 COMPLETED in %.0f s", time.time() - t0)
