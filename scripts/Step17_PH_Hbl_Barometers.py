# -*- coding: utf-8 -*-
"""
STEP 17 — PLAGIOCLASE–HORNBLENDE (PH) AND HORNBLENDE (Hbl) BAROMETERS vs GBPQ
============================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).

Same four-part framework as Step 16 (GHPQ), applied to the barometers in
Table S4 that are computed at T(GB00):

    Hbl-Pl07 : Bhadra & Bhattacharya (2007) Am. Mineral. 92: 491-502   (average)
    Hbl-Pl15 : Molina et al. (2015) Lithos 232: 286-305
    Hbl97    : Gerya et al. (1997) Petrology 5: 503-533  (amphibole only)

Reference: P(GBPQ) average (validated against GASP in Step 16.1).

PART 1  Accuracy and precision against GBPQ (bias, SD, MAE, RMSE, CCC, % within
        1 kbar), with publication-cluster bootstrap CIs; inside vs outside the
        published calibration limits.
PART 2  ML explains the error (P - P GBPQ): Random Forest + XGBoost ensemble,
        nested GroupKFold by publication; skill vs a constant-bias model;
        error budget; SHAP.
PART 3  ML-corrected pressure = P - predicted error, compared with a correction
        ladder (bias, linear recalibration, Ridge, ML) on the same rocks.
PART 4  Applicability rules: shallow decision tree for "within 1 kbar of GBPQ",
        tested out-of-publication and compared with the published limits.

ML inputs: only what these barometers need in the field — plagioclase An and
hornblende Si, Al, Ti, Fe/(Fe+Mg), Mn, Ca, Na, K, T(GB00), the barometer's own
pressure and calibration-domain measures. NO garnet (these barometers are meant
for garnet-free rocks), NO biotite, NO P(GBPQ).

OUTPUT  results/Step17_PH_Hbl_Barometers/  (workbook, log, figures)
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
import shap
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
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
OUT = BASE_DIR / "results" / "Step17_PH_Hbl_Barometers"
FIG = BASE_DIR / "figures" / OUT.name
SIGMA_REF = 0.444        # GBPQ vs GASP RMSE in the S4 P-T window (Step 16.1)

RANDOM_SEED = 20261219
N_BOOT = 2000
OUTER_FOLDS, INNER_FOLDS, REPEATS = 5, 4, 3
N_JOBS = -1
PLAUSIBLE_P = (0.0, 25.0)
BAND = 1.0               # kbar; "reliable" = |P - P GBPQ| <= BAND

VERSIONS = {"Hbl-Pl07": "P_HP07", "Hbl-Pl15": "P_HP15", "Hbl97": "P_Hbl97"}
COLORS = {"Hbl-Pl07": "#8e44ad", "Hbl-Pl15": "#d35400", "Hbl97": "#16a085"}
LADDER = ["Conventional", "Mean-pressure guess", "Bias correction", "Linear recalibration",
          "Ridge (all inputs)", "ML correction (RF+XGB)"]
LADDER_COLORS = ["#bdc3c7", "#f1c40f", "#95a5a6", "#7f8c8d", "#5d6d7e", "#e67e22"]

# Published calibration domains: (Pmin, Pmax, Tmin, Tmax); None = not stated
# Hbl-Pl07: experimental data 1-15 kbar, 650-950 C (Bhadra & Bhattacharya 2007)
# Hbl-Pl15: 92 experimental pairs, 650-1050 C; P range not checked (VERIFY)
# Hbl97   : natural calibration; P-T range not checked (VERIFY)
CALIB_PT = {"Hbl-Pl07": (1.0, 15.0, 650.0, 950.0),
            "Hbl-Pl15": (None, None, 650.0, 1050.0),
            "Hbl97": (None, None, None, None)}
INF = np.inf
CALIB_COMP = {   # cations: Hbl per 23 O, Pl per 8 O
    "Hbl-Pl07": [],                                            # none stated (VERIFY)
    "Hbl-Pl15": [("Hbl_Ti", 0.02, INF), ("Hbl_Al", 0.05, INF)],  # Molina et al. 2015
    "Hbl97": [("Pl_XAn", 0.10, INF), ("Hbl_Ca", 1.5, INF)],      # calcic amphibole, An >= 10
}
PUBLISHED_ERROR = {"Hbl-Pl07": "1 sigma ~0.8-2.0 kbar", "Hbl-Pl15": "1 sigma ~1.5-2.3 kbar",
                   "Hbl97": "+/-1.2 kbar"}

S4_HEADER_ROW = 1
S4_LABELS = [   # first column with each label is used (fixed mode at T GB00)
    ("Source", "Source"), ("Sample", "Sample"), ("Rock", "Rock"),
    ("T(GB00)", "T_GB00"), ("P(GBPQ)(ave)", "P_GBPQ"),
    ("P (Hbl-Pl-2007-ave)", "P_HP07"), ("P (Hbl-Pl-2015)", "P_HP15"), ("P (Hbl97)", "P_Hbl97"),
    ("Ca(Pl)", "Pl_Ca"), ("Na(Pl)", "Pl_Na"), ("K(Pl)", "Pl_K"),
    ("Si (Hbl)", "Hbl_Si"), ("Ti (Hbl)", "Hbl_Ti"), ("Al (Hbl)", "Hbl_Al"),
    ("Fe (Hbl)", "Hbl_Fe"), ("Mn (Hbl)", "Hbl_Mn"), ("Mg (Hbl)", "Hbl_Mg"),
    ("Ca (Hbl)", "Hbl_Ca"), ("Na (Hbl)", "Hbl_Na"), ("K (Hbl)", "Hbl_K"),
]
NAMES = {"Pl_XAn": "An(Pl)", "Hbl_Si": "Si(Hbl)", "Hbl_Al": "Al(Hbl)", "Hbl_Ti": "Ti(Hbl)",
         "Hbl_XFe": "Fe/(Fe+Mg)(Hbl)", "Hbl_Mn": "Mn(Hbl)", "Hbl_Ca": "Ca(Hbl)",
         "Hbl_Na": "Na(Hbl)", "Hbl_K": "K(Hbl)", "T_GB00": "T(GB00)", "P_version": "P(barometer)",
         "Calib_P_outside": "P outside calib.", "Calib_T_outside": "T outside calib.",
         "Calib_n_violations": "No. comp. limits violated"}
FEATURES = list(NAMES)
GROUP = {**{f: "Plagioclase" for f in ["Pl_XAn"]},
         **{f: "Hornblende" for f in FEATURES if f.startswith("Hbl")},
         "T_GB00": "P-T", "P_version": "P-T",
         **{f: "Calibration" for f in FEATURES if f.startswith("Calib")}}
GROUP_COLORS = {"Plagioclase": "#3498db", "Hornblende": "#27ae60", "P-T": "#e74c3c",
                "Calibration": "#7f8c8d"}
RULE_FEATURES = FEATURES[:11]        # chemistry + T + own P, for readable rules
TREE_GRID = {"max_depth": [1, 2, 3], "min_samples_leaf": [6, 10, 15]}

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
    return dict(N=len(e), Pearson_r=np.corrcoef(ref, est)[0, 1], Bias=e.mean(),
                SD=e.std(ddof=1), MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e ** 2)),
                Lin_CCC=2 * cov / (ref.var() + est.var() + (ref.mean() - est.mean()) ** 2),
                OLS_slope=slope, OLS_intercept=icpt,
                Within_1kbar_pct=100 * np.mean(np.abs(e) <= BAND))


def cluster_weights(groups, rng):
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    return np.bincount(rng.integers(0, G, G), minlength=G)[inv].astype(float)


def boot_cols(groups, M, seed, fn=lambda w, M: (w * M).sum(0) / w.sum()):
    rng = np.random.default_rng(seed)
    out = np.empty((N_BOOT, M.shape[1]))
    for b in range(N_BOOT):
        w = cluster_weights(groups, rng)[:, None]
        out[b] = fn(w, M)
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
        "Linear recalibration": (LinearRegression(), None),          # own P only
        "Ridge (all inputs)": (make_pipeline(StandardScaler(), Ridge()),
                               {"ridge__alpha": np.logspace(-2, 3, 11)}),
        "RandomForest": (RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=1),
                         {"min_samples_leaf": [2, 4, 6], "max_features": [0.33, 0.66]}),
        "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, n_jobs=1,
                                 verbosity=0),
                    {"max_depth": [2, 3], "min_child_weight": [2, 5]}),
    }


def fit_model(name, X, y, g, seed, p_col):
    est, grid = make_models(seed)[name]
    if name == "Linear recalibration":
        X = X[:, [p_col]]
    if grid is None:
        return clone(est).fit(X, y)
    gs = GridSearchCV(clone(est), grid, cv=GroupKFold(n_splits=INNER_FOLDS),
                      scoring="neg_mean_squared_error", n_jobs=N_JOBS)
    gs.fit(X, y, groups=g)
    return gs.best_estimator_


def nested_error_predictions(X, e, groups, p_col):
    names = list(make_models(0))
    preds = {n: np.zeros((REPEATS, len(e))) for n in names}
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, e, groups):
            assert not set(groups[tr]) & set(groups[te]), "publication leakage"
            for n in names:
                m = fit_model(n, X[tr], e[tr], groups[tr], RANDOM_SEED + rep, p_col)
                Xte = X[te][:, [p_col]] if n == "Linear recalibration" else X[te]
                preds[n][rep, te] = m.predict(Xte)
    # reference: ignore the barometer, give every rock the mean GBPQ pressure of the
    # training publications (P_GBPQ = P_version - error)
    guess = np.zeros((REPEATS, len(e)))
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, e, groups):
            guess[rep, te] = X[te, p_col] - np.mean(X[tr, p_col] - e[tr])
    out = {n: p.mean(0) for n, p in preds.items()}
    out["Mean-pressure guess"] = guess.mean(0)
    out["ML correction (RF+XGB)"] = (out["RandomForest"] + out["XGBoost"]) / 2
    return out


def tuned_tree(X, y, g, seed, n_splits):
    gs = GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=seed),
                      TREE_GRID, cv=GroupKFold(n_splits=n_splits), scoring="roc_auc")
    gs.fit(X, y, groups=g)
    return gs.best_estimator_, gs.best_params_


def leaf_rules(tree, names, X, y, abs_err):
    t = tree.tree_
    rows = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            idx = tree.apply(X) == node
            rows.append(dict(Rule=" AND ".join(conds) if conds else "all rocks",
                             N=int(idx.sum()), Pct_reliable_in_sample=100 * y[idx].mean(),
                             MAE_kbar=abs_err[idx].mean(),
                             Predicted=("RELIABLE" if t.value[node][0][1] > t.value[node][0][0]
                                        else "NOT reliable")))
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {thr:.3g}"])
        walk(t.children_right[node], conds + [f"{f} > {thr:.3g}"])

    walk(0, [])
    return pd.DataFrame(rows)


def stats_box(ax, text, loc="upper left"):
    x, va = (0.03, "top") if loc == "upper left" else (0.03, "bottom")
    y = 0.97 if va == "top" else 0.03
    ax.text(x, y, text, transform=ax.transAxes, va=va, fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6"))


def save(fig, name, pdf=True):
    fig.savefig(FIG / f"{name}.png", dpi=300)
    if pdf:
        fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


# =============================================================================
# 3. LOAD DATA AND CALIBRATION-DOMAIN MEASURES
# =============================================================================
STEP = "Step17_PH_Hbl_Barometers"
log = setup_logger(OUT, STEP)
t0 = time.time()
log.info("=" * 78)
log.info("STEP 17 — Hbl-Pl07, Hbl-Pl15 AND Hbl97 BAROMETERS AGAINST GBPQ (PARTS 1-4)")
log.info("=" * 78)

df = read_s4(S4_FILE)
df["PubKey"] = assign_publication_keys(df["Source"])
df["Pl_XAn"] = df["Pl_Ca"] / (df["Pl_Ca"] + df["Pl_Na"] + df["Pl_K"])
df["Hbl_XFe"] = df["Hbl_Fe"] / (df["Hbl_Fe"] + df["Hbl_Mg"])
failed = []
for v, col in VERSIONS.items():
    bad = df[col].notna() & ~df[col].between(*PLAUSIBLE_P)
    for i in df.index[bad]:
        failed.append(dict(Version=v, Sample=df.at[i, "Sample"], Source=df.at[i, "Source"],
                           P_kbar=df.at[i, col], Reason=f"outside {PLAUSIBLE_P} kbar"))
    df.loc[bad, col] = np.nan
failed = pd.DataFrame(failed)
y_ref = df["P_GBPQ"].to_numpy(float)
groups_all = df["PubKey"].to_numpy()
log.info("Rocks: %d | publications: %d | implausible outputs removed: %d",
         len(df), df["PubKey"].nunique(), len(failed))


def calib_features(v):
    pmin, pmax, tmin, tmax = CALIB_PT[v]
    p, t = df[VERSIONS[v]], df["T_GB00"]
    cp = np.maximum(0, np.maximum(pmin - p, p - pmax)) if pmin is not None else 0 * p
    ct = np.maximum(0, np.maximum(tmin - t, t - tmax)) if tmin is not None else 0 * t
    nv = sum((~df[f].between(lo, hi)).astype(int) for f, lo, hi in CALIB_COMP[v]) \
        if CALIB_COMP[v] else 0 * p
    return cp.fillna(0), ct.fillna(0), nv


def inside_published(v):
    """Inside published P (tested with P GBPQ), T (T GB00) and composition limits."""
    pmin, pmax, tmin, tmax = CALIB_PT[v]
    m = np.ones(len(df), bool)
    if pmin is not None:
        m &= df["P_GBPQ"].between(pmin, pmax).to_numpy()
    if tmin is not None:
        m &= df["T_GB00"].between(tmin, tmax).to_numpy()
    for f, lo, hi in CALIB_COMP[v]:
        m &= df[f].between(lo, hi).to_numpy()
    return m


# =============================================================================
# 4. PART 1 — ACCURACY AND PRECISION
# =============================================================================
p1, p1_domain = [], []
for k, (v, col) in enumerate(VERSIONS.items()):
    ok = df[col].notna().to_numpy()
    est, ref, g = df.loc[ok, col].to_numpy(float), y_ref[ok], groups_all[ok]
    m = agreement(ref, est)
    e = est - ref
    M = np.column_stack([e, np.abs(e), e ** 2])
    B = boot_cols(g, M, RANDOM_SEED + k)
    p1.append(dict(Version=v, N_publications=len(set(g)), **m,
                   Bias_CI_low=np.percentile(B[:, 0], 2.5), Bias_CI_high=np.percentile(B[:, 0], 97.5),
                   MAE_CI_low=np.percentile(B[:, 1], 2.5), MAE_CI_high=np.percentile(B[:, 1], 97.5),
                   RMSE_CI_low=np.sqrt(np.percentile(B[:, 2], 2.5)),
                   RMSE_CI_high=np.sqrt(np.percentile(B[:, 2], 97.5)),
                   LoA_low=m["Bias"] - 1.96 * m["SD"], LoA_high=m["Bias"] + 1.96 * m["SD"],
                   Published_uncertainty=PUBLISHED_ERROR[v]))
    inside = inside_published(v)[ok]
    for lab, mask in (("Inside published limits", inside), ("Outside published limits", ~inside)):
        if mask.sum() >= 3:
            mm = agreement(ref[mask], est[mask])
            p1_domain.append(dict(Version=v, Domain=lab, N=int(mask.sum()), Bias=mm["Bias"],
                                  MAE=mm["MAE"], RMSE=mm["RMSE"],
                                  Within_1kbar_pct=mm["Within_1kbar_pct"]))
        else:
            p1_domain.append(dict(Version=v, Domain=lab, N=int(mask.sum())))
p1 = pd.DataFrame(p1)
p1_domain = pd.DataFrame(p1_domain)
log.info("PART 1 — accuracy/precision vs GBPQ:\n%s",
         p1[["Version", "N", "Pearson_r", "Bias", "Bias_CI_low", "Bias_CI_high", "SD", "MAE",
             "MAE_CI_low", "MAE_CI_high", "RMSE", "Lin_CCC", "OLS_slope",
             "Within_1kbar_pct"]].round(3).to_string(index=False))
log.info("PART 1 — inside vs outside published limits:\n%s", p1_domain.round(3).to_string(index=False))

# =============================================================================
# 5. PARTS 2 + 3 — ML ERROR MODEL, SHAP AND CORRECTION
# =============================================================================
corrected, skill_rows, budget_rows, shap_rows, shap_store = {}, [], [], [], {}
p_col = FEATURES.index("P_version")
for k, (v, col) in enumerate(VERSIONS.items()):
    t1 = time.time()
    df["P_version"] = df[col]
    df["Calib_P_outside"], df["Calib_T_outside"], df["Calib_n_violations"] = calib_features(v)
    ok = df[col].notna().to_numpy()
    X = df.loc[ok, FEATURES].to_numpy(float)
    e = (df.loc[ok, col] - df.loc[ok, "P_GBPQ"]).to_numpy(float)
    g = groups_all[ok]
    preds = nested_error_predictions(X, e, g, p_col)

    full = np.full(len(df), np.nan)
    full[ok] = df.loc[ok, col]
    corrected[(v, "Conventional")] = full
    for s in LADDER[1:]:
        arr = np.full(len(df), np.nan)
        arr[ok] = df.loc[ok, col].to_numpy() - preds[s]
        corrected[(v, s)] = arr
        df[f"{v}__{s}"] = arr
    df[f"{v}__Error"] = np.where(ok, full - y_ref, np.nan)
    df[f"{v}__ML_predicted_error"] = np.nan
    df.loc[ok, f"{v}__ML_predicted_error"] = preds["ML correction (RF+XGB)"]

    # skill vs constant-bias model (all models), cluster bootstrap CI
    null_r2 = (e - preds["Bias correction"]) ** 2
    for name in ["Linear recalibration", "Ridge (all inputs)", "RandomForest", "XGBoost",
                 "ML correction (RF+XGB)"]:
        r2 = (e - preds[name]) ** 2
        B = boot_cols(g, np.column_stack([r2, null_r2]), RANDOM_SEED + 10 * k,
                      fn=lambda w, M: (w * M).sum(0))
        sk = 1 - B[:, 0] / B[:, 1]
        skill_rows.append(dict(Version=v, Model=name, Skill=1 - r2.sum() / null_r2.sum(),
                               Skill_CI_low=np.percentile(sk, 2.5),
                               Skill_CI_high=np.percentile(sk, 97.5),
                               Spearman_pred_vs_error=stats.spearmanr(preds[name], e)[0]))
    mse = np.mean(e ** 2)
    unexpl = np.mean((e - preds["ML correction (RF+XGB)"]) ** 2)
    budget_rows.append(dict(Version=v, MSE_total=mse, Bias_sq_pct=100 * e.mean() ** 2 / mse,
                            ML_explained_pct=100 * (1 - e.mean() ** 2 / mse - unexpl / mse),
                            Unexplained_pct=100 * unexpl / mse))

    # final models on all rocks -> SHAP (mean of RF and XGB)
    rf = fit_model("RandomForest", X, e, g, RANDOM_SEED, p_col)
    xg = fit_model("XGBoost", X, e, g, RANDOM_SEED, p_col)
    sv_rf = shap.TreeExplainer(rf).shap_values(X)
    sv_xg = shap.TreeExplainer(xg).shap_values(X)
    sv = (sv_rf + sv_xg) / 2
    shap_store[v] = shap.Explanation(values=sv, data=X, feature_names=[NAMES[f] for f in FEATURES])
    imp_rf, imp_xg = np.abs(sv_rf).mean(0), np.abs(sv_xg).mean(0)
    rho_rx = stats.spearmanr(imp_rf, imp_xg)[0]
    imp = np.abs(sv).mean(0)
    for j, f in enumerate(FEATURES):
        direction = (stats.spearmanr(X[:, j], sv[:, j])[0]
                     if np.ptp(X[:, j]) > 0 and np.ptp(sv[:, j]) > 0 else np.nan)
        shap_rows.append(dict(Version=v, Feature=NAMES[f], Group=GROUP[f], Mean_abs_SHAP=imp[j],
                              Share_pct=100 * imp[j] / imp.sum(),
                              Direction=("higher value -> P reads higher" if direction > 0.2 else
                                         "higher value -> P reads lower" if direction < -0.2 else
                                         "mixed / weak"),
                              Spearman_value_vs_SHAP=direction, RF_XGB_importance_rho=rho_rx))
    log.info("%s: ML error model + correction done (%d rocks) in %.0f s", v, ok.sum(),
             time.time() - t1)

skill = pd.DataFrame(skill_rows)
budget = pd.DataFrame(budget_rows)
shap_df = pd.DataFrame(shap_rows).sort_values(["Version", "Mean_abs_SHAP"], ascending=[True, False])
shap_group = shap_df.groupby(["Version", "Group"], as_index=False)["Share_pct"].sum()
log.info("PART 2 — ML skill (1 - MSE/MSE constant bias):\n%s", skill.round(3).to_string(index=False))
log.info("PART 2 — error budget:\n%s", budget.round(1).to_string(index=False))
for v in VERSIONS:
    log.info("PART 2 — top SHAP controls %s:\n%s", v,
             shap_df[shap_df["Version"] == v].head(5)[["Feature", "Share_pct", "Direction"]]
             .round(1).to_string(index=False))

# Part 3 — performance of each correction and paired tests
perf, tests = [], []
for k, v in enumerate(VERSIONS):
    ok = np.isfinite(corrected[(v, "Conventional")])
    g = groups_all[ok]
    A = np.column_stack([np.abs(corrected[(v, s)][ok] - y_ref[ok]) for s in LADDER])
    B = boot_cols(g, A, RANDOM_SEED + 20 + k)
    for j, s in enumerate(LADDER):
        m = agreement(y_ref[ok], corrected[(v, s)][ok])
        perf.append(dict(Version=v, Method=s, **m, MAE_CI_low=np.percentile(B[:, j], 2.5),
                         MAE_CI_high=np.percentile(B[:, j], 97.5),
                         MAE_reduction_vs_conventional_pct=100 * (1 - m["MAE"] / A[:, 0].mean())))
    jm = len(LADDER) - 1
    for j, s in enumerate(LADDER[:-1]):
        d = B[:, jm] - B[:, j]
        tests.append(dict(Version=v, Comparison=f"ML correction vs {s}", MAE_ML=A[:, jm].mean(),
                          MAE_other=A[:, j].mean(), MAE_difference=A[:, jm].mean() - A[:, j].mean(),
                          Diff_CI_low=np.percentile(d, 2.5), Diff_CI_high=np.percentile(d, 97.5),
                          p_value=2 * stats.norm.sf(abs(d.mean() / d.std(ddof=1)))))
perf = pd.DataFrame(perf)
tests = pd.DataFrame(tests)
tests["p_Holm"] = holm(tests["p_value"])
tests["ML_significantly_better"] = (tests["MAE_difference"] < 0) & (tests["p_Holm"] < 0.05)
log.info("PART 3 — correction ladder:\n%s",
         perf[["Version", "Method", "N", "Bias", "SD", "MAE", "MAE_CI_low", "MAE_CI_high", "RMSE",
               "Lin_CCC", "Within_1kbar_pct"]].round(3).to_string(index=False))
log.info("PART 3 — paired tests (negative = ML better):\n%s", tests.round(4).to_string(index=False))

# =============================================================================
# 6. PART 4 — APPLICABILITY RULES
# =============================================================================
rule_names = [NAMES[f] for f in RULE_FEATURES]
cv_rows, dom_rows, all_rules, trees, oof_cls = [], [], [], {}, {}
for k, (v, col) in enumerate(VERSIONS.items()):
    df["P_version"] = df[col]
    ok = df[col].notna().to_numpy()
    X = df.loc[ok, RULE_FEATURES].to_numpy(float)
    abs_err = np.abs(df.loc[ok, col].to_numpy(float) - y_ref[ok])
    y = (abs_err <= BAND).astype(int)
    g = groups_all[ok]
    if y.min() == y.max():
        log.info("%s: all rocks in one class — no rules", v)
        continue
    prob = np.zeros((REPEATS, len(y)))
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, y, g):
            assert not set(g[tr]) & set(g[te]), "publication leakage"
            tree, _ = tuned_tree(X[tr], y[tr], g[tr], RANDOM_SEED + rep, INNER_FOLDS)
            prob[rep, te] = tree.predict_proba(X[te])[:, 1] if tree.n_classes_ == 2 else y[tr].mean()
    prob = prob.mean(0)
    pred = (prob >= 0.5).astype(int)
    rng = np.random.default_rng(RANDOM_SEED + 30 + k)
    boot = []
    for _ in range(N_BOOT):
        w = cluster_weights(g, rng)
        if len(set(y[w > 0])) == 2:
            boot.append(roc_auc_score(y, prob, sample_weight=w))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    auc = roc_auc_score(y, prob)
    cv_rows.append(dict(Version=v, N=len(y), Pct_reliable=100 * y.mean(), AUC=auc, AUC_CI_low=lo,
                        AUC_CI_high=hi, Balanced_accuracy=balanced_accuracy_score(y, pred),
                        Better_than_chance=bool(lo > 0.5)))
    inside = inside_published(v)[ok]
    for lab, mask in (("All rocks", np.ones(len(y), bool)),
                      ("Inside published limits", inside),
                      ("ML: predicted reliable", pred == 1),
                      ("ML: predicted NOT reliable", pred == 0)):
        dom_rows.append(dict(Version=v, Domain=lab, N=int(mask.sum()),
                             Pct_within=100 * np.mean(abs_err[mask] <= BAND) if mask.any() else np.nan,
                             MAE=abs_err[mask].mean() if mask.any() else np.nan))
    tree, p = tuned_tree(X, y, g, RANDOM_SEED, OUTER_FOLDS)
    trees[v] = tree
    oof_cls[v] = (ok, abs_err, y)
    r = leaf_rules(tree, rule_names, X, y, abs_err)
    r.insert(0, "Version", v)
    r["Tree_depth"], r["Min_leaf"] = p["max_depth"], p["min_samples_leaf"]
    all_rules.append(r)
cv4 = pd.DataFrame(cv_rows)
dom4 = pd.DataFrame(dom_rows)
rules = pd.concat(all_rules, ignore_index=True) if all_rules else pd.DataFrame()
log.info("PART 4 — rule quality (out-of-publication):\n%s", cv4.round(3).to_string(index=False))
log.info("PART 4 — published limits vs ML domain:\n%s", dom4.round(2).to_string(index=False))
log.info("PART 4 — rules (final trees; leaf percentages are in-sample):\n%s", rules.round(2).to_string(index=False))

# =============================================================================
# 7. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
vers = list(VERSIONS)
P1 = p1.set_index("Version")
lims = (0.0, 20.0)
line = np.array(lims)

# Fig 1 — Part 1: parity (top) and Bland-Altman (bottom)
fig, axes = plt.subplots(2, 3, figsize=(17, 11.5))
for c, v in enumerate(vers):
    ok = df[VERSIONS[v]].notna().to_numpy()
    ref, est = y_ref[ok], df.loc[ok, VERSIONS[v]].to_numpy(float)
    m = P1.loc[v]
    ax = axes[0, c]
    ax.fill_between(line, line - SIGMA_REF, line + SIGMA_REF, color="0.85", lw=0)
    ax.scatter(ref, est, s=32, color=COLORS[v], edgecolor="white", lw=0.5, alpha=0.9)
    ax.plot(line, line, "k--", lw=1.4)
    ax.plot(line, line + BAND, ":", color="0.4")
    ax.plot(line, line - BAND, ":", color="0.4")
    ax.set(xlim=lims, ylim=lims, xlabel="GBPQ pressure (kbar)", ylabel=f"{v} pressure (kbar)",
           title=f"({'abc'[c]}) {v} vs GBPQ")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    stats_box(ax, f"N = {int(m['N'])}\nr = {m['Pearson_r']:.2f}\nBias = {m['Bias']:+.2f} kbar\n"
                  f"MAE = {m['MAE']:.2f} kbar\nRMSE = {m['RMSE']:.2f} kbar\nCCC = {m['Lin_CCC']:.2f}\n"
                  f"Within \u00b11 kbar = {m['Within_1kbar_pct']:.0f}%")
    ax = axes[1, c]
    mean, diff = (ref + est) / 2, est - ref
    ax.scatter(mean, diff, s=32, color=COLORS[v], edgecolor="white", lw=0.5, alpha=0.9)
    ax.axhline(0, color="k", lw=1)
    ax.axhline(m["Bias"], color=COLORS[v], lw=1.8, label=f"bias {m['Bias']:+.2f}")
    for L in (m["LoA_low"], m["LoA_high"]):
        ax.axhline(L, color=COLORS[v], ls="--", lw=1.2)
    ax.text(0.98, 0.04, f"95% limits: {m['LoA_low']:+.2f} / {m['LoA_high']:+.2f} kbar",
            transform=ax.transAxes, ha="right", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7"))
    ax.set(xlabel="Mean of the two pressures (kbar)", ylabel=f"{v} \u2212 GBPQ (kbar)",
           title=f"({'def'[c]}) Bland\u2013Altman: {v}")
    ax.grid(alpha=0.25)
fig.suptitle("Part 1 \u2014 Accuracy and precision of the Hbl-Pl and Hbl barometers against GBPQ "
             "(Table S4, at T GB00)", fontsize=15, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
save(fig, "Fig1_accuracy_precision")

# Fig 2 — Part 2: skill + error budget + SHAP importance
fig, axes = plt.subplots(1, 4, figsize=(24, 6.5), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
ax = axes[0]
S = skill[skill["Model"] == "ML correction (RF+XGB)"].set_index("Version").loc[vers]
Bd = budget.set_index("Version").loc[vers]
x = np.arange(len(vers))
bottom = np.zeros(len(vers))
for colname, lab, colr in (("Bias_sq_pct", "Constant bias", "#95a5a6"),
                           ("ML_explained_pct", "Explained by ML (chemistry, T)", "#e67e22"),
                           ("Unexplained_pct", "Unexplained (random)", "#ecf0f1")):
    vals = Bd[colname].clip(lower=0).to_numpy()
    ax.bar(x, vals, 0.6, bottom=bottom, color=colr, edgecolor="k", lw=0.4, label=lab)
    for xi, b, val in zip(x, bottom, vals):
        if val > 6:
            ax.text(xi, b + val / 2, f"{val:.0f}%", ha="center", va="center", fontsize=9)
    bottom += vals
for xi, v in enumerate(vers):
    ax.text(xi, 103, f"skill {S.loc[v, 'Skill']:.2f}\n({S.loc[v, 'Skill_CI_low']:.2f}\u2013"
                     f"{S.loc[v, 'Skill_CI_high']:.2f})", ha="center", fontsize=8.5)
ax.set(xticks=x, ylim=(0, 125), ylabel="Share of squared error (%)",
       title="(a) Error budget and ML skill")
ax.set_xticklabels(vers)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=1)
shown_groups = set()
for ax, v, lab in zip(axes[1:], vers, "bcd"):
    # Left out of the plot (shares given in the axis label; T(GB00) is kept):
    #  * P(barometer): the error is defined relative to it (P - P GBPQ), so its large share is
    #    built in and hides the mineral controls;
    #  * P / T outside calib.: calibration-range flags derived from P and T, not mineral chemistry.
    HIDE = ("P(barometer)", "P outside calib.", "T outside calib.")
    dv = shap_df[shap_df["Version"] == v]
    hidden = dv[dv["Feature"].isin(HIDE)].set_index("Feature")["Share_pct"]
    own_pct = float(hidden.get("P(barometer)", float("nan")))
    cal_pct = float(hidden.get("P outside calib.", 0.0)) + float(hidden.get("T outside calib.", 0.0))
    d = dv[~dv["Feature"].isin(HIDE)].head(10).iloc[::-1]
    shown_groups.update(d["Group"])
    ax.barh(d["Feature"], d["Share_pct"], color=[GROUP_COLORS[gp] for gp in d["Group"]],
            edgecolor="k", lw=0.4)
    for yy, (val, dr) in enumerate(zip(d["Share_pct"], d["Direction"])):
        arrow = "\u2191" if "higher" in dr and "reads higher" in dr else "\u2193" if "lower" in dr else "~"
        ax.text(val + 0.5, yy, arrow, va="center", fontsize=10)
    ax.set(xlabel=f"Share of mean |SHAP| (%)\nNot shown: P(barometer) {own_pct:.0f}%, "
                  f"P/T outside calib. {cal_pct:.0f}%",
           title=f"({lab}) {v}: what controls the error")
    ax.grid(axis="x", alpha=0.3)
legend_groups = [gp for gp in GROUP_COLORS if gp in shown_groups]   # only groups actually plotted
handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[gp]) for gp in legend_groups]
axes[3].legend(handles, legend_groups, fontsize=8.5, loc="lower right")
fig.suptitle("Part 2 \u2014 Can ML explain the barometer errors? (\u2191 higher value \u2192 "
             "pressure reads higher than GBPQ; \u2193 reads lower)", fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "Fig2_ML_error_skill_and_SHAP")

# Fig 3 — SHAP beeswarm per version
for v in vers:
    fig = plt.figure(figsize=(8.5, 6))
    ax = fig.add_subplot(111)
    shap.plots.beeswarm(shap_store[v], max_display=10, show=False, ax=ax, plot_size=None)
    ax.set_title(f"{v}: SHAP values of the error model", fontsize=13, weight="bold")
    ax.set_xlabel("SHAP value (kbar contribution to P \u2212 P GBPQ)")
    fig.tight_layout()
    save(fig, f"Fig3_SHAP_beeswarm_{v}", pdf=False)

# Fig 4 — Part 3: before / after parity
PF = perf.set_index(["Version", "Method"])
fig, axes = plt.subplots(2, 3, figsize=(17, 11.5))
for c, v in enumerate(vers):
    for r, s in enumerate(("Conventional", "ML correction (RF+XGB)")):
        ax = axes[r, c]
        est = corrected[(v, s)]
        ok = np.isfinite(est)
        m = PF.loc[(v, s)]
        ax.fill_between(line, line - SIGMA_REF, line + SIGMA_REF, color="0.85", lw=0,
                        label=f"GBPQ uncertainty (\u00b1{SIGMA_REF:.2f})")
        ax.scatter(y_ref[ok], est[ok], s=32, edgecolor="white", lw=0.5, alpha=0.9,
                   color=COLORS[v] if r == 0 else "#e67e22")
        ax.plot(line, line, "k--", lw=1.4, label="1:1 line")
        ax.plot(line, line + BAND, ":", color="0.4", label="\u00b11 kbar")
        ax.plot(line, line - BAND, ":", color="0.4")
        ax.set(xlim=lims, ylim=lims, xlabel="GBPQ pressure (kbar)", ylabel=f"{v} pressure (kbar)",
               title=f"({'abcdef'[r * 3 + c]}) {v} \u2014 "
                     f"{'conventional' if r == 0 else 'ML-corrected'}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        stats_box(ax, f"N = {int(m['N'])}\nBias = {m['Bias']:+.2f} kbar\nMAE = {m['MAE']:.2f} kbar\n"
                      f"RMSE = {m['RMSE']:.2f} kbar\nCCC = {m['Lin_CCC']:.2f}\n"
                      f"Within \u00b11 kbar = {m['Within_1kbar_pct']:.0f}%")
        if r == 1 and c == 0:
            ax.legend(loc="lower right", fontsize=8.5)
fig.suptitle("Part 3 \u2014 Hbl-Pl and Hbl pressures before and after ML correction "
             "(out-of-publication predictions)", fontsize=15, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
save(fig, "Fig4_before_after_ML_correction")

# Fig 5 — Part 3: correction ladder
fig, ax = plt.subplots(figsize=(13, 6))
w = 0.135
for j, s in enumerate(LADDER):
    d = perf[perf["Method"] == s].set_index("Version").loc[vers]
    xx = np.arange(len(vers)) + (j - 2.5) * w
    ax.bar(xx, d["MAE"], w, color=LADDER_COLORS[j], edgecolor="k", lw=0.4, label=s)
    ax.errorbar(xx, d["MAE"], yerr=[d["MAE"] - d["MAE_CI_low"], d["MAE_CI_high"] - d["MAE"]],
                fmt="none", ecolor="k", lw=1, capsize=2)
ax.axhline(SIGMA_REF, color="#c0392b", ls="--", lw=1.3,
           label=f"GBPQ reference uncertainty ({SIGMA_REF:.2f} kbar)")
for c, v in enumerate(vers):
    t = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Mean-pressure guess")].iloc[0]
    ax.text(c + 2.5 * w, PF.loc[(v, LADDER[-1]), "MAE_CI_high"] + 0.12,
            f"vs mean guess: {'*' if t['ML_significantly_better'] else 'n.s.'}",
            ha="center", fontsize=8.5)
ax.set_xticks(range(len(vers)))
ax.set_xticklabels(vers, fontsize=12)
ax.set_ylabel("MAE against GBPQ (kbar), 95 % CI")
ax.set_title("Part 3 \u2014 How much does each correction improve the Hbl-Pl and Hbl barometers?")
ax.legend(fontsize=9, ncol=4, loc="upper center")
ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "Fig5_correction_ladder")

# Fig 6 — Part 4: decision trees
if trees:
    fig, axes = plt.subplots(1, len(trees), figsize=(11.5 * len(trees), 9))
    axes = np.atleast_1d(axes)
    C4 = cv4.set_index("Version")
    for ax, v in zip(axes, trees):
        plot_tree(trees[v], feature_names=rule_names, class_names=["not reliable", "reliable"],
                  filled=True, rounded=True, impurity=False, fontsize=8, ax=ax)
        ax.set_title(f"{v}  (reliable = within \u00b1{BAND:g} kbar of GBPQ; "
                     f"AUC {C4.loc[v, 'AUC']:.2f})", fontsize=13)
    fig.suptitle("Part 4 \u2014 Data-driven applicability rules (decision trees)",
                 fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "Fig6_applicability_trees")

# Fig 7 — Part 4: published limits vs ML domain
order = ["All rocks", "Inside published limits", "ML: predicted reliable", "ML: predicted NOT reliable"]
dcol = ["#bdc3c7", "#5d6d7e", "#e67e22", "#f5cba7"]
v4 = [v for v in vers if v in trees]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
for ax, metric, ylab in ((axes[0], "Pct_within", f"Rocks within \u00b1{BAND:g} kbar (%)"),
                         (axes[1], "MAE", "MAE against GBPQ (kbar)")):
    for i, dname in enumerate(order):
        d = dom4[dom4["Domain"] == dname].set_index("Version").loc[v4]
        xx = np.arange(len(v4)) + (i - 1.5) * 0.2
        ax.bar(xx, d[metric], 0.2, color=dcol[i], edgecolor="k", lw=0.4, label=dname)
        for xi, val, n in zip(xx, d[metric], d["N"]):
            if np.isfinite(val):
                ax.text(xi, val, f"n={n}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(v4)))
    ax.set_xticklabels(v4, fontsize=12)
    ax.set_ylabel(ylab)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=9)
axes[0].set_title("(a) Share of reliable estimates")
axes[1].set_title("(b) Accuracy in each domain")
fig.suptitle("Part 4 \u2014 Do published calibration limits or ML rules better identify reliable "
             "estimates?", fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "Fig7_published_limits_vs_ML_domain")
log.info("Figures saved: %s", FIG)

# =============================================================================
# 8. KEY FINDINGS AND WORKBOOK
# =============================================================================
findings = []
for v in vers:
    m = P1.loc[v]
    findings.append(f"PART 1 {v}: bias {m['Bias']:+.2f} kbar (CI {m['Bias_CI_low']:+.2f} to "
                    f"{m['Bias_CI_high']:+.2f}), SD {m['SD']:.2f}, MAE {m['MAE']:.2f}, CCC "
                    f"{m['Lin_CCC']:.2f}, slope {m['OLS_slope']:.2f}, {m['Within_1kbar_pct']:.0f}% "
                    f"within 1 kbar (N={int(m['N'])}).")
for v in vers:
    s = S.loc[v]
    top = shap_df[shap_df["Version"] == v].head(3)
    findings.append(f"PART 2 {v}: ML skill {s['Skill']:.2f} (CI {s['Skill_CI_low']:.2f}-"
                    f"{s['Skill_CI_high']:.2f}); top controls: " +
                    "; ".join(f"{a} ({b})" for a, b in zip(top["Feature"], top["Direction"])) + ".")
for v in vers:
    c0, c4, cb = PF.loc[(v, "Conventional")], PF.loc[(v, LADDER[-1])], PF.loc[(v, "Bias correction")]
    tb = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Bias correction")].iloc[0]
    best = perf[perf["Version"] == v].sort_values("MAE").iloc[0]["Method"]
    cg = PF.loc[(v, "Mean-pressure guess")]
    tg = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Mean-pressure guess")].iloc[0]
    findings.append(f"PART 3 {v}: guessing the mean GBPQ pressure for every rock (no barometer) gives "
                    f"MAE {cg['MAE']:.2f} kbar; ML-corrected {c4['MAE']:.2f} kbar "
                    f"(difference {tg['MAE_difference']:+.2f}, p_Holm {tg['p_Holm']:.3g}) -> "
                    + ("the corrected barometer adds real pressure information."
                       if tg['ML_significantly_better'] else
                       "the corrected barometer is NOT better than ignoring it."))
    findings.append(f"PART 3 {v}: MAE {c0['MAE']:.2f} -> {c4['MAE']:.2f} kbar after ML correction "
                    f"(bias correction alone {cb['MAE']:.2f}; ML vs bias p_Holm {tb['p_Holm']:.3g}); "
                    f"within 1 kbar {c0['Within_1kbar_pct']:.0f}% -> {c4['Within_1kbar_pct']:.0f}%. "
                    f"Lowest MAE: {best}.")
D4 = dom4.set_index(["Version", "Domain"])
for v in v4:
    c = cv4.set_index("Version").loc[v]
    findings.append(f"PART 4 {v}: rule AUC {c['AUC']:.2f} (CI {c['AUC_CI_low']:.2f}-"
                    f"{c['AUC_CI_high']:.2f}); within 1 kbar: all {D4.loc[(v, 'All rocks'), 'Pct_within']:.0f}%, "
                    f"inside published limits {D4.loc[(v, 'Inside published limits'), 'Pct_within']:.0f}% "
                    f"(n={int(D4.loc[(v, 'Inside published limits'), 'N'])}), ML-reliable "
                    f"{D4.loc[(v, 'ML: predicted reliable'), 'Pct_within']:.0f}% "
                    f"(n={int(D4.loc[(v, 'ML: predicted reliable'), 'N'])}).")
for f in findings:
    log.info("FINDING: %s", f)

calib = pd.DataFrame([dict(Version=v, P_min=CALIB_PT[v][0], P_max=CALIB_PT[v][1],
                           T_min=CALIB_PT[v][2], T_max=CALIB_PT[v][3],
                           Composition_limits="; ".join(f"{a} {lo}-{hi}" for a, lo, hi in CALIB_COMP[v])
                           or "none stated",
                           Published_uncertainty=PUBLISHED_ERROR[v]) for v in vers])
readme = pd.DataFrame({"Item": ["Barometers", "Reference", "ML inputs", "Not used", "Validation",
                                "Correction", "Rules", "Caveats"],
                       "Description": [
    "Hbl-Pl07 = Bhadra & Bhattacharya 2007 (average); Hbl-Pl15 = Molina et al. 2015; "
    "Hbl97 = Gerya et al. 1997. All from Table S4 at T(GB00).",
    "P(GBPQ) average, validated against GASP (Step 16.1; RMSE 0.44 kbar in the S4 window)",
    "Pl An; Hbl Si, Al, Ti, Fe/(Fe+Mg), Mn, Ca, Na, K; T(GB00); the barometer's own P; "
    "distance outside calibration P/T; no. of composition limits violated",
    "Garnet (these barometers are for garnet-free rocks), biotite, P(GBPQ)",
    f"Nested GroupKFold by publication (outer {OUTER_FOLDS} x {REPEATS}, inner {INNER_FOLDS}); "
    "publication-cluster bootstrap CIs; Holm-corrected paired tests",
    "P - ML predicted error; ladder: bias, linear recalibration on own P, Ridge, RF+XGB",
    f"Decision tree depth <= 3; reliable = within {BAND} kbar of GBPQ; leaf % in-sample",
    "Calibration P-T ranges for Hbl-Pl15 (P) and Hbl97 are not filled in and the "
    "Hbl-Pl07 composition limits are not stated: check them against the papers. Hbl-Pl07 range "
    "1-15 kbar / 650-950 C and Hbl-Pl15 650-1050 C, Ti>0.02, Al>0.05 apfu were taken from the "
    "paper abstracts. Corrections learnt in garnet-biotite rocks at T(GB00)."]})
rock_cols = ["PubKey", "Source", "Sample", "Rock", "T_GB00", "P_GBPQ"] + list(VERSIONS.values()) + \
            [c for c in df.columns if "__" in c]
xlsx = OUT / f"{STEP}.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    p1.to_excel(xw, sheet_name="P1_Accuracy_Precision", index=False)
    p1_domain.to_excel(xw, sheet_name="P1_Inside_vs_outside_calib", index=False)
    skill.to_excel(xw, sheet_name="P2_ML_skill", index=False)
    budget.to_excel(xw, sheet_name="P2_Error_budget", index=False)
    shap_df.to_excel(xw, sheet_name="P2_SHAP_features", index=False)
    shap_group.to_excel(xw, sheet_name="P2_SHAP_by_group", index=False)
    perf.to_excel(xw, sheet_name="P3_Correction_ladder", index=False)
    tests.to_excel(xw, sheet_name="P3_Paired_tests", index=False)
    rules.to_excel(xw, sheet_name="P4_Applicability_rules", index=False)
    cv4.to_excel(xw, sheet_name="P4_Rule_quality_AUC", index=False)
    dom4.to_excel(xw, sheet_name="P4_Published_vs_ML_domain", index=False)
    calib.to_excel(xw, sheet_name="Calibration_limits", index=False)
    (failed if len(failed) else pd.DataFrame({"Note": ["none"]})).to_excel(
        xw, sheet_name="Failed_outputs", index=False)
    df[rock_cols].to_excel(xw, sheet_name="Rock_level_data", index=False)
log.info("Workbook saved: %s", xlsx)
log.info("STEP 17 COMPLETED in %.0f s", time.time() - t0)
