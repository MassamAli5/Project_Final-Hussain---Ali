# -*- coding: utf-8 -*-
"""
STEP 18.3 — HORNBLENDE–PLAGIOCLASE THERMOMETERS AGAINST GB00 (NATURAL ROCKS, TABLE S4)
=====================================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).

Thermometers (Table S4, computed at P GBPQ):
    Hbl-Pl90   Blundy & Holland (1990)
    Hbl-Pl94   Holland & Blundy (1994), average of thermometers A and B
    Hbl-Pl21   2021 calibration in S4, average of A and B
    Hbl97      Gerya et al. (1997) hornblende thermometer
Reference: T(GB00), garnet-biotite, Holdaway (2000).

Same four-part framework as Step 18.2:
PART 1  Accuracy/precision against GB00, cluster-bootstrap CIs; lab (Step 18.1) vs nature.
PART 2  ML explains the error (T - T GB00): RF + XGBoost, nested GroupKFold by
        publication, skill, error budget, SHAP.
PART 3  ML-corrected temperature against a ladder: mean-T guess, chemistry-only ML
        (never sees the thermometer), bias, linear recalibration, Ridge, ML.
PART 4  Applicability rules: shallow decision tree for "within 50 C of GB00".

ML inputs: only what a Hbl-Pl thermometer uses — plagioclase An; hornblende Si, Al,
Ti, Fe/(Fe+Mg), Mn, Ca, Na, K; the pressure used (P GBPQ) and the thermometer's own T.
NOT used: T(GB00), garnet, biotite.
Impossible outputs (outside 300-1100 C, e.g. negative Hbl-Pl21 values) are removed
and listed in the Failed_outputs sheet.

OUTPUT  results/Step18_3_HblPl_Thermometers/  (workbook, log, figures)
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
STEP = "Step18_3_HblPl_Thermometers"
OUT = BASE_DIR / "results" / STEP
FIG = BASE_DIR / "figures" / OUT.name
LAB_RESULTS = BASE_DIR / "results" / "Step18_1_Experimental_Validation" / "Step18_1_Experimental_Validation.xlsx"
SIGMA_REF = 25.0          # C, approximate uncertainty of GB00 (Holdaway 2000)

RANDOM_SEED = 20261219
N_BOOT = 2000
OUTER_FOLDS, INNER_FOLDS, REPEATS = 5, 4, 3
N_JOBS = -1
PLAUSIBLE = (300.0, 1100.0)    # C
BAND = 50.0                    # C; "reliable" = |T - T GB00| <= BAND
LIMS = (300.0, 1100.0)         # axis limits of parity plots

VERSIONS = {"Hbl-Pl90": "T_HP90", "Hbl-Pl94": "T_HP94", "Hbl-Pl21": "T_HP21", "Hbl97": "T_Hbl97"}
COLORS = {"Hbl-Pl90": "#1f77b4", "Hbl-Pl94": "#2ca02c", "Hbl-Pl21": "#9467bd", "Hbl97": "#d62728"}
LAB_NAME = {"Hbl97": "Hbl97-T"}     # method names used in the Step 18.1 workbook
LADDER = ["Conventional", "Mean-temperature guess", "Chemistry-only ML (no thermometer)",
          "Bias correction", "Linear recalibration", "Ridge (all inputs)", "ML correction (RF+XGB)"]
LADDER_COLORS = ["#bdc3c7", "#f1c40f", "#a9cce3", "#95a5a6", "#7f8c8d", "#5d6d7e", "#e67e22"]

S4_HEADER_ROW = 1
S4_LABELS = [   # first column with each label (thermometers computed at P GBPQ)
    ("Source", "Source"), ("Sample", "Sample"), ("Rock", "Rock"),
    ("T(GB00)", "T_GB00"), ("P(GBPQ)(ave)", "P_GBPQ"),
    ("T (Hbl-Pl-90)", "T_HP90"), ("T (Hbl-Pl-94-ave)", "T_HP94"), ("T (Hbl-Pl-21-ave)", "T_HP21"),
    ("T (Hbl97)", "T_Hbl97"),
    ("Ca(Pl)", "Pl_Ca"), ("Na(Pl)", "Pl_Na"), ("K(Pl)", "Pl_K"),
    ("Si (Hbl)", "Hbl_Si"), ("Ti (Hbl)", "Hbl_Ti"), ("Al (Hbl)", "Hbl_Al"),
    ("Fe (Hbl)", "Hbl_Fe"), ("Mn (Hbl)", "Hbl_Mn"), ("Mg (Hbl)", "Hbl_Mg"),
    ("Ca (Hbl)", "Hbl_Ca"), ("Na (Hbl)", "Hbl_Na"), ("K (Hbl)", "Hbl_K"),
]
NAMES = {"Pl_XAn": "An(Pl)", "Hbl_Si": "Si(Hbl)", "Hbl_Al": "Al(Hbl)", "Hbl_Ti": "Ti(Hbl)",
         "Hbl_XFe": "Fe/(Fe+Mg)(Hbl)", "Hbl_Mn": "Mn(Hbl)", "Hbl_Ca": "Ca(Hbl)",
         "Hbl_Na": "Na(Hbl)", "Hbl_K": "K(Hbl)", "P_GBPQ": "P used (GBPQ)",
         "T_version": "T(thermometer)"}
FEATURES = list(NAMES)
GROUP = {"Pl_XAn": "Plagioclase",
         **{f: "Hornblende" for f in FEATURES if f.startswith("Hbl")},
         "P_GBPQ": "P-T", "T_version": "P-T"}
GROUP_COLORS = {"Plagioclase": "#3498db", "Hornblende": "#27ae60", "P-T": "#2c3e50"}
RULE_FEATURES = FEATURES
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
                Within_band_pct=100 * np.mean(np.abs(e) <= BAND))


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
        "Linear recalibration": (LinearRegression(), None),          # own T only
        "Ridge (all inputs)": (make_pipeline(StandardScaler(), Ridge()),
                               {"ridge__alpha": np.logspace(-2, 3, 11)}),
        "RandomForest": (RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=1),
                         {"min_samples_leaf": [2, 4, 6], "max_features": [0.33, 0.66]}),
        "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, n_jobs=1,
                                 verbosity=0),
                    {"max_depth": [2, 3], "min_child_weight": [2, 5]}),
    }


def fit_model(name, X, y, g, seed, v_col):
    est, grid = make_models(seed)[name]
    if name == "Linear recalibration":
        X = X[:, [v_col]]
    if grid is None:
        return clone(est).fit(X, y)
    gs = GridSearchCV(clone(est), grid, cv=GroupKFold(n_splits=INNER_FOLDS),
                      scoring="neg_mean_squared_error", n_jobs=N_JOBS)
    gs.fit(X, y, groups=g)
    return gs.best_estimator_


def nested_error_predictions(X, e, groups, v_col):
    names = list(make_models(0))
    preds = {n: np.zeros((REPEATS, len(e))) for n in names}
    guess = np.zeros((REPEATS, len(e)))
    chem = np.zeros((REPEATS, len(e)))
    no_v = [j for j in range(X.shape[1]) if j != v_col]
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, e, groups):
            assert not set(groups[tr]) & set(groups[te]), "publication leakage"
            for n in names:
                m = fit_model(n, X[tr], e[tr], groups[tr], RANDOM_SEED + rep, v_col)
                Xte = X[te][:, [v_col]] if n == "Linear recalibration" else X[te]
                preds[n][rep, te] = m.predict(Xte)
            # no thermometer: every rock gets the mean reference T of the training publications
            guess[rep, te] = X[te, v_col] - np.mean(X[tr, v_col] - e[tr])
            # no thermometer: RF+XGB predict the reference T from chemistry + P only
            t_ref = X[:, v_col] - e
            pc = np.mean([fit_model(n, X[tr][:, no_v], t_ref[tr], groups[tr], RANDOM_SEED + rep, 0)
                          .predict(X[te][:, no_v]) for n in ("RandomForest", "XGBoost")], axis=0)
            chem[rep, te] = X[te, v_col] - pc
    out = {n: p.mean(0) for n, p in preds.items()}
    out["Mean-temperature guess"] = guess.mean(0)
    out["Chemistry-only ML (no thermometer)"] = chem.mean(0)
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
                             MAE_C=abs_err[idx].mean(),
                             Predicted=("RELIABLE" if t.value[node][0][1] > t.value[node][0][0]
                                        else "NOT reliable")))
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {thr:.3g}"])
        walk(t.children_right[node], conds + [f"{f} > {thr:.3g}"])

    walk(0, [])
    return pd.DataFrame(rows)


def stats_box(ax, text):
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6"))


def save(fig, name, pdf=True):
    fig.savefig(FIG / f"{name}.png", dpi=300)
    if pdf:
        fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


# =============================================================================
# 3. LOAD DATA
# =============================================================================
log = setup_logger(OUT, STEP)
t0 = time.time()
log.info("=" * 78)
log.info("STEP 18.3 — HORNBLENDE-PLAGIOCLASE THERMOMETERS AGAINST GB00 (PARTS 1-4)")
log.info("=" * 78)
df = read_s4(S4_FILE)
df["PubKey"] = assign_publication_keys(df["Source"])
df["Pl_XAn"] = df["Pl_Ca"] / (df["Pl_Ca"] + df["Pl_Na"] + df["Pl_K"])
df["Hbl_XFe"] = df["Hbl_Fe"] / (df["Hbl_Fe"] + df["Hbl_Mg"])
failed = []
for v, col in VERSIONS.items():
    bad = df[col].notna() & ~df[col].between(*PLAUSIBLE)
    for i in df.index[bad]:
        failed.append(dict(Version=v, Sample=df.at[i, "Sample"], Source=df.at[i, "Source"],
                           T_C=df.at[i, col], Reason=f"outside {PLAUSIBLE} C"))
    df.loc[bad, col] = np.nan
failed = pd.DataFrame(failed)
y_ref = df["T_GB00"].to_numpy(float)
groups_all = df["PubKey"].to_numpy()
log.info("Rocks: %d | publications: %d | implausible outputs removed: %d | T(GB00) %.0f-%.0f C",
         len(df), df["PubKey"].nunique(), len(failed), y_ref.min(), y_ref.max())
lab = None
try:
    lab = pd.read_excel(LAB_RESULTS, sheet_name="Accuracy_vs_experiments").set_index("Method")
except (OSError, ValueError):
    log.info("Step 18.1 workbook not found: lab-vs-nature columns skipped")

# =============================================================================
# 4. PART 1 — ACCURACY AND PRECISION AGAINST GB00
# =============================================================================
p1 = []
for k, (v, col) in enumerate(VERSIONS.items()):
    ok = df[col].notna().to_numpy()
    est, ref, g = df.loc[ok, col].to_numpy(float), y_ref[ok], groups_all[ok]
    m = agreement(ref, est)
    e = est - ref
    B = boot_cols(g, np.column_stack([e, np.abs(e)]), RANDOM_SEED + k)
    row = dict(Version=v, N_publications=len(set(g)), **m,
               Bias_CI_low=np.percentile(B[:, 0], 2.5), Bias_CI_high=np.percentile(B[:, 0], 97.5),
               MAE_CI_low=np.percentile(B[:, 1], 2.5), MAE_CI_high=np.percentile(B[:, 1], 97.5),
               LoA_low=m["Bias"] - 1.96 * m["SD"], LoA_high=m["Bias"] + 1.96 * m["SD"])
    lv = LAB_NAME.get(v, v)
    row["N_removed_impossible"] = int((failed["Version"] == v).sum()) if len(failed) else 0
    if lab is not None and lv in lab.index:
        row.update(Lab_MAE_vs_experiment=lab.loc[lv, "MAE"], Lab_bias_vs_experiment=lab.loc[lv, "Bias"],
                   Lab_CCC=lab.loc[lv, "CCC"])
    p1.append(row)
p1 = pd.DataFrame(p1)
log.info("PART 1 — accuracy/precision vs GB00 (and in experiments, Step 18.1):\n%s",
         p1[[c for c in ["Version", "N", "Pearson_r", "Bias", "Bias_CI_low", "Bias_CI_high", "SD",
                         "MAE", "MAE_CI_low", "MAE_CI_high", "Lin_CCC", "OLS_slope",
                         "Within_band_pct", "Lab_MAE_vs_experiment", "Lab_bias_vs_experiment"]
             if c in p1]].round(2).to_string(index=False))

# =============================================================================
# 5. PARTS 2 + 3 — ML ERROR MODEL, SHAP AND CORRECTION
# =============================================================================
corrected, skill_rows, budget_rows, shap_rows, shap_store = {}, [], [], [], {}
v_col = FEATURES.index("T_version")
for k, (v, col) in enumerate(VERSIONS.items()):
    t1 = time.time()
    df["T_version"] = df[col]
    ok = df[col].notna().to_numpy()
    X = df.loc[ok, FEATURES].to_numpy(float)
    e = (df.loc[ok, col] - df.loc[ok, "T_GB00"]).to_numpy(float)
    g = groups_all[ok]
    preds = nested_error_predictions(X, e, g, v_col)

    full = np.full(len(df), np.nan)
    full[ok] = df.loc[ok, col]
    corrected[(v, "Conventional")] = full
    for s in LADDER[1:]:
        arr = np.full(len(df), np.nan)
        arr[ok] = df.loc[ok, col].to_numpy() - preds[s]
        corrected[(v, s)] = arr
        df[f"{v}__{s}"] = arr
    df[f"{v}__Error"] = np.where(ok, full - y_ref, np.nan)

    null_r2 = (e - preds["Bias correction"]) ** 2
    for name in ["Linear recalibration", "Ridge (all inputs)", "RandomForest", "XGBoost",
                 "ML correction (RF+XGB)"]:
        r2 = (e - preds[name]) ** 2
        B = boot_cols(g, np.column_stack([r2, null_r2]), RANDOM_SEED + 10 * k,
                      fn=lambda w, M: (w * M).sum(0))
        sk = 1 - B[:, 0] / B[:, 1]
        skill_rows.append(dict(Version=v, Model=name, Skill=1 - r2.sum() / null_r2.sum(),
                               Skill_CI_low=np.percentile(sk, 2.5),
                               Skill_CI_high=np.percentile(sk, 97.5)))
    mse = np.mean(e ** 2)
    unexpl = np.mean((e - preds["ML correction (RF+XGB)"]) ** 2)
    budget_rows.append(dict(Version=v, MSE_total=mse, Bias_sq_pct=100 * e.mean() ** 2 / mse,
                            ML_explained_pct=100 * (1 - e.mean() ** 2 / mse - unexpl / mse),
                            Unexplained_pct=100 * unexpl / mse))

    rf = fit_model("RandomForest", X, e, g, RANDOM_SEED, v_col)
    xg = fit_model("XGBoost", X, e, g, RANDOM_SEED, v_col)
    sv_rf = shap.TreeExplainer(rf).shap_values(X)
    sv_xg = shap.TreeExplainer(xg).shap_values(X)
    sv = (sv_rf + sv_xg) / 2
    shap_store[v] = shap.Explanation(values=sv, data=X, feature_names=[NAMES[f] for f in FEATURES])
    rho_rx = stats.spearmanr(np.abs(sv_rf).mean(0), np.abs(sv_xg).mean(0))[0]
    imp = np.abs(sv).mean(0)
    for j, f in enumerate(FEATURES):
        direction = (stats.spearmanr(X[:, j], sv[:, j])[0]
                     if np.ptp(X[:, j]) > 0 and np.ptp(sv[:, j]) > 0 else np.nan)
        shap_rows.append(dict(Version=v, Feature=NAMES[f], Group=GROUP[f], Mean_abs_SHAP=imp[j],
                              Share_pct=100 * imp[j] / imp.sum(),
                              Direction=("higher value -> T reads higher" if direction > 0.2 else
                                         "higher value -> T reads lower" if direction < -0.2 else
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
    # does the UNCORRECTED thermometer beat the mean guess?
    d = B[:, 0] - B[:, 1]
    tests.append(dict(Version=v, Comparison="Conventional vs Mean-temperature guess",
                      MAE_ML=np.nan, MAE_other=A[:, 1].mean(),
                      MAE_difference=A[:, 0].mean() - A[:, 1].mean(),
                      Diff_CI_low=np.percentile(d, 2.5), Diff_CI_high=np.percentile(d, 97.5),
                      p_value=2 * stats.norm.sf(abs(d.mean() / d.std(ddof=1)))))
perf = pd.DataFrame(perf)
tests = pd.DataFrame(tests)
tests["p_Holm"] = holm(tests["p_value"])
tests["Significantly_better"] = (tests["MAE_difference"] < 0) & (tests["p_Holm"] < 0.05)
log.info("PART 3 — correction ladder:\n%s",
         perf[["Version", "Method", "N", "Bias", "SD", "MAE", "MAE_CI_low", "MAE_CI_high",
               "Lin_CCC", "Within_band_pct"]].round(2).to_string(index=False))
log.info("PART 3 — paired tests (negative difference = first method better):\n%s",
         tests.round(4).to_string(index=False))

# =============================================================================
# 6. PART 4 — APPLICABILITY RULES
# =============================================================================
rule_names = [NAMES[f] for f in RULE_FEATURES]
cv_rows, dom_rows, all_rules, trees = [], [], [], {}
for k, (v, col) in enumerate(VERSIONS.items()):
    df["T_version"] = df[col]
    ok = df[col].notna().to_numpy()
    X = df.loc[ok, RULE_FEATURES].to_numpy(float)
    abs_err = np.abs(df.loc[ok, col].to_numpy(float) - y_ref[ok])
    y = (abs_err <= BAND).astype(int)
    g = groups_all[ok]
    if min(y.sum(), (1 - y).sum()) < 6:
        log.info("%s: too few rocks in one class (%d reliable) — no rules", v, y.sum())
        continue
    prob = np.zeros((REPEATS, len(y)))
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, y, g):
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
    cv_rows.append(dict(Version=v, N=len(y), Pct_reliable=100 * y.mean(), AUC=roc_auc_score(y, prob),
                        AUC_CI_low=lo, AUC_CI_high=hi,
                        Balanced_accuracy=balanced_accuracy_score(y, pred),
                        Better_than_chance=bool(lo > 0.5)))
    for lab_, mask in (("All rocks", np.ones(len(y), bool)), ("ML: predicted reliable", pred == 1),
                       ("ML: predicted NOT reliable", pred == 0)):
        dom_rows.append(dict(Version=v, Domain=lab_, N=int(mask.sum()),
                             Pct_within=100 * np.mean(abs_err[mask] <= BAND) if mask.any() else np.nan,
                             MAE=abs_err[mask].mean() if mask.any() else np.nan))
    tree, p = tuned_tree(X, y, g, RANDOM_SEED, OUTER_FOLDS)
    trees[v] = tree
    r = leaf_rules(tree, rule_names, X, y, abs_err)
    r.insert(0, "Version", v)
    r["Tree_depth"], r["Min_leaf"] = p["max_depth"], p["min_samples_leaf"]
    all_rules.append(r)
cv4 = pd.DataFrame(cv_rows)
dom4 = pd.DataFrame(dom_rows)
rules = pd.concat(all_rules, ignore_index=True) if all_rules else pd.DataFrame()
log.info("PART 4 — rule quality (out-of-publication):\n%s", cv4.round(3).to_string(index=False))
log.info("PART 4 — ML domain:\n%s", dom4.round(1).to_string(index=False))
log.info("PART 4 — rules (final trees; leaf percentages are in-sample):\n%s",
         rules.round(1).to_string(index=False))

# =============================================================================
# 7. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
vers = list(VERSIONS)
P1 = p1.set_index("Version")
line = np.array(LIMS)
n_v = len(vers)

# Fig 1 — Part 1 parity
fig, axes = plt.subplots(2, 2, figsize=(12.5, 12))
for ax, v, L in zip(axes.ravel(), vers, "abcdef"):
    ok = df[VERSIONS[v]].notna().to_numpy()
    m = P1.loc[v]
    ax.fill_between(line, line - SIGMA_REF, line + SIGMA_REF, color="0.85", lw=0)
    ax.scatter(y_ref[ok], df.loc[ok, VERSIONS[v]], s=30, color=COLORS[v], edgecolor="white", lw=0.5)
    ax.plot(line, line, "k--", lw=1.3)
    ax.plot(line, line + BAND, ":", color="0.4")
    ax.plot(line, line - BAND, ":", color="0.4")
    ax.set(xlim=LIMS, ylim=LIMS, xlabel="T GB00 (\u00b0C)", ylabel=f"T {v} (\u00b0C)",
           title=f"({L}) {v} vs GB00")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    txt = (f"N = {int(m['N'])}\nr = {m['Pearson_r']:.2f}\nBias = {m['Bias']:+.0f} \u00b0C\n"
           f"MAE = {m['MAE']:.0f} \u00b0C\nCCC = {m['Lin_CCC']:.2f}\n"
           f"Within \u00b150 \u00b0C = {m['Within_band_pct']:.0f}%")
    if "Lab_MAE_vs_experiment" in m and pd.notna(m.get("Lab_MAE_vs_experiment")):
        txt += f"\n[experiments: MAE {m['Lab_MAE_vs_experiment']:.0f}]"
    stats_box(ax, txt)
fig.suptitle("Part 1 \u2014 Hornblende\u2013plagioclase thermometers against GB00 (Table S4, at P GBPQ)",
             fontsize=15, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
save(fig, "Fig1_accuracy_precision")

# Fig 2 — Part 2 error budget + SHAP
fig = plt.figure(figsize=(19, 11))
gs_ = fig.add_gridspec(2, 3, width_ratios=[1.2, 1, 1])
ax = fig.add_subplot(gs_[:, 0])
S = skill[skill["Model"] == "ML correction (RF+XGB)"].set_index("Version").loc[vers]
Bd = budget.set_index("Version").loc[vers]
x = np.arange(n_v)
bottom = np.zeros(n_v)
for colname, lab_, colr in (("Bias_sq_pct", "Constant bias", "#95a5a6"),
                            ("ML_explained_pct", "Explained by ML (chemistry, P, own T)", "#e67e22"),
                            ("Unexplained_pct", "Unexplained (random)", "#ecf0f1")):
    vals = Bd[colname].clip(lower=0).to_numpy()
    ax.bar(x, vals, 0.65, bottom=bottom, color=colr, edgecolor="k", lw=0.4, label=lab_)
    for xi, b, val in zip(x, bottom, vals):
        if val > 7:
            ax.text(xi, b + val / 2, f"{val:.0f}%", ha="center", va="center", fontsize=8.5)
    bottom += vals
for xi, v in enumerate(vers):
    ax.text(xi, 102, f"skill\n{S.loc[v, 'Skill']:.2f}", ha="center", fontsize=8)
ax.set(xticks=x, ylim=(0, 118), ylabel="Share of squared error (%)", title="(a) Error budget and ML skill")
ax.set_xticklabels(vers, rotation=35, ha="right")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
for i, v in enumerate(vers):
    ax = fig.add_subplot(gs_[i // 2, 1 + i % 2])
    # The thermometer's own T is left out of the plot: the error is defined relative to it
    # (T - T GB00), so its share is partly built in. For a thermometer the P-T input of interest
    # is the input pressure, "P used (GBPQ)", which is kept. Its share is given in the axis label.
    dv = shap_df[shap_df["Version"] == v]
    own = dv[dv["Feature"] == "T(thermometer)"]["Share_pct"]
    own_pct = float(own.iloc[0]) if len(own) else float("nan")
    d = dv[dv["Feature"] != "T(thermometer)"].head(8).iloc[::-1]
    ax.barh(d["Feature"], d["Share_pct"], color=[GROUP_COLORS[g_] for g_ in d["Group"]],
            edgecolor="k", lw=0.4)
    for yy, (val, dr) in enumerate(zip(d["Share_pct"], d["Direction"])):
        arrow = "\u2191" if "reads higher" in dr else "\u2193" if "reads lower" in dr else "~"
        ax.text(val + 0.5, yy, arrow, va="center", fontsize=10)
    ax.set(xlabel=f"Share of mean |SHAP| (%)\nT(thermometer) not shown ({own_pct:.0f}%)",
           title=f"({'bcdefg'[i]}) {v}")
    ax.grid(axis="x", alpha=0.3)
    if i == n_v - 1:
        h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
        ax.legend(h, GROUP_COLORS.keys(), fontsize=8, loc="lower right")
fig.suptitle("Part 2 \u2014 What controls the thermometer errors? (\u2191 higher value \u2192 T reads "
             "higher than GB00; \u2193 lower)", fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "Fig2_ML_error_skill_and_SHAP")

for v in vers:
    fig = plt.figure(figsize=(8.5, 6))
    ax = fig.add_subplot(111)
    shap.plots.beeswarm(shap_store[v], max_display=10, show=False, ax=ax, plot_size=None)
    ax.set_title(f"{v}: SHAP values of the error model", fontsize=13, weight="bold")
    ax.set_xlabel("SHAP value (\u00b0C contribution to T \u2212 T GB00)")
    fig.tight_layout()
    save(fig, f"Fig3_SHAP_beeswarm_{v}", pdf=False)

# Fig 4 — Part 3 before / after parity
PF = perf.set_index(["Version", "Method"])
fig, axes = plt.subplots(2, n_v, figsize=(5 * n_v, 11))
for c, v in enumerate(vers):
    for r, s in enumerate(("Conventional", "ML correction (RF+XGB)")):
        ax = axes[r, c]
        est = corrected[(v, s)]
        ok = np.isfinite(est)
        m = PF.loc[(v, s)]
        ax.fill_between(line, line - SIGMA_REF, line + SIGMA_REF, color="0.85", lw=0)
        ax.scatter(y_ref[ok], est[ok], s=22, edgecolor="white", lw=0.4,
                   color=COLORS[v] if r == 0 else "#e67e22")
        ax.plot(line, line, "k--", lw=1.2)
        ax.plot(line, line + BAND, ":", color="0.4")
        ax.plot(line, line - BAND, ":", color="0.4")
        ax.set(xlim=LIMS, ylim=LIMS, xlabel="T GB00 (\u00b0C)",
               ylabel=f"{'Conventional' if r == 0 else 'ML-corrected'} T (\u00b0C)")
        if r == 0:
            ax.set_title(v, fontsize=13)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        stats_box(ax, f"Bias {m['Bias']:+.0f}\nMAE {m['MAE']:.0f}\nCCC {m['Lin_CCC']:.2f}\n"
                      f"\u00b150: {m['Within_band_pct']:.0f}%")
fig.suptitle("Part 3 \u2014 Hornblende\u2013plagioclase temperatures before and after ML correction "
             "(out-of-publication; top: conventional, bottom: ML-corrected)", fontsize=15, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3)
save(fig, "Fig4_before_after_ML_correction")

# Fig 5 — Part 3 correction ladder
fig, ax = plt.subplots(figsize=(14, 6.5))
w = 0.115
for j, s in enumerate(LADDER):
    d = perf[perf["Method"] == s].set_index("Version").loc[vers]
    xx = np.arange(n_v) + (j - 3) * w
    ax.bar(xx, d["MAE"], w, color=LADDER_COLORS[j], edgecolor="k", lw=0.4, label=s)
    ax.errorbar(xx, d["MAE"], yerr=[d["MAE"] - d["MAE_CI_low"], d["MAE_CI_high"] - d["MAE"]],
                fmt="none", ecolor="k", lw=0.9, capsize=2)
ax.axhline(SIGMA_REF, color="#c0392b", ls="--", lw=1.3, label=f"GB00 uncertainty (~{SIGMA_REF:.0f} \u00b0C)")
ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
for c, v in enumerate(vers):
    t = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Chemistry-only ML (no thermometer)")].iloc[0]
    top = perf[perf["Version"] == v]["MAE_CI_high"].max()
    ax.text(c, top + 4, f"ML vs chemistry-only: {'*' if t['Significantly_better'] else 'n.s.'}",
            ha="center", fontsize=8.5)
ax.set_xticks(range(n_v))
ax.set_xticklabels(vers, fontsize=11)
ax.set_ylabel("MAE against GB00 (\u00b0C), 95% CI")
ax.set_title("Part 3 \u2014 How much does each correction improve the hornblende\u2013plagioclase thermometers?")
ax.legend(fontsize=9, ncol=4, loc="upper center")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "Fig5_correction_ladder")

# Fig 6 — Part 4 trees
if trees:
    nt = len(trees)
    ncol = 2 if nt == 4 else min(3, nt)
    nrow = int(np.ceil(nt / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11 * ncol, 8 * nrow), squeeze=False)
    C4 = cv4.set_index("Version")
    for ax, v in zip(axes.ravel(), trees):
        plot_tree(trees[v], feature_names=rule_names, class_names=["not reliable", "reliable"],
                  filled=True, rounded=True, impurity=False, fontsize=8, ax=ax)
        ax.set_title(f"{v} (reliable = within \u00b1{BAND:g} \u00b0C of GB00; AUC {C4.loc[v, 'AUC']:.2f})",
                     fontsize=13)
    for ax in axes.ravel()[nt:]:
        ax.axis("off")
    fig.suptitle("Part 4 \u2014 Data-driven applicability rules (decision trees)", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "Fig6_applicability_trees")

# Fig 7 — Part 4 ML domain
if len(dom4):
    v4 = list(trees)
    order = ["All rocks", "ML: predicted reliable", "ML: predicted NOT reliable"]
    dcol = ["#bdc3c7", "#e67e22", "#f5cba7"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
    for ax, metric, ylab in ((axes[0], "Pct_within", f"Rocks within \u00b1{BAND:g} \u00b0C (%)"),
                             (axes[1], "MAE", "MAE against GB00 (\u00b0C)")):
        for i, dname in enumerate(order):
            d = dom4[dom4["Domain"] == dname].set_index("Version").loc[v4]
            xx = np.arange(len(v4)) + (i - 1) * 0.25
            ax.bar(xx, d[metric], 0.25, color=dcol[i], edgecolor="k", lw=0.4, label=dname)
            for xi, val, n in zip(xx, d[metric], d["N"]):
                if np.isfinite(val):
                    ax.text(xi, val, f"n={n}", ha="center", va="bottom", fontsize=7)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.set_xticks(range(len(v4)))
        ax.set_xticklabels(v4, rotation=25, ha="right")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=9, ncol=3, loc="upper center")
    axes[0].set_title("(a) Share of reliable estimates (out-of-publication)")
    axes[1].set_title("(b) Accuracy in each domain")
    fig.suptitle("Part 4 \u2014 Do the ML rules identify reliable hornblende\u2013plagioclase temperatures?",
                 fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "Fig7_ML_domain")
log.info("Figures saved: %s", FIG)

# =============================================================================
# 8. KEY FINDINGS AND WORKBOOK
# =============================================================================
findings = []
for v in vers:
    m = P1.loc[v]
    txt = (f"PART 1 {v}: bias {m['Bias']:+.0f} C (CI {m['Bias_CI_low']:+.0f} to {m['Bias_CI_high']:+.0f}), "
           f"SD {m['SD']:.0f}, MAE {m['MAE']:.0f}, r {m['Pearson_r']:.2f}, CCC {m['Lin_CCC']:.2f}, "
           f"{m['Within_band_pct']:.0f}% within 50 C (N={int(m['N'])})")
    if m["N_removed_impossible"] > 0:
        txt += f"; {int(m['N_removed_impossible'])} impossible outputs removed"
    if pd.notna(m.get("Lab_MAE_vs_experiment", np.nan)):
        txt += f"; in experiments (Step 18.1) MAE {m['Lab_MAE_vs_experiment']:.0f} C"
    findings.append(txt + ".")
for v in vers:
    s = S.loc[v]
    top = shap_df[shap_df["Version"] == v].head(3)
    findings.append(f"PART 2 {v}: ML skill {s['Skill']:.2f} (CI {s['Skill_CI_low']:.2f}-"
                    f"{s['Skill_CI_high']:.2f}); top controls: " +
                    "; ".join(f"{a} ({b})" for a, b in zip(top["Feature"], top["Direction"])) + ".")
for v in vers:
    c0, c4_, cg = PF.loc[(v, "Conventional")], PF.loc[(v, LADDER[-1])], PF.loc[(v, "Mean-temperature guess")]
    tg = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Mean-temperature guess")].iloc[0]
    tc = tests[(tests["Version"] == v) & (tests["Comparison"] == "Conventional vs Mean-temperature guess")].iloc[0]
    best = perf[perf["Version"] == v].sort_values("MAE").iloc[0]["Method"]
    cc = PF.loc[(v, "Chemistry-only ML (no thermometer)")]
    tcc = tests[(tests["Version"] == v) & (tests["Comparison"] == "ML correction vs Chemistry-only ML (no thermometer)")].iloc[0]
    findings.append(f"PART 3 {v}: chemistry-only ML (never sees the thermometer) MAE {cc['MAE']:.0f} C vs "
                    f"ML-corrected thermometer {c4_['MAE']:.0f} C (difference {tcc['MAE_difference']:+.0f}, "
                    f"p_Holm {tcc['p_Holm']:.2g}) -> " + ("the thermometer adds information."
                    if tcc['Significantly_better'] else "the thermometer adds no significant information "
                    "beyond mineral chemistry."))
    findings.append(
        f"PART 3 {v}: MAE conventional {c0['MAE']:.0f} -> ML-corrected {c4_['MAE']:.0f} C; mean-T guess "
        f"{cg['MAE']:.0f} C. Conventional {'beats' if tc['Significantly_better'] else 'does NOT beat'} the "
        f"guess; ML-corrected {'beats' if tg['Significantly_better'] else 'does NOT beat'} the guess. "
        f"Lowest MAE: {best}.")
if len(cv4):
    D4 = dom4.set_index(["Version", "Domain"])
    for _, c in cv4.iterrows():
        v = c["Version"]
        findings.append(f"PART 4 {v}: rule AUC {c['AUC']:.2f} (CI {c['AUC_CI_low']:.2f}-{c['AUC_CI_high']:.2f}"
                        f"{'' if c['Better_than_chance'] else ', not better than chance'}); within 50 C: all "
                        f"{D4.loc[(v, 'All rocks'), 'Pct_within']:.0f}%, ML-reliable "
                        f"{D4.loc[(v, 'ML: predicted reliable'), 'Pct_within']:.0f}% "
                        f"(n={int(D4.loc[(v, 'ML: predicted reliable'), 'N'])}).")
for f in findings:
    log.info("FINDING: %s", f)

readme = pd.DataFrame({"Item": ["Thermometers", "Reference", "ML inputs", "Not used", "Validation",
                                "Correction ladder", "Rules", "Caveats"], "Description": [
    "Hbl-Pl90, Hbl-Pl94 (ave), Hbl-Pl21 (ave), Hbl97 from Table S4, computed at P(GBPQ)",
    f"T(GB00) (Holdaway 2000), uncertainty taken as ~{SIGMA_REF:.0f} C",
    "An(Pl); Hbl Si, Al, Ti, Fe/(Fe+Mg), Mn, Ca, Na, K; P(GBPQ); own T",
    "T(GB00), garnet, biotite",
    f"Nested GroupKFold by publication (outer {OUTER_FOLDS} x {REPEATS}, inner {INNER_FOLDS}); "
    "publication-cluster bootstrap CIs; Holm-corrected paired tests",
    "Mean-T guess (no thermometer); bias; linear recalibration on own T; Ridge; RF+XGB",
    f"Decision tree depth <= 3; reliable = within {BAND:g} C of GB00; leaf % in-sample",
    "GB00 has no independent temperature check in S3; thermometers use P(GBPQ), so GBPQ errors "
    "propagate slightly; published calibration limits of the Hbl-Pl thermometers not yet entered; "
    "impossible outputs (outside 300-1100 C) removed and listed in Failed_outputs."]})
rock_cols = ["PubKey", "Source", "Sample", "Rock", "T_GB00", "P_GBPQ"] + list(VERSIONS.values()) + \
            [c for c in df.columns if "__" in c]
with pd.ExcelWriter(OUT / f"{STEP}.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    p1.to_excel(xw, sheet_name="P1_Accuracy_Precision", index=False)
    skill.to_excel(xw, sheet_name="P2_ML_skill", index=False)
    budget.to_excel(xw, sheet_name="P2_Error_budget", index=False)
    shap_df.to_excel(xw, sheet_name="P2_SHAP_features", index=False)
    shap_group.to_excel(xw, sheet_name="P2_SHAP_by_group", index=False)
    perf.to_excel(xw, sheet_name="P3_Correction_ladder", index=False)
    tests.to_excel(xw, sheet_name="P3_Paired_tests", index=False)
    rules.to_excel(xw, sheet_name="P4_Applicability_rules", index=False)
    cv4.to_excel(xw, sheet_name="P4_Rule_quality_AUC", index=False)
    dom4.to_excel(xw, sheet_name="P4_ML_domain", index=False)
    (failed if len(failed) else pd.DataFrame({"Note": ["none"]})).to_excel(
        xw, sheet_name="Failed_outputs", index=False)
    df[rock_cols].to_excel(xw, sheet_name="Rock_level_data", index=False)
log.info("Workbook saved: %s", OUT / f"{STEP}.xlsx")
log.info("STEP 18.3 COMPLETED in %.0f s", time.time() - t0)
