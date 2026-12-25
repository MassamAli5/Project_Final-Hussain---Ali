# -*- coding: utf-8 -*-
"""
STEP 16.4 — PART 4: GEOLOGICAL APPLICABILITY OF GHPQ89, GHPQ90 AND GHPQ00
=======================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).

Question
--------
For which rocks can each GHPQ version (average, at T GB00) be trusted as
published? A rock is "reliable" for a version when |P(GHPQ) - P(GBPQ)| is
within RELIABLE_KBAR (default 1 kbar).

Method
------
1. A shallow decision tree (depth <= 3) learns, from mineral chemistry,
   T(GB00) and the GHPQ pressure, which rocks are reliable. Shallow trees
   give readable rules ("reliable when An(Pl) <= 0.45 and ...").
   Only inputs available when the barometer is used are allowed
   (no GBPQ, no biotite).
2. The rules are tested out-of-publication (GroupKFold by publication,
   outer 5 folds x 3 repeats, inner 4 folds to choose depth / leaf size):
   AUC and balanced accuracy against chance (0.5).
3. The ML-derived applicability domain is compared with the PUBLISHED
   calibration limits (P-T range + composition criteria of the original
   papers): which one better separates good from bad estimates?
4. The final tree is fitted on all rocks and written out as rules.

OUTPUT  results/Step16_4_GHPQ_Applicability/  (workbook, log, figures)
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
OUT = BASE_DIR / "results" / "Step16_4_GHPQ_Applicability"
FIG = BASE_DIR / "figures" / OUT.name

RANDOM_SEED = 20261219
N_BOOT = 2000
OUTER_FOLDS, INNER_FOLDS, REPEATS = 5, 4, 3
RELIABLE_KBAR = 1.0            # |GHPQ - GBPQ| <= this -> reliable
PLAUSIBLE_P = (0.0, 25.0)
TREE_GRID = {"max_depth": [1, 2, 3], "min_samples_leaf": [6, 10, 15]}

VERSIONS = {"GHPQ89": "P_GHPQ89", "GHPQ90": "P_GHPQ90", "GHPQ00": "P_GHPQ00"}
COLORS = {"GHPQ89": "#d1495b", "GHPQ90": "#2e86ab", "GHPQ00": "#3b9c5a"}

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
FEATURES = {   # column -> readable name used in rules and figures
    "Grt_XAlm": "Alm(Grt)", "Grt_XPrp": "Prp(Grt)", "Grt_XGrs": "Grs(Grt)",
    "Grt_XSps": "Sps(Grt)", "Pl_XAn": "An(Pl)",
    "Hbl_Si": "Si(Hbl)", "Hbl_Al": "Al(Hbl)", "Hbl_Ti": "Ti(Hbl)",
    "Hbl_XFe": "Fe/(Fe+Mg)(Hbl)", "Hbl_Mn": "Mn(Hbl)", "Hbl_Ca": "Ca(Hbl)",
    "Hbl_Na": "Na(Hbl)", "Hbl_K": "K(Hbl)", "T_GB00": "T(GB00)", "P_version": "P(GHPQ)",
}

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


def cluster_weights(groups, rng):
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    return np.bincount(rng.integers(0, G, G), minlength=G)[inv].astype(float)


def tuned_tree(X, y, g, seed, n_splits):
    gs = GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=seed),
                      TREE_GRID, cv=GroupKFold(n_splits=n_splits), scoring="roc_auc")
    gs.fit(X, y, groups=g)
    return gs.best_estimator_, gs.best_params_


def leaf_rules(tree, names, X, y, abs_err):
    """One row per leaf: the path of conditions and how good the rocks are."""
    t = tree.tree_
    rows = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            idx = tree.apply(X) == node
            rows.append(dict(Rule=" AND ".join(conds) if conds else "all rocks",
                             N=int(idx.sum()),
                             Pct_reliable=100 * y[idx].mean() if idx.any() else np.nan,
                             MAE_kbar=abs_err[idx].mean() if idx.any() else np.nan,
                             Predicted=("RELIABLE" if t.value[node][0][1] > t.value[node][0][0]
                                        else "NOT reliable")))
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {thr:.3g}"])
        walk(t.children_right[node], conds + [f"{f} > {thr:.3g}"])

    walk(0, [])
    return pd.DataFrame(rows)


def domain_stats(mask, ok, abs_err):
    m = mask & ok
    return dict(N=int(m.sum()),
                Pct_within=100 * np.mean(abs_err[m] <= RELIABLE_KBAR) if m.any() else np.nan,
                MAE=abs_err[m].mean() if m.any() else np.nan)


# =============================================================================
# 3. LOAD DATA
# =============================================================================
STEP = "Step16_4_GHPQ_Applicability"
log = setup_logger(OUT, STEP)
t0 = time.time()
log.info("=" * 78)
log.info("STEP 16.4 — PART 4: WHEN CAN EACH GHPQ VERSION BE TRUSTED? (reliable = within %.1f kbar)",
         RELIABLE_KBAR)
log.info("=" * 78)

df = read_s4(S4_FILE)
df["PubKey"] = assign_publication_keys(df["Source"])
gsum = df[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
df["Grt_XAlm"], df["Grt_XPrp"] = df["Grt_Fe"] / gsum, df["Grt_Mg"] / gsum
df["Grt_XGrs"], df["Grt_XSps"] = df["Grt_Ca"] / gsum, df["Grt_Mn"] / gsum
df["Pl_XAn"] = df["Pl_Ca"] / (df["Pl_Ca"] + df["Pl_Na"] + df["Pl_K"])
df["Hbl_XFe"] = df["Hbl_Fe"] / (df["Hbl_Fe"] + df["Hbl_Mg"])
df["Hbl_CaNaK"] = df["Hbl_Ca"] + df["Hbl_Na"] + df["Hbl_K"]
for col in VERSIONS.values():
    bad = df[col].notna() & ~df[col].between(*PLAUSIBLE_P)
    df.loc[bad, col] = np.nan
groups_all = df["PubKey"].to_numpy()
names = list(FEATURES.values())
log.info("Rocks: %d | publications: %d", len(df), df["PubKey"].nunique())

# =============================================================================
# 4. LEARN AND TEST APPLICABILITY RULES
# =============================================================================
cv_rows, domain_rows, all_rules, params_rows = [], [], [], []
final_trees, oof_store = {}, {}
for k, (v, col) in enumerate(VERSIONS.items()):
    t1 = time.time()
    df["P_version"] = df[col]
    ok = df[col].notna().to_numpy()
    X = df.loc[ok, list(FEATURES)].to_numpy(float)
    abs_err = (df.loc[ok, col] - df.loc[ok, "P_GBPQ"]).abs().to_numpy(float)
    y = (abs_err <= RELIABLE_KBAR).astype(int)
    g = groups_all[ok]

    # out-of-publication probability of "reliable"
    prob = np.zeros((REPEATS, len(y)))
    for rep in range(REPEATS):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_SEED + rep)
        for tr, te in outer.split(X, y, g):
            assert not set(g[tr]) & set(g[te]), "publication leakage"
            tree, p = tuned_tree(X[tr], y[tr], g[tr], RANDOM_SEED + rep, INNER_FOLDS)
            prob[rep, te] = tree.predict_proba(X[te])[:, 1]
            params_rows.append(dict(Version=v, Repeat=rep + 1, **p))
    prob = prob.mean(0)
    pred = (prob >= 0.5).astype(int)
    oof_store[v] = (ok, prob, pred, abs_err, y)

    auc = roc_auc_score(y, prob)
    bacc = balanced_accuracy_score(y, pred)
    rng = np.random.default_rng(RANDOM_SEED + k)
    boot = []
    for _ in range(N_BOOT):
        w = cluster_weights(g, rng)
        if len(set(y[w > 0])) == 2:
            boot.append(roc_auc_score(y, prob, sample_weight=w))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    cv_rows.append(dict(Version=v, N=len(y), N_publications=len(set(g)),
                        Pct_reliable_overall=100 * y.mean(), AUC=auc, AUC_CI_low=lo,
                        AUC_CI_high=hi, Balanced_accuracy=bacc,
                        Better_than_chance=bool(lo > 0.5)))

    # published calibration domain vs ML domain (both on the same rocks)
    pmin, pmax, tmin, tmax = CALIB_PT[v]
    sub = df.loc[ok]
    in_pub = (sub["P_GBPQ"].between(pmin, pmax) & sub["T_GB00"].between(tmin, tmax)).to_numpy().copy()
    for f, lo_, hi_ in CALIB_COMP[v]:
        in_pub &= sub[f].between(lo_, hi_).to_numpy()
    allok = np.ones(len(y), bool)
    for lab, mask in (("All rocks", allok),
                      ("Inside PUBLISHED calibration limits", in_pub),
                      ("Outside published limits", ~in_pub),
                      ("ML: predicted reliable (out-of-publication)", pred == 1),
                      ("ML: predicted NOT reliable", pred == 0)):
        domain_rows.append(dict(Version=v, Domain=lab, **domain_stats(mask, allok, abs_err)))

    # final tree on all rocks -> rules
    tree, p = tuned_tree(X, y, g, RANDOM_SEED, OUTER_FOLDS)
    final_trees[v] = tree
    rules = leaf_rules(tree, names, X, y, abs_err)
    rules.insert(0, "Version", v)
    rules["Tree_depth"], rules["Min_leaf"] = p["max_depth"], p["min_samples_leaf"]
    all_rules.append(rules)
    log.info("%s: %.0f%% reliable | out-of-publication AUC %.2f (CI %.2f-%.2f) | %.0f s",
             v, 100 * y.mean(), auc, lo, hi, time.time() - t1)

cv = pd.DataFrame(cv_rows)
domains = pd.DataFrame(domain_rows)
rules = pd.concat(all_rules, ignore_index=True)
log.info("Rule quality (out-of-publication):\n%s", cv.round(3).to_string(index=False))
log.info("Published limits vs ML-derived domain:\n%s", domains.round(2).to_string(index=False))
log.info("Applicability rules (final trees):\n%s", rules.round(2).to_string(index=False))

# =============================================================================
# 5. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
vers = list(VERSIONS)

# Fig 10 — the decision trees (the rules)
fig, axes = plt.subplots(1, 3, figsize=(34, 9))
for ax, v in zip(axes, vers):
    plot_tree(final_trees[v], feature_names=names, class_names=["not reliable", "reliable"],
              filled=True, rounded=True, impurity=False, proportion=False, fontsize=8, ax=ax)
    c = cv.set_index("Version").loc[v]
    ax.set_title(f"{v}  (reliable = within \u00b1{RELIABLE_KBAR:g} kbar of GBPQ; "
                 f"AUC {c['AUC']:.2f})", fontsize=13)
fig.suptitle("Part 4 \u2014 Data-driven applicability rules for the GHPQ barometers "
             "(decision trees)", fontsize=16, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig10_applicability_trees.{ext}", dpi=300)
plt.close(fig)

# Fig 11 — error against the most important rule variable of each version
fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
for ax, v in zip(axes, vers):
    tree = final_trees[v]
    ok, prob, pred, abs_err, y = oof_store[v]
    j = tree.tree_.feature[0]
    if j < 0:
        ax.text(0.5, 0.5, "no split found", ha="center", transform=ax.transAxes)
        continue
    x = df.loc[ok, list(FEATURES)[j]].to_numpy(float)
    ax.scatter(x[y == 1], abs_err[y == 1], s=34, color=COLORS[v], edgecolor="white", lw=0.5,
               label=f"within \u00b1{RELIABLE_KBAR:g} kbar")
    ax.scatter(x[y == 0], abs_err[y == 0], s=34, color="0.6", edgecolor="white", lw=0.5,
               label=f"outside \u00b1{RELIABLE_KBAR:g} kbar")
    ax.axhline(RELIABLE_KBAR, color="k", ls=":", lw=1.2)
    ax.axvline(tree.tree_.threshold[0], color="#c0392b", ls="--", lw=1.5,
               label=f"rule threshold {names[j]} = {tree.tree_.threshold[0]:.3g}")
    ax.set(xlabel=names[j], ylabel="|P GHPQ \u2212 P GBPQ| (kbar)", title=v)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
fig.suptitle("Part 4 \u2014 Pressure error against the first rule variable", fontsize=15,
             weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig11_error_vs_rule_variable.{ext}", dpi=300)
plt.close(fig)

# Fig 12 — published limits vs ML domain: % reliable and MAE
order = ["All rocks", "Inside PUBLISHED calibration limits",
         "ML: predicted reliable (out-of-publication)", "ML: predicted NOT reliable"]
short = ["All rocks", "Inside published\nlimits", "ML: reliable", "ML: not reliable"]
dcol = ["#bdc3c7", "#5d6d7e", "#e67e22", "#f5cba7"]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
for ax, metric, ylab in ((axes[0], "Pct_within", f"Rocks within \u00b1{RELIABLE_KBAR:g} kbar (%)"),
                         (axes[1], "MAE", "MAE against GBPQ (kbar)")):
    w = 0.2
    for i, dname in enumerate(order):
        d = domains[domains["Domain"] == dname].set_index("Version").loc[vers]
        x = np.arange(len(vers)) + (i - 1.5) * w
        ax.bar(x, d[metric], w, color=dcol[i], edgecolor="k", lw=0.4, label=short[i].replace("\n", " "))
        for xx, val, n in zip(x, d[metric], d["N"]):
            ax.text(xx, val, f"n={n}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(vers)))
    ax.set_xticklabels(vers, fontsize=12)
    ax.set_ylabel(ylab)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=9)
axes[0].set_title("(a) Share of reliable estimates")
axes[1].set_title("(b) Accuracy in each domain")
fig.suptitle("Part 4 \u2014 Do published calibration limits or ML rules better identify reliable "
             "estimates?", fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig12_published_limits_vs_ML_domain.{ext}", dpi=300)
plt.close(fig)
log.info("Figures saved: %s", FIG)

# =============================================================================
# 6. KEY FINDINGS AND WORKBOOK
# =============================================================================
findings = []
D = domains.set_index(["Version", "Domain"])
for v in vers:
    c = cv.set_index("Version").loc[v]
    a = D.loc[(v, "All rocks")]
    pub = D.loc[(v, "Inside PUBLISHED calibration limits")]
    mlr = D.loc[(v, "ML: predicted reliable (out-of-publication)")]
    best_leaf = rules[(rules["Version"] == v) & (rules["Predicted"] == "RELIABLE")] \
        .sort_values("Pct_reliable", ascending=False)
    rule_txt = (f"best rule: {best_leaf.iloc[0]['Rule']} ({best_leaf.iloc[0]['Pct_reliable']:.0f}% "
                f"reliable, n={int(best_leaf.iloc[0]['N'])}; in-sample)") if len(best_leaf) else "no reliable leaf"
    findings.append(
        f"{v}: {a['Pct_within']:.0f}% of all rocks within {RELIABLE_KBAR:g} kbar; inside the "
        f"published limits {pub['Pct_within']:.0f}% (n={int(pub['N'])}); in the ML-predicted reliable "
        f"domain {mlr['Pct_within']:.0f}% (n={int(mlr['N'])}). Rule AUC {c['AUC']:.2f} "
        f"(CI {c['AUC_CI_low']:.2f}-{c['AUC_CI_high']:.2f}"
        f"{', better than chance' if c['Better_than_chance'] else ', NOT better than chance'}); "
        f"{rule_txt}.")
for f in findings:
    log.info("FINDING: %s", f)

readme = pd.DataFrame({"Item": [
    "Question", "Reliable", "Inputs", "Model", "Validation", "Comparison", "Caveats"],
    "Description": [
    "For which rocks can GHPQ89, GHPQ90 and GHPQ00 (averages, at T GB00) be trusted?",
    f"|P(GHPQ) - P(GBPQ)| <= {RELIABLE_KBAR} kbar",
    "Garnet Alm, Prp, Grs, Sps; Pl An; Hbl Si, Al, Ti, Fe/(Fe+Mg), Mn, Ca, Na, K; T(GB00); "
    "the GHPQ pressure (no GBPQ, no biotite)",
    "Decision tree (depth 1-3, class-balanced), tuned by inner GroupKFold",
    f"Out-of-publication: GroupKFold {OUTER_FOLDS} x {REPEATS} repeats; AUC with "
    "publication-cluster bootstrap CI",
    "Published calibration limits (P-T range + composition criteria) vs ML-predicted domain",
    "88 rocks / 44 publications: rules are indicative; thresholds should be checked on new data. "
    "Leaf percentages in Applicability_rules are in-sample (optimistic); the out-of-publication "
    "numbers are in Rule_quality_AUC and Published_vs_ML_domain. "
    "Published P range is tested with P(GBPQ)."]})
xlsx = OUT / f"{STEP}.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    rules.to_excel(xw, sheet_name="Applicability_rules", index=False)
    cv.to_excel(xw, sheet_name="Rule_quality_AUC", index=False)
    domains.to_excel(xw, sheet_name="Published_vs_ML_domain", index=False)
    pd.DataFrame(params_rows).to_excel(xw, sheet_name="Chosen_tree_settings", index=False)
log.info("Workbook saved: %s", xlsx)
log.info("STEP 16.4 COMPLETED in %.0f s", time.time() - t0)
