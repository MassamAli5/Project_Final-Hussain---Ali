# -*- coding: utf-8 -*-
"""
STEP 18.6 — ROBUSTNESS CHECKS OF THE MAIN CONCLUSIONS
=====================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).
Needs the outputs of Steps 16.3, 17, 18.2, 18.3 and 18.4. Runtime about 80 minutes (R1).

Do the conclusions of Step 18.4 survive reasonable changes to the analysis?

R1  PERMUTATION TEST of "the method adds information beyond chemistry".
    RF+XGB predicts the reference from chemistry + the method's own value. The method's value
    is then shuffled across rocks (999 times) and the model is refitted with identical folds.
    If the real value carries information, the real MAE is lower than almost all shuffled MAEs.
    Independent of the bootstrap test used in Step 18.4.
R2  REFERENCE UNCERTAINTY. GBPQ and GB00 have their own errors. Random noise of the size of
    that error (P: 0.5 and 1.0 kbar; T: 25 and 50 C) is added to the reference 1000 times and
    all errors are recomputed: do the rankings and the key comparisons hold?
R3  LEAVE-ONE-PUBLICATION-OUT. Each of the 44 publications is removed in turn: does a single
    study drive any conclusion?
R4  DECISION SETTINGS. The verdicts A-D are recomputed for 72 combinations of the CCC threshold
    (0.5/0.6/0.7), significance level (0.01/0.05/0.10), multiple-testing correction (Holm/none),
    rule criterion (AUC CI > 0.5 / and AUC >= 0.65) and the "adds information" test (bootstrap /
    permutation). The main setting must reproduce Step 18.4.
R5  GHPQ CORRECTION LADDER WITH CONTROLS (updates the Step 16.3 ladder with the mean guess and the
    chemistry-only ML of Step 18.4).

OUTPUT  results/Step18_6_Robustness_Checks/  (workbook, log, 4 figures)
"""

# =============================================================================
# 0. IMPORTS
# =============================================================================
import itertools
import logging
import re
import sys
import time
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
OUTS = BASE_DIR / "results"
STEP = "Step18_6_Robustness_Checks"
OUT = OUTS / STEP
FIG = BASE_DIR / "figures" / OUT.name

RANDOM_SEED = 20261219
N_BOOT = 2000            # as Step 18.4 (same seeds -> same p-values)
N_PERM = 999             # R1 permutations per method (smallest p = 0.001, so Holm over 16 can reach 0.05)
N_NOISE = 1000           # R2 noise draws
NOISE_SD = {"P": (0.5, 1.0), "T": (25.0, 50.0)}
N_JOBS = -1
MAIN = dict(CCC=0.6, alpha=0.05, correction="Holm", rule="AUC CI > 0.5", adds="bootstrap")
GRID = dict(CCC=[0.5, 0.6, 0.7], alpha=[0.01, 0.05, 0.10], correction=["Holm", "none"],
            rule=["AUC CI > 0.5", "AUC >= 0.65 and CI > 0.5"], adds=["bootstrap", "permutation"])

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
CHEM = {"16": GRT + ["Pl_XAn"] + HBL + ["T_GB00"],        # same chemistry sets as Steps 16-18.4
        "17": ["Pl_XAn"] + HBL + ["T_GB00"],
        "18.2": GRT + HBL + ["P_GBPQ"],
        "18.3": ["Pl_XAn"] + HBL + ["P_GBPQ"]}
ROCK_SHEET = {"16": ("Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P"),
              "17": ("Step17_PH_Hbl_Barometers", "Rock_level_data"),
              "18.2": ("Step18_2_GrtHbl_Thermometers", "Rock_level_data"),
              "18.3": ("Step18_3_HblPl_Thermometers", "Rock_level_data")}
# method -> (quantity, source step, conventional column, key used in that step)  — order as Step 18.4
METHODS = {
    "GHPQ89": ("P", "16", "P_GHPQ89", "GHPQ89"), "GHPQ90": ("P", "16", "P_GHPQ90", "GHPQ90"),
    "GHPQ00": ("P", "16", "P_GHPQ00", "GHPQ00"), "Hbl-Pl07": ("P", "17", "P_HP07", "Hbl-Pl07"),
    "Hbl-Pl15": ("P", "17", "P_HP15", "Hbl-Pl15"), "Hbl97-P": ("P", "17", "P_Hbl97", "Hbl97"),
    "Grt-Hbl84": ("T", "18.2", "T_84", "Grt-Hbl84"), "Grt-Hbl85Pe": ("T", "18.2", "T_85Pe", "Grt-Hbl85Pe"),
    "Grt-Hbl85Po": ("T", "18.2", "T_85Po", "Grt-Hbl85Po"), "Grt-Hbl90": ("T", "18.2", "T_90", "Grt-Hbl90"),
    "Grt-Hbl00D": ("T", "18.2", "T_00D", "Grt-Hbl00D"), "Grt-Hbl00R": ("T", "18.2", "T_00R", "Grt-Hbl00R"),
    "Hbl-Pl90": ("T", "18.3", "T_HP90", "Hbl-Pl90"), "Hbl-Pl94": ("T", "18.3", "T_HP94", "Hbl-Pl94"),
    "Hbl-Pl21": ("T", "18.3", "T_HP21", "Hbl-Pl21"), "Hbl97-T": ("T", "18.3", "T_Hbl97", "Hbl97"),
}
ORDER = list(METHODS)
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


def pval(d):
    return 2 * stats.norm.sf(abs(d.mean() / d.std(ddof=1)))


def cv_mae(X, y, splits, seed):
    """Out-of-publication MAE of RF+XGB (fixed, mid-grid hyper-parameters) predicting y from X."""
    pred = np.empty(len(y))
    for tr, te in splits:
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=4, max_features=0.66,
                                   random_state=seed, n_jobs=1).fit(X[tr], y[tr])
        xg = XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                          max_depth=2, min_child_weight=5, random_state=seed, n_jobs=1,
                          verbosity=0).fit(X[tr], y[tr])
        pred[te] = 0.5 * (rf.predict(X[te]) + xg.predict(X[te]))
    return np.mean(np.abs(pred - y))


def shuffled_mae(X, y, splits, seed, i):
    Xp = X.copy()
    Xp[:, -1] = np.random.default_rng(seed + 1000 + i).permutation(Xp[:, -1])
    return cv_mae(Xp, y, splits, seed)


def verdict(conv_better, ccc_ok, ml_better, adds, rule_ok):
    if conv_better and ccc_ok:
        return "A"
    if ml_better and adds:
        return "B"
    if rule_ok:
        return "C"
    return "D"


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


# =============================================================================
# 3. LOAD DATA (all predictions as saved by Steps 16.3-18.4)
# =============================================================================
log = setup_logger(OUT, STEP)
t0 = time.time()
log.info("=" * 78)
log.info("STEP 18.6 — ROBUSTNESS CHECKS")
log.info("=" * 78)
s4 = read_s4(S4_FILE)
gsum = s4[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
for c, el in zip(GRT, ["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]):
    s4[c] = s4[el] / gsum
s4["Pl_XAn"] = s4["Pl_Ca"] / (s4["Pl_Ca"] + s4["Pl_Na"] + s4["Pl_K"])
s4["Hbl_XFe"] = s4["Hbl_Fe"] / (s4["Hbl_Fe"] + s4["Hbl_Mg"])
rock = {k: pd.read_excel(wb(st), sheet_name=sh) for k, (st, sh) in ROCK_SHEET.items()}
ctrl = pd.read_excel(wb("Step18_4_Synthesis_All_Methods"), sheet_name="Barometer_controls_rocks")
syn = pd.read_excel(wb("Step18_4_Synthesis_All_Methods"), sheet_name="Synthesis_table").set_index("Method")
flags = pd.read_excel(wb("Step18_4_Synthesis_All_Methods"), sheet_name="Evidence_flags").set_index("Method")
for k, r in list(rock.items()) + [("18.4", ctrl)]:
    assert (r["Sample"].astype(str).values == s4["Sample"].astype(str).values).all(), f"row order {k}"
groups = rock["16"]["PubKey"].to_numpy()
pubs = np.unique(groups)

A = {}   # method -> dict of arrays on the 88 rows
for m, (q, src, col, key) in METHODS.items():
    r = rock[src]
    ref = s4["P_GBPQ" if q == "P" else "T_GB00"].to_numpy(float)
    if q == "P":
        guess = ctrl[f"{m}__Mean-pressure guess"].to_numpy(float)
        chem = ctrl[f"{m}__Chemistry-only ML"].to_numpy(float)
    else:
        guess = r[f"{key}__Mean-temperature guess"].to_numpy(float)
        chem = r[f"{key}__Chemistry-only ML (no thermometer)"].to_numpy(float)
    conv = r[col].to_numpy(float)
    ml = r[f"{key}__ML correction (RF+XGB)"].to_numpy(float)
    ok = np.isfinite(conv) & np.isfinite(ml) & np.isfinite(chem) & np.isfinite(guess)
    A[m] = dict(q=q, src=src, ref=ref, conv=conv, guess=guess, chem=chem, ml=ml, ok=ok)
log.info("Rocks: %d | publications: %d | methods: %d", len(s4), len(pubs), len(A))

# =============================================================================
# 4. R1 — PERMUTATION TEST: DOES THE METHOD'S OWN VALUE ADD INFORMATION?
# =============================================================================
perm_rows, perm_null = [], {}
for k, m in enumerate(ORDER):
    t1 = time.time()
    a = A[m]
    ok = a["ok"] & s4[CHEM[a["src"]]].notna().all(axis=1).to_numpy()
    X = np.column_stack([s4.loc[ok, CHEM[a["src"]]].to_numpy(float), a["conv"][ok]])
    y, g = a["ref"][ok], groups[ok]
    splits = list(GroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(X, y, g))
    obs = cv_mae(X, y, splits, RANDOM_SEED)
    chem_only = cv_mae(X[:, :-1], y, splits, RANDOM_SEED)
    null = np.array(Parallel(n_jobs=N_JOBS)(delayed(shuffled_mae)(X, y, splits, RANDOM_SEED, i)
                                            for i in range(N_PERM)))
    perm_null[m] = null
    guess_mae = np.mean(np.abs(a["guess"][ok] - y))
    perm_rows.append(dict(Method=m, Quantity=a["q"], N=int(ok.sum()), MAE_mean_guess=guess_mae,
                          MAE_with_method=obs, MAE_chemistry_only=chem_only,
                          MAE_shuffled_median=np.median(null),
                          MAE_shuffled_2_5=np.percentile(null, 2.5),
                          Gain_vs_shuffled_pct=100 * (1 - obs / np.median(null)),
                          p_permutation=(1 + np.sum(null <= obs)) / (N_PERM + 1)))
    log.info("R1 %-12s MAE with method %.3f | shuffled median %.3f | p = %.3f  (%.0f s)", m, obs,
             np.median(null), perm_rows[-1]["p_permutation"], time.time() - t1)
perm = pd.DataFrame(perm_rows)
perm["p_permutation_Holm"] = holm(perm["p_permutation"])
perm["Adds_information_perm"] = perm["p_permutation_Holm"] < MAIN["alpha"]
perm["Adds_information_bootstrap_18_4"] = perm["Method"].map(flags["Method_adds_info_beyond_chemistry"])
log.info("R1 — permutation test (%d shuffles, Holm over 16):\n%s", N_PERM,
         perm.round(3).to_string(index=False))

# =============================================================================
# 5. PAIRED BOOTSTRAP TESTS (identical to Step 18.4) — basis for R3/R4
# =============================================================================
tests, mae_main = [], {}
for k, m in enumerate(ORDER):
    a = A[m]
    ok = a["ok"]
    M = np.column_stack([np.abs(a[s][ok] - a["ref"][ok]) for s in ("conv", "guess", "chem", "ml")])
    B = boot_means(groups[ok], M, RANDOM_SEED + k)
    mae = M.mean(0)
    mae_main[m] = mae
    for name, i, j in (("Conventional vs mean guess", 0, 1), ("ML-corrected vs mean guess", 3, 1),
                       ("ML-corrected vs chemistry-only ML", 3, 2)):
        d = B[:, i] - B[:, j]
        tests.append(dict(Method=m, Comparison=name, Difference=mae[i] - mae[j], p_value=pval(d)))
tests = pd.DataFrame(tests)
tests["p_Holm"] = holm(tests["p_value"])

# =============================================================================
# 6. R2 — REFERENCE UNCERTAINTY
# =============================================================================
rng = np.random.default_rng(RANDOM_SEED)
noise_rows, noise_ranges = [], {}
for level in (0, 1):
    draws = {m: [] for m in ORDER}
    for _ in range(N_NOISE):
        eps = {q: rng.normal(0, NOISE_SD[q][level], len(s4)) for q in ("P", "T")}
        for m in ORDER:
            a = A[m]
            ok = a["ok"]
            ref = a["ref"][ok] + eps[a["q"]][ok]
            mae = [np.mean(np.abs(a[s][ok] - ref)) for s in ("conv", "guess", "chem", "ml")]
            draws[m].append(mae)
    for m in ORDER:
        D = np.array(draws[m])
        rel = D[:, 0] / D[:, 1]
        noise_ranges[(m, level)] = np.percentile(rel, [2.5, 97.5])
        sd = NOISE_SD[A[m]["q"]][level]
        noise_rows.append(dict(
            Method=m, Noise_SD=f"{sd:g} {UNIT[A[m]['q']]}",
            RelErr_conventional_main=mae_main[m][0] / mae_main[m][1],
            RelErr_conventional_median=np.median(rel),
            RelErr_conventional_2_5=np.percentile(rel, 2.5), RelErr_conventional_97_5=np.percentile(rel, 97.5),
            Pct_draws_conventional_better_than_guess=100 * np.mean(D[:, 0] < D[:, 1]),
            Pct_draws_ML_better_than_chemistry_only=100 * np.mean(D[:, 3] < D[:, 2]),
            Pct_draws_ML_better_than_guess=100 * np.mean(D[:, 3] < D[:, 1])))
noise = pd.DataFrame(noise_rows)
# rank stability within each quantity
rank_rows = []
for level in (0, 1):
    for q in ("P", "T"):
        ms = [m for m in ORDER if A[m]["q"] == q]
        main_rank = stats.rankdata([mae_main[m][0] / mae_main[m][1] for m in ms])
        sub = noise[noise["Method"].isin(ms) & (noise["Noise_SD"] == f"{NOISE_SD[q][level]:g} {UNIT[q]}")]
        med_rank = stats.rankdata(sub.set_index("Method").loc[ms, "RelErr_conventional_median"])
        rank_rows.append(dict(Quantity=q, Noise_SD=f"{NOISE_SD[q][level]:g} {UNIT[q]}",
                              Spearman_rank_vs_main=stats.spearmanr(main_rank, med_rank)[0],
                              Best_method_main=ms[int(np.argmin(main_rank))],
                              Best_method_with_noise=ms[int(np.argmin(med_rank))]))
ranks = pd.DataFrame(rank_rows)
log.info("R2 — reference uncertainty (%d draws):\n%s", N_NOISE, noise.round(2).to_string(index=False))
log.info("R2 — ranking stability:\n%s", ranks.round(3).to_string(index=False))

# =============================================================================
# 7. R3 — LEAVE-ONE-PUBLICATION-OUT
# =============================================================================
lopo_rows, lopo_ranges = [], {}
for m in ORDER:
    a = A[m]
    ok = a["ok"]
    M = np.column_stack([np.abs(a[s][ok] - a["ref"][ok]) for s in ("conv", "guess", "chem", "ml")])
    g = groups[ok]
    res = []
    for p in np.unique(g):
        keep = g != p
        mae = M[keep].mean(0)
        res.append((p, mae[0] / mae[1], mae[3] / mae[1], mae[3] - mae[2], mae[0] - mae[1]))
    R = pd.DataFrame(res, columns=["Pub", "RelErr_conv", "RelErr_ML", "ML_minus_chem", "Conv_minus_guess"])
    main = mae_main[m]
    infl = R.iloc[(R["RelErr_conv"] - main[0] / main[1]).abs().argmax()]
    lopo_ranges[m] = (R["RelErr_conv"].min(), R["RelErr_conv"].max(), R["RelErr_ML"].min(), R["RelErr_ML"].max())
    lopo_rows.append(dict(
        Method=m, N_publications=len(R), RelErr_conventional_main=main[0] / main[1],
        RelErr_conventional_min=R["RelErr_conv"].min(), RelErr_conventional_max=R["RelErr_conv"].max(),
        RelErr_ML_main=main[3] / main[1], RelErr_ML_min=R["RelErr_ML"].min(), RelErr_ML_max=R["RelErr_ML"].max(),
        Sign_conv_vs_guess_ever_flips=bool((np.sign(R["Conv_minus_guess"]) != np.sign(main[0] - main[1])).any()),
        Sign_ML_vs_chem_ever_flips=bool((np.sign(R["ML_minus_chem"]) != np.sign(main[3] - main[2])).any()),
        Most_influential_publication=infl["Pub"]))
lopo = pd.DataFrame(lopo_rows)
log.info("R3 — leave-one-publication-out:\n%s", lopo.round(3).to_string(index=False))

# =============================================================================
# 8. R4 — VERDICTS UNDER 72 DECISION SETTINGS
# =============================================================================
T = tests.set_index(["Method", "Comparison"])
P = perm.set_index("Method")
keys = list(GRID)
set_rows, vd = [], {m: [] for m in ORDER}
for combo in itertools.product(*GRID.values()):
    s = dict(zip(keys, combo))
    padj = tests["p_Holm"].to_numpy() if s["correction"] == "Holm" else tests["p_value"].to_numpy()
    sig = pd.Series(padj < s["alpha"], index=T.index)
    pp = P["p_permutation_Holm"] if s["correction"] == "Holm" else P["p_permutation"]
    row = dict(s)
    for m in ORDER:
        better = lambda c: bool(sig[(m, c)] and T.loc[(m, c), "Difference"] < 0)
        if s["adds"] == "bootstrap":
            adds = better("ML-corrected vs chemistry-only ML")
        else:
            adds = bool(pp[m] < s["alpha"])
        auc, lo = syn.loc[m, "Rule_AUC"], syn.loc[m, "Rule_AUC_CI_low"]
        rule_ok = bool(lo > 0.5) if s["rule"] == "AUC CI > 0.5" else bool(lo > 0.5 and auc >= 0.65)
        v = verdict(better("Conventional vs mean guess"), syn.loc[m, "CCC_conventional"] >= s["CCC"],
                    better("ML-corrected vs mean guess"), adds, rule_ok)
        row[m] = v
        vd[m].append(v)
    set_rows.append(row)
settings = pd.DataFrame(set_rows)
is_main = np.all([settings[k] == v for k, v in MAIN.items()], axis=0)
main_v = settings.loc[is_main].iloc[0]
for m in ORDER:
    assert main_v[m] == flags.loc[m, "Verdict"], f"main setting does not reproduce Step 18.4 for {m}"
log.info("R4 — main setting reproduces all 16 verdicts of Step 18.4")
stab_rows = []
for m in ORDER:
    c = pd.Series(vd[m]).value_counts(normalize=True) * 100
    stab_rows.append(dict(Method=m, Verdict_18_4=flags.loc[m, "Verdict"],
                          Pct_settings_same_verdict=c.get(flags.loc[m, "Verdict"], 0.0),
                          **{f"Pct_{v}": c.get(v, 0.0) for v in "ABCD"},
                          Best_possible=min(vd[m]), Worst_possible=max(vd[m])))
stab = pd.DataFrame(stab_rows)
log.info("R4 — verdict stability over %d settings:\n%s", len(settings), stab.round(1).to_string(index=False))

# =============================================================================
# 9. R5 — GHPQ CORRECTION LADDER WITH CONTROLS
# =============================================================================
RUNGS = [("Conventional", None), ("Mean-pressure guess", "guess"), ("Chemistry-only ML", "chem"),
         ("Bias correction", "Bias correction"), ("Linear recalibration", "Linear recalibration"),
         ("Ridge (all inputs)", "Ridge (all inputs)"), ("ML correction (RF+XGB)", "ML correction (RF+XGB)")]
lad_rows = []
for k, m in enumerate(["GHPQ89", "GHPQ90", "GHPQ00"]):
    a = A[m]
    cols = []
    for name, c in RUNGS:
        if c is None:
            cols.append(a["conv"])
        elif c in ("guess", "chem"):
            cols.append(a[c])
        else:
            cols.append(rock["16"][f"{m}__{c}"].to_numpy(float))
    ok = np.all([np.isfinite(c) for c in cols], axis=0)
    M = np.column_stack([np.abs(c[ok] - a["ref"][ok]) for c in cols])
    B = boot_means(groups[ok], M, RANDOM_SEED + 100 + k)
    for j, (name, _) in enumerate(RUNGS):
        lad_rows.append(dict(Version=m, Method=name, N=int(ok.sum()), MAE=M[:, j].mean(),
                             MAE_CI_low=np.percentile(B[:, j], 2.5), MAE_CI_high=np.percentile(B[:, j], 97.5),
                             Within_1kbar_pct=100 * np.mean(M[:, j] <= 1.0)))
ladder = pd.DataFrame(lad_rows)
log.info("R5 — GHPQ ladder with controls:\n%s", ladder.round(2).to_string(index=False))

# =============================================================================
# 10. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
yy = np.arange(len(ORDER))[::-1]
n_P = sum(A[m]["q"] == "P" for m in ORDER)

# Fig 1 — permutation test (MAE relative to mean guess, so P and T share one axis)
fig, ax = plt.subplots(figsize=(11, 8.5))
for y_, m in zip(yy, ORDER):
    r = perm.set_index("Method").loc[m]
    null = perm_null[m] / r["MAE_mean_guess"]
    ax.boxplot(null, positions=[y_], orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#d5d8dc", edgecolor="0.4"), medianprops=dict(color="0.3"),
               whiskerprops=dict(color="0.4"), capprops=dict(color="0.4"))
    sig = r["p_permutation_Holm"] < 0.05
    ax.scatter(r["MAE_with_method"] / r["MAE_mean_guess"], y_, s=90, zorder=3,
               color="#1e8449" if sig else "#c0392b", edgecolor="k", marker="D")
    ax.text(1.03, y_, f"p = {r['p_permutation']:.3f} (Holm {r['p_permutation_Holm']:.2f})",
            va="center", fontsize=9)
ax.axvline(1, color="0.3", ls="--", lw=1)
ax.axhline(yy[n_P - 1] - 0.5, color="k", lw=0.8)
ax.set_yticks(yy)
ax.set_yticklabels(ORDER, fontsize=10)
ax.set_xlim(0.35, 1.3)
ax.set_ylim(-2.3, len(ORDER) - 0.4)
ax.set_xlabel("MAE of RF+XGB / MAE of mean guess  (lower = better)")
ax.set_title("R1  Does the method's own value add information beyond chemistry?")
ax.legend(handles=[Patch(fc="#d5d8dc", ec="0.4", label=f"Method value shuffled ({N_PERM}\u00d7)"),
                   plt.Line2D([], [], marker="D", ls="", color="#1e8449", mec="k", ms=8,
                              label="Real value, significant (Holm p < 0.05)"),
                   plt.Line2D([], [], marker="D", ls="", color="#c0392b", mec="k", ms=8,
                              label="Real value, not significant")],
          fontsize=9, loc="lower center", ncol=3)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
save(fig, "Fig1_permutation_test")

# Fig 2 — LOPO and reference-noise ranges of the relative error
fig, axes = plt.subplots(1, 2, figsize=(15, 8.5), sharey=True)
for ax, title, kind in ((axes[0], "(a) Leave one publication out", "lopo"),
                        (axes[1], "(b) Noise added to the reference", "noise")):
    for y_, m in zip(yy, ORDER):
        main = mae_main[m][0] / mae_main[m][1]
        if kind == "lopo":
            lo, hi, mlo, mhi = lopo_ranges[m]
            ax.plot([mlo, mhi], [y_ - 0.17] * 2, color="#e67e22", lw=5, solid_capstyle="butt", alpha=0.8)
            ax.scatter(mae_main[m][3] / mae_main[m][1], y_ - 0.17, color="#e67e22", edgecolor="k", s=35, zorder=3)
            ax.plot([lo, hi], [y_ + 0.17] * 2, color="#1f618d", lw=5, solid_capstyle="butt", alpha=0.8)
            ax.scatter(main, y_ + 0.17, color="#1f618d", edgecolor="k", s=35, zorder=3)
        else:
            for lev, off, colr in ((0, 0.17, "#5dade2"), (1, -0.17, "#1a5276")):
                lo, hi = noise_ranges[(m, lev)]
                ax.plot([lo, hi], [y_ + off] * 2, color=colr, lw=5, solid_capstyle="butt")
            ax.scatter(main, y_, color="white", edgecolor="k", s=45, zorder=3)
    ax.axvline(1, color="#c0392b", ls="--", lw=1.2)
    ax.axhline(yy[n_P - 1] - 0.5, color="k", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("Relative error (MAE / mean-guess MAE)")
    ax.grid(axis="x", alpha=0.3)
axes[0].set_yticks(yy)
axes[0].set_yticklabels(ORDER, fontsize=10)
axes[0].legend(handles=[Patch(color="#1f618d", label="Conventional: range over 44 removals"),
                        Patch(color="#e67e22", label="ML-corrected: range over 44 removals")],
               fontsize=9, loc="lower right")
axes[1].legend(handles=[Patch(color="#5dade2", label="95% range, noise 0.5 kbar / 25 \u00b0C"),
                        Patch(color="#1a5276", label="95% range, noise 1.0 kbar / 50 \u00b0C"),
                        plt.Line2D([], [], marker="o", ls="", mfc="white", mec="k", label="Main result")],
               fontsize=9, loc="lower right")
fig.suptitle("R2-R3  Are the errors stable? (red line = mean guess)", fontsize=13, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.96))
save(fig, "Fig2_publication_and_reference_noise")

# Fig 3 — verdict stability
fig, ax = plt.subplots(figsize=(12, 8.5))
S = stab.set_index("Method").loc[ORDER]
left = np.zeros(len(ORDER))
for v in "ABCD":
    w = S[f"Pct_{v}"].to_numpy(float)
    ax.barh(yy, w, left=left, color=VERDICT_COLORS[v], edgecolor="white", height=0.7, label=VERDICT_TEXT[v])
    for y_, l_, w_ in zip(yy, left, w):
        if w_ >= 8:
            ax.text(l_ + w_ / 2, y_, f"{w_:.0f}%", ha="center", va="center", color="white", fontsize=8.5,
                    weight="bold")
    left += w
ax.set_yticks(yy)
ax.set_yticklabels([f"{m}  [{S.loc[m, 'Verdict_18_4']}]" for m in ORDER], fontsize=10)
ax.axhline(yy[n_P - 1] - 0.5, color="k", lw=0.8)
ax.set_xlim(0, 100)
ax.set_ylim(-2.4, len(ORDER) - 0.4)
ax.set_xlabel(f"Share of the {len(settings)} decision settings (%)   [verdict in Step 18.4]")
ax.set_title("R4  How stable are the verdicts when the decision thresholds change?")
ax.legend(fontsize=9, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout()
save(fig, "Fig3_verdict_stability")

# Fig 4 — GHPQ ladder with controls
RCOL = {"Conventional": "#7f8c8d", "Mean-pressure guess": "#ffffff", "Chemistry-only ML": "#f5cba7",
        "Bias correction": "#aed6f1", "Linear recalibration": "#5dade2", "Ridge (all inputs)": "#2874a6",
        "ML correction (RF+XGB)": "#e67e22"}
fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
xmax = ladder["MAE_CI_high"].max() * 1.22
for ax, m in zip(axes, ["GHPQ89", "GHPQ90", "GHPQ00"]):
    d = ladder[ladder["Version"] == m].set_index("Method").loc[[n for n, _ in RUNGS]]
    yv = np.arange(len(RUNGS))[::-1]
    ax.barh(yv, d["MAE"], color=[RCOL[n] for n in d.index], edgecolor="k", lw=0.6,
            hatch=None, height=0.7)
    ax.errorbar(d["MAE"], yv, xerr=[d["MAE"] - d["MAE_CI_low"], d["MAE_CI_high"] - d["MAE"]],
                fmt="none", ecolor="k", capsize=3, lw=1)
    for y_, (v, hi) in zip(yv, zip(d["MAE"], d["MAE_CI_high"])):
        ax.text(hi + xmax * 0.03, y_, f"{v:.2f}", va="center", fontsize=9,
                bbox=dict(fc="white", ec="none", pad=0.5))
    g_ = d.loc["Mean-pressure guess", "MAE"]
    ax.axvline(g_, color="#c0392b", ls="--", lw=1.2)
    ax.set_xlim(0, xmax)
    ax.set_title(f"{m}  (n = {int(d['N'].iloc[0])})")
    ax.set_xlabel("MAE vs GBPQ (kbar)")
    ax.grid(axis="x", alpha=0.3)
axes[0].set_yticks(np.arange(len(RUNGS))[::-1])
axes[0].set_yticklabels([n for n, _ in RUNGS], fontsize=10)
fig.suptitle("R5  GHPQ correction ladder with controls (red line = mean guess; bars = 95% cluster CI)",
             fontsize=13, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "Fig4_GHPQ_ladder_with_controls")
log.info("Figures saved: %s", FIG)

# =============================================================================
# 11. FINDINGS AND WORKBOOK
# =============================================================================
findings = []
sig_perm = perm.loc[perm["Adds_information_perm"], "Method"].tolist()
findings.append(f"R1: the method's own value adds significant information beyond chemistry (permutation, "
                f"Holm p < 0.05) for: {', '.join(sig_perm) if sig_perm else 'none'}.")
for _, r in perm.iterrows():
    findings.append(f"R1 {r['Method']}: MAE with method {r['MAE_with_method']:.2f} vs shuffled "
                    f"{r['MAE_shuffled_median']:.2f} {UNIT[r['Quantity']]} (gain {r['Gain_vs_shuffled_pct']:.0f}%, "
                    f"p = {r['p_permutation']:.3f}, Holm {r['p_permutation_Holm']:.3f}).")
for _, r in ranks.iterrows():
    findings.append(f"R2 {r['Quantity']} with noise {r['Noise_SD']}: ranking vs main rho = "
                    f"{r['Spearman_rank_vs_main']:.2f}; best method {r['Best_method_with_noise']} "
                    f"(main {r['Best_method_main']}).")
flip = lopo.loc[lopo["Sign_conv_vs_guess_ever_flips"] | lopo["Sign_ML_vs_chem_ever_flips"], "Method"].tolist()
findings.append(f"R3: removing one publication changes the sign of a key comparison for: "
                f"{', '.join(flip) if flip else 'none'}.")
for _, r in stab.iterrows():
    findings.append(f"R4 {r['Method']}: verdict {r['Verdict_18_4']} kept in {r['Pct_settings_same_verdict']:.0f}% "
                    f"of settings (range {r['Best_possible']}-{r['Worst_possible']}).")
for f in findings:
    log.info("FINDING: %s", f)
readme = pd.DataFrame({"Item": ["Purpose", "R1", "R2", "R3", "R4", "R5", "Note"], "Description": [
    "Robustness of the Step 18.4 conclusions",
    f"Permutation test: method value shuffled {N_PERM} times; RF+XGB with fixed mid-grid settings and "
    "identical 5-fold publication-grouped splits; p = (1 + #shuffled <= real) / (N + 1); Holm over 16",
    f"Gaussian noise added to the reference ({N_NOISE} draws; P 0.5/1.0 kbar, T 25/50 C); predictions kept "
    "fixed, errors recomputed",
    "Each publication removed in turn; range of relative errors; sign flips of key comparisons",
    f"{len(settings)} combinations of CCC threshold, alpha, correction, rule criterion, adds-information test; "
    "main setting reproduces Step 18.4",
    "Step 16.3 ladder plus mean guess and chemistry-only ML (Step 18.4 controls)",
    "R2 keeps the ML models trained on the original reference: it tests the evaluation, not re-training"]})
with pd.ExcelWriter(OUT / f"{STEP}.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    perm.to_excel(xw, sheet_name="R1_Permutation_test", index=False)
    noise.to_excel(xw, sheet_name="R2_Reference_noise", index=False)
    ranks.to_excel(xw, sheet_name="R2_Rank_stability", index=False)
    lopo.to_excel(xw, sheet_name="R3_Leave_one_pub_out", index=False)
    stab.to_excel(xw, sheet_name="R4_Verdict_stability", index=False)
    settings.to_excel(xw, sheet_name="R4_All_settings", index=False)
    ladder.to_excel(xw, sheet_name="R5_GHPQ_ladder_controls", index=False)
log.info("Workbook saved: %s", OUT / f"{STEP}.xlsx")
log.info("STEP 18.6 COMPLETED in %.0f s", time.time() - t0)
