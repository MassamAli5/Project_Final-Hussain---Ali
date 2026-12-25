# -*- coding: utf-8 -*-
"""
STEP 18.7 — APPLICABILITY OF THE GEOTHERMOBAROMETERS BY LITHOLOGY
==================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).
Needs the rock-level outputs of Steps 16.3, 17, 18.2 and 18.3 (no ML is retrained here),
plus Step 18.4 (verdict classes) and Step 18.5 (calibration type).

QUESTION  Does the performance of each geothermobarometer depend on the rock type
          (lithology) it is applied to, before and after ML correction?

LITHOLOGY GROUPS (Table S4, column "Rock"; ten rock types merged into three groups)
    Metabasic               amphibolite, mafic granulite
    Metapelitic             metapelite, metasemipelite
    Calc-silicate & other   calcic schist, calcsilicate, calcareous metapelite,
                            calcareous gneiss, charnockite, tonalitic gneiss
    The third group is small (few publications): its results are reported as indicative.

PART 1  Performance of all 16 methods in each group, conventional and ML-corrected:
        bias, MAE, CCC, % within +/-1 kbar or +/-50 C, and the relative error
        (MAE / MAE of the mean guess; < 1 = better than guessing the average).
        95 % CIs from a publication-cluster bootstrap (2000 resamples).
        Benchmark ("mean guess"), always from the OTHER publications (leave-one-publication-out):
          All rocks column  : mean reference P or T of all other publications;
          lithology columns : mean reference P or T of the SAME lithology in the other publications
                              (lithology-aware guess). This is the stricter test: a method is only
                              useful in, e.g., metapelites if it beats simply knowing that the rock
                              is a metapelite. The lithology-blind relative error is also reported.
        ML-corrected values are the saved out-of-publication predictions of Steps 16.3-18.3.
PART 2  Does lithology matter? Metabasic vs metapelitic difference in MAE and in bias, with a
        publication-cluster bootstrap CI and p-value; Holm correction over the 16 methods.
PART 3  Context: reference P-T of each group (lithology is linked to P-T and to mineral
        chemistry, so a lithology effect may partly be a composition or P-T effect) and the
        calibration type of each method (Step 18.5); the rock types each method was
        calibrated on are listed for verification against the original papers.

OUTPUT  results/Step18_7_Lithology_Applicability/  (workbook, log, 3 figures)
"""

# =============================================================================
# 0. IMPORTS
# =============================================================================
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
OUTS = BASE_DIR / "results"
STEP = "Step18_7_Lithology_Applicability"
OUT = OUTS / STEP
FIG = BASE_DIR / "figures" / OUT.name
for _d in (OUT, FIG, LOG_DIR): _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 20261219
N_BOOT = 2000
MIN_PUBS = 5          # fewer publications in a group -> result flagged "indicative"
BAND = {"P": 1.0, "T": 50.0}
UNIT = {"P": "kbar", "T": "\u00b0C"}
REF = {"P": "P_GBPQ", "T": "T_GB00"}
ML_COL = "ML correction (RF+XGB)"

LITHO_GROUPS = {
    "amphibolite": "Metabasic", "mafic granulite": "Metabasic",
    "metapelite": "Metapelitic", "metasemipelite": "Metapelitic",
    "calcic schist": "Calc-silicate & other", "calcsilicate": "Calc-silicate & other",
    "calcareous metapelite": "Calc-silicate & other", "calcareous gneiss": "Calc-silicate & other",
    "charnockite": "Calc-silicate & other", "tonalitic gneiss": "Calc-silicate & other",
}
GROUPS = ["Metabasic", "Metapelitic", "Calc-silicate & other"]
COLS = ["All rocks"] + GROUPS
GROUP_COLORS = {"Metabasic": "#2e7d32", "Metapelitic": "#8e44ad", "Calc-silicate & other": "#d68910"}


def wb(step):
    return OUTS / step / f"{step}.xlsx"


# method -> (quantity, step workbook, rock-level sheet, conventional column, key used in that step)
METHODS = {
    "GHPQ89":      ("P", "Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ89", "GHPQ89"),
    "GHPQ90":      ("P", "Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ90", "GHPQ90"),
    "GHPQ00":      ("P", "Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P", "P_GHPQ00", "GHPQ00"),
    "Hbl-Pl07":    ("P", "Step17_PH_Hbl_Barometers", "Rock_level_data", "P_HP07", "Hbl-Pl07"),
    "Hbl-Pl15":    ("P", "Step17_PH_Hbl_Barometers", "Rock_level_data", "P_HP15", "Hbl-Pl15"),
    "Hbl97-P":     ("P", "Step17_PH_Hbl_Barometers", "Rock_level_data", "P_Hbl97", "Hbl97"),
    "Grt-Hbl84":   ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_84", "Grt-Hbl84"),
    "Grt-Hbl85Pe": ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_85Pe", "Grt-Hbl85Pe"),
    "Grt-Hbl85Po": ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_85Po", "Grt-Hbl85Po"),
    "Grt-Hbl90":   ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_90", "Grt-Hbl90"),
    "Grt-Hbl00D":  ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_00D", "Grt-Hbl00D"),
    "Grt-Hbl00R":  ("T", "Step18_2_GrtHbl_Thermometers", "Rock_level_data", "T_00R", "Grt-Hbl00R"),
    "Hbl-Pl90":    ("T", "Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP90", "Hbl-Pl90"),
    "Hbl-Pl94":    ("T", "Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP94", "Hbl-Pl94"),
    "Hbl-Pl21":    ("T", "Step18_3_HblPl_Thermometers", "Rock_level_data", "T_HP21", "Hbl-Pl21"),
    "Hbl97-T":     ("T", "Step18_3_HblPl_Thermometers", "Rock_level_data", "T_Hbl97", "Hbl97"),
}

# logging
log = logging.getLogger(STEP)
log.setLevel(logging.INFO)
log.handlers.clear()
fmt = logging.Formatter("%(asctime)s | %(message)s")
for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_DIR / f"{STEP}.log", "w", "utf-8")):
    h.setFormatter(fmt)
    log.addHandler(h)
log.info("STEP 18.7 — lithology applicability")

# =============================================================================
# 2. HELPERS
# =============================================================================


def ccc(x, y):
    if len(x) < 3:
        return np.nan
    mx, my = x.mean(), y.mean()
    return 2 * np.mean((x - mx) * (y - my)) / (x.var() + y.var() + (mx - my) ** 2)


def metrics(ref, est, guess, band):
    e = est - ref
    mae, mae_g = np.mean(np.abs(e)), np.mean(np.abs(guess - ref))
    return dict(N=len(e), Bias=e.mean(), MAE=mae, CCC=ccc(ref, est),
                Within_band_pct=100 * np.mean(np.abs(e) <= band),
                MAE_mean_guess=mae_g, RelErr=mae / mae_g)


def cluster_boot(pubs, rng, n=N_BOOT):
    """Index arrays of publication-cluster bootstrap resamples."""
    up = np.unique(pubs)
    idx = {p: np.flatnonzero(pubs == p) for p in up}
    for _ in range(n):
        yield np.concatenate([idx[p] for p in rng.choice(up, len(up), replace=True)])


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    adj = np.empty_like(pv)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(pv) - r) * pv[i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


# =============================================================================
# 3. LOAD THE ROCK-LEVEL RESULTS AND ASSIGN LITHOLOGY
# =============================================================================
sheets = {}
for m, (q, step, sheet, conv, key) in METHODS.items():
    if (step, sheet) not in sheets:
        sheets[(step, sheet)] = pd.read_excel(wb(step), sheet)
base = sheets[("Step16_3_GHPQ_ML_Correction", "Rock_level_corrected_P")]
rk = base["Source"].astype(str) + "|" + base["Sample"].astype(str)
for k, d in sheets.items():                               # all workbooks must list the same rocks
    if not (d["Source"].astype(str) + "|" + d["Sample"].astype(str)).equals(rk):
        raise ValueError(f"Rock order differs in {k}")

rocks = base[["PubKey", "Source", "Sample", "Rock", "T_GB00", "P_GBPQ"]].copy()
rocks["Rock"] = rocks["Rock"].astype(str).str.strip().str.lower()
rocks["Lithology"] = rocks["Rock"].map(LITHO_GROUPS)
if rocks["Lithology"].isna().any():
    raise ValueError(f"Unmapped rock types: {sorted(rocks.loc[rocks['Lithology'].isna(), 'Rock'].unique())}")
pubs = rocks["PubKey"].to_numpy()
log.info("Rocks: %d | publications: %d", len(rocks), rocks["PubKey"].nunique())
log.info("Lithology groups:\n%s", rocks.groupby("Lithology").agg(
    Rocks=("Sample", "size"), Publications=("PubKey", "nunique")).to_string())

# leave-one-publication-out mean guesses
#   guess     : mean of all other publications (knows nothing about the rock)
#   guess_lit : mean of the same lithology in the other publications (knows the rock type)
lit_arr = rocks["Lithology"].to_numpy()
guess, guess_lit = {}, {}
for q in ("P", "T"):
    r = rocks[REF[q]].to_numpy()
    g, gl = np.empty(len(r)), np.empty(len(r))
    for i in range(len(r)):
        other = pubs != pubs[i]
        g[i] = r[other].mean()
        gl[i] = r[other & (lit_arr == lit_arr[i])].mean()
    guess[q], guess_lit[q] = g, gl

values = {}                                               # (method, stage) -> estimate array
for m, (q, step, sheet, conv, key) in METHODS.items():
    d = sheets[(step, sheet)]
    values[(m, "Conventional")] = d[conv].to_numpy(float)
    values[(m, "ML-corrected")] = d[f"{key}__{ML_COL}"].to_numpy(float)

# =============================================================================
# 4. PART 1 — PERFORMANCE BY LITHOLOGY
# =============================================================================
rng = np.random.default_rng(RANDOM_SEED)
rows = []
for m, (q, *_rest) in METHODS.items():
    ref = rocks[REF[q]].to_numpy(float)
    for stage in ("Conventional", "ML-corrected"):
        est = values[(m, stage)]
        valid = np.isfinite(est) & np.isfinite(ref)
        for col in COLS:
            sel = valid & (np.ones(len(ref), bool) if col == "All rocks" else
                           (rocks["Lithology"] == col).to_numpy())
            if sel.sum() < 3:
                continue
            ii = np.flatnonzero(sel)
            gs = guess[q] if col == "All rocks" else guess_lit[q]      # benchmark for this column
            row = dict(Method=m, Quantity=q, Stage=stage, Lithology=col,
                       N_publications=len(np.unique(pubs[ii])),
                       Benchmark="all-rock mean guess" if col == "All rocks" else "lithology mean guess",
                       **metrics(ref[ii], est[ii], gs[ii], BAND[q]))
            row["RelErr_lithology_blind"] = row["MAE"] / np.mean(np.abs(guess[q][ii] - ref[ii]))
            bs = np.array([[np.mean(np.abs(est[ii][b] - ref[ii][b])),
                            np.mean(est[ii][b] - ref[ii][b]),
                            np.mean(np.abs(est[ii][b] - ref[ii][b])) /
                            np.mean(np.abs(gs[ii][b] - ref[ii][b]))]
                           for b in cluster_boot(pubs[ii], rng)])
            for j, name in enumerate(("MAE", "Bias", "RelErr")):
                row[f"{name}_CI_low"], row[f"{name}_CI_high"] = np.nanpercentile(bs[:, j], [2.5, 97.5])
            row["Beats_guess"] = row["RelErr_CI_high"] < 1
            row["Worse_than_guess"] = row["RelErr_CI_low"] > 1
            row["Indicative_only"] = row["N_publications"] < MIN_PUBS
            rows.append(row)
perf = pd.DataFrame(rows)
log.info("PART 1 done: %d method x stage x lithology rows", len(perf))

# =============================================================================
# 5. PART 2 — DOES LITHOLOGY MATTER? (metabasic vs metapelitic)
# =============================================================================
A, B = "Metabasic", "Metapelitic"
tests = []
for m, (q, *_rest) in METHODS.items():
    ref = rocks[REF[q]].to_numpy(float)
    lit = rocks["Lithology"].to_numpy()
    for stage in ("Conventional", "ML-corrected"):
        est = values[(m, stage)]
        sel = np.isfinite(est) & np.isin(lit, [A, B])
        ii = np.flatnonzero(sel)
        e, la, pb = est[ii] - ref[ii], lit[ii], pubs[ii]
        na, nb = (la == A).sum(), (la == B).sum()
        pa, pb_ = len(np.unique(pb[la == A])), len(np.unique(pb[la == B]))
        row = dict(Method=m, Quantity=q, Stage=stage, N_metabasic=na, N_metapelitic=nb,
                   Pubs_metabasic=pa, Pubs_metapelitic=pb_)
        if min(pa, pb_) < 3 or min(na, nb) < 5:
            tests.append(row)
            continue
        obs_mae = np.mean(np.abs(e[la == A])) - np.mean(np.abs(e[la == B]))
        obs_bias = np.mean(e[la == A]) - np.mean(e[la == B])
        bs = []
        for b in cluster_boot(pb, rng):
            eb, lb = e[b], la[b]
            if (lb == A).sum() == 0 or (lb == B).sum() == 0:
                continue
            bs.append((np.mean(np.abs(eb[lb == A])) - np.mean(np.abs(eb[lb == B])),
                       np.mean(eb[lb == A]) - np.mean(eb[lb == B])))
        bs = np.array(bs)
        for j, (name, obs) in enumerate((("MAE_diff", obs_mae), ("Bias_diff", obs_bias))):
            lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
            p = 2 * min(np.mean(bs[:, j] <= 0), np.mean(bs[:, j] >= 0))
            row.update({name: obs, f"{name}_CI_low": lo, f"{name}_CI_high": hi,
                        f"{name}_p": max(p, 1 / len(bs))})
        tests.append(row)
tests = pd.DataFrame(tests)
for stage in ("Conventional", "ML-corrected"):
    s = tests["Stage"] == stage
    for name in ("MAE_diff", "Bias_diff"):
        tests.loc[s, f"{name}_p_Holm"] = holm(tests.loc[s, f"{name}_p"])
        tests.loc[s, f"{name}_significant"] = tests.loc[s, f"{name}_p_Holm"] < 0.05
log.info("PART 2 — metabasic minus metapelitic (negative MAE_diff = better in metabasic):\n%s",
         tests[["Method", "Stage", "MAE_diff", "MAE_diff_CI_low", "MAE_diff_CI_high", "MAE_diff_p_Holm",
                "Bias_diff", "Bias_diff_p_Holm"]].round(3).to_string(index=False))

# =============================================================================
# 6. PART 3 — CONTEXT: REFERENCE P-T BY GROUP, CALIBRATION TYPE, VERDICT CLASS
# =============================================================================
ctx = rocks.groupby("Lithology").agg(
    Rocks=("Sample", "size"), Publications=("PubKey", "nunique"),
    T_GB00_median=("T_GB00", "median"), T_GB00_min=("T_GB00", "min"), T_GB00_max=("T_GB00", "max"),
    P_GBPQ_median=("P_GBPQ", "median"), P_GBPQ_min=("P_GBPQ", "min"), P_GBPQ_max=("P_GBPQ", "max"),
).reindex(GROUPS).reset_index()
rock_types = rocks.groupby(["Lithology", "Rock"]).agg(
    Rocks=("Sample", "size"), Publications=("PubKey", "nunique")).reset_index()
log.info("Reference P-T by lithology:\n%s", ctx.round(1).to_string(index=False))

syn = pd.read_excel(wb("Step18_4_Synthesis_All_Methods"), "Synthesis_table").set_index("Method")
cal = pd.read_excel(wb("Step18_5_Calibration_Characteristics"), "P1_Calibration_table").set_index("Method")
verdict = {m: str(syn.loc[m, "Verdict"]).strip()[:1] if m in syn.index else "?" for m in METHODS}

calib = pd.DataFrame([dict(Method=m, Quantity=METHODS[m][0], Verdict_18_4=verdict[m],
                           Reference=cal.loc[m, "Reference"] if m in cal.index else "",
                           Calibration_type=cal.loc[m, "Calibration_type"] if m in cal.index else "",
                           Calibrant_rock_types="TO VERIFY from the original paper",
                           Best_lithology_conventional=None, Best_lithology_ML=None)
                      for m in METHODS])
for stage, col in (("Conventional", "Best_lithology_conventional"), ("ML-corrected", "Best_lithology_ML")):
    for m in METHODS:
        d = perf[(perf["Method"] == m) & (perf["Stage"] == stage) & perf["Lithology"].isin([A, B])]
        if len(d):
            calib.loc[calib["Method"] == m, col] = d.loc[d["RelErr"].idxmin(), "Lithology"]

# =============================================================================
# 7. FIGURES
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
order = list(METHODS)
labels = [f"{m}  ({verdict[m]})" for m in order]
P_idx = [i for i, m in enumerate(order) if METHODS[m][0] == "P"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# Fig 1 — heatmap of relative error, methods x lithology, conventional and ML-corrected
norm = TwoSlopeNorm(vmin=0.3, vcenter=1.0, vmax=2.5)
fig, axes = plt.subplots(1, 2, figsize=(15, 9.8), sharey=True)
for ax, stage in zip(axes, ("Conventional", "ML-corrected")):
    M = np.full((len(order), len(COLS)), np.nan)
    for i, m in enumerate(order):
        for j, c in enumerate(COLS):
            r = perf[(perf["Method"] == m) & (perf["Stage"] == stage) & (perf["Lithology"] == c)]
            if len(r):
                M[i, j] = r["RelErr"].iloc[0]
                txt = f"{M[i, j]:.2f}" + ("*" if r["Beats_guess"].iloc[0] else "")
                ind = r["Indicative_only"].iloc[0]
                ax.text(j, i, txt, ha="center", va="center", fontsize=9.5,
                        color="0.45" if ind else "k", style="italic" if ind else "normal")
    im = ax.imshow(M, cmap="RdYlGn_r", norm=norm, aspect="auto")
    hdr = []
    for c in COLS:
        d = rocks if c == "All rocks" else rocks[rocks["Lithology"] == c]
        hdr.append(f"{c.replace(' & ', ' &\n')}\n{len(d)} rocks\n{d['PubKey'].nunique()} pubs")
    ax.set_xticks(range(len(COLS)), hdr, fontsize=9.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), labels, fontsize=10)
    ax.axhline(len(P_idx) - 0.5, color="k", lw=1.5)
    ax.axvline(0.5, color="k", lw=1.5)
    ax.set_title(f"({'ab'[stage != 'Conventional']}) {stage}", pad=78, fontsize=13)
cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
cb.set_label("Relative error = MAE / mean-guess MAE   (< 1: better than guessing)")
fig.suptitle("Step 18.7 \u2014 Performance of each method by lithology", fontsize=15, weight="bold", y=1.03)
fig.text(0.5, 0.06, "Rows: barometers (top, vs GBPQ) and thermometers (bottom, vs GB00); letter = verdict class "
         "(Step 18.4).   Mean guess: all rocks = average of the other publications; lithology columns = "
         "average of the SAME lithology in the other publications.\n"
         "* = significantly better than that guess (95% CI < 1).   "
         + (f"Grey italic = fewer than {MIN_PUBS} publications (indicative only)."
            if perf["Indicative_only"].any() else
            "Calc-silicate & other is a small, mixed group: read it as indicative."),
         ha="center", fontsize=9.5)
save(fig, "Fig1_relative_error_by_lithology_heatmap")

# Fig 2 — bias by lithology (conventional), barometers and thermometers
fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw=dict(width_ratios=[6, 10]))
for ax, q in zip(axes, ("P", "T")):
    ms = [m for m in order if METHODS[m][0] == q]
    for k, g in enumerate(GROUPS):
        d = perf[(perf["Stage"] == "Conventional") & (perf["Lithology"] == g)].set_index("Method")
        y = np.arange(len(ms)) + (k - 1) * 0.22
        b = d.reindex(ms)
        ind = b["Indicative_only"].fillna(True).astype(bool).to_numpy()
        ax.errorbar(b["Bias"], y, xerr=[b["Bias"] - b["Bias_CI_low"], b["Bias_CI_high"] - b["Bias"]],
                    fmt="none", ecolor=GROUP_COLORS[g], elinewidth=1.2, capsize=2, alpha=0.8)
        ax.scatter(b["Bias"][~ind], y[~ind], s=45, color=GROUP_COLORS[g], edgecolor="k", lw=0.5, zorder=3,
                   label=g)
        ax.scatter(b["Bias"][ind], y[ind], s=45, facecolor="white", edgecolor=GROUP_COLORS[g], lw=1.3,
                   zorder=3, label=f"{g} (indicative)" if ind.any() else None)
    t = tests[(tests["Stage"] == "Conventional") & (tests["Quantity"] == q)].set_index("Method")
    ylab = [f"{m}{'  \u2020' if bool(t.loc[m].get('Bias_diff_significant', False)) else ''}" for m in ms]
    ax.set_yticks(range(len(ms)), ylab)
    ax.axvline(0, color="k", lw=1)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.set(xlabel=f"Bias against {'GBPQ' if q == 'P' else 'GB00'} ({UNIT[q]})   "
                  f"(+ reads {'higher' if q == 'P' else 'hotter'}, \u2212 {'lower' if q == 'P' else 'colder'})",
           title=f"({'ab'[q == 'T']}) {'Barometers' if q == 'P' else 'Thermometers'}, as published")
h, lab = axes[1].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=10)
fig.suptitle("Step 18.7 \u2014 Does the systematic error (bias) change with lithology?", fontsize=15,
             weight="bold")
fig.text(0.5, -0.1, "Points: mean error in each lithology; bars: 95% CI (publication bootstrap).   "
         "\u2020 = metabasic and metapelitic bias differ significantly (Holm-corrected).",
         ha="center", fontsize=9.5)
fig.tight_layout()
save(fig, "Fig2_bias_by_lithology")

# Fig 3 — MAE difference metabasic minus metapelitic, conventional vs ML-corrected
fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw=dict(width_ratios=[6, 10]))
for ax, q in zip(axes, ("P", "T")):
    ms = [m for m in order if METHODS[m][0] == q]
    for k, (stage, col) in enumerate((("Conventional", "#7f8c8d"), ("ML-corrected", "#e67e22"))):
        t = tests[(tests["Stage"] == stage)].set_index("Method").reindex(ms)
        y = np.arange(len(ms)) + (k - 0.5) * 0.3
        sig = t["MAE_diff_significant"].fillna(False).astype(bool).to_numpy()
        ax.errorbar(t["MAE_diff"], y, xerr=[t["MAE_diff"] - t["MAE_diff_CI_low"],
                                            t["MAE_diff_CI_high"] - t["MAE_diff"]],
                    fmt="none", ecolor=col, elinewidth=1.4, capsize=2.5)
        ax.scatter(t["MAE_diff"][sig], y[sig], s=70, marker="D", color=col, edgecolor="k", zorder=3,
                   label=f"{stage} (significant)")
        ax.scatter(t["MAE_diff"][~sig], y[~sig], s=50, color=col, edgecolor="k", lw=0.5, zorder=3,
                   label=f"{stage} (not significant)")
    ax.set_yticks(range(len(ms)), ms)
    ax.axvline(0, color="k", lw=1)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    lim = np.nanmax(np.abs(ax.get_xlim()))
    ax.set_xlim(-lim, lim)
    ax.text(0.02, 1.01, "\u2190 better in metabasic", transform=ax.transAxes, fontsize=9.5,
            color=GROUP_COLORS["Metabasic"], va="bottom")
    ax.text(0.98, 1.01, "better in metapelitic \u2192", transform=ax.transAxes, fontsize=9.5,
            color=GROUP_COLORS["Metapelitic"], ha="right", va="bottom")
    ax.set(xlabel=f"MAE metabasic \u2212 MAE metapelitic ({UNIT[q]})",
           title=f"({'ab'[q == 'T']}) {'Barometers' if q == 'P' else 'Thermometers'}")
    ax.title.set_position((0.5, 1.06))
h, lab = axes[1].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=10)
fig.suptitle("Step 18.7 \u2014 Is each method more accurate in metabasic or in metapelitic rocks?",
             fontsize=15, weight="bold")
fig.text(0.5, -0.1, "Bars: 95% CI of the difference (publication bootstrap); diamond = significant after "
         "Holm correction over the 16 methods.", ha="center", fontsize=9.5)
fig.tight_layout()
save(fig, "Fig3_MAE_difference_metabasic_vs_metapelitic")
# Fig 4 / Fig 5 — which method is most applicable in each lithology? (bar charts)
#   one block of bars per lithology, one bar per method (MAE with 95% CI);
#   black tick = MAE of the lithology mean guess on the same rocks (a useful method must be left of it);
#   star = lowest MAE in that lithology; hatched bar = not significantly better than the guess.
METHOD_COLORS = {
    "GHPQ89": "#9ecae1", "GHPQ90": "#2171b5", "GHPQ00": "#08306b",
    "Hbl-Pl07": "#fdae6b", "Hbl-Pl15": "#e6550d", "Hbl97-P": "#7f2704",
    "Grt-Hbl84": "#c7e9c0", "Grt-Hbl85Pe": "#a1d99b", "Grt-Hbl85Po": "#74c476",
    "Grt-Hbl90": "#31a354", "Grt-Hbl00D": "#006d2c", "Grt-Hbl00R": "#00441b",
    "Hbl-Pl90": "#dadaeb", "Hbl-Pl94": "#9e9ac8", "Hbl-Pl21": "#6a51a3", "Hbl97-T": "#3f007d",
}
LIT_LABEL = {"Metabasic": "Metabasic\n(amphibolite,\nmafic granulite)",
             "Metapelitic": "Metapelitic\n(metapelite,\nmetasemipelite)",
             "Calc-silicate & other": "Calc-silicate\n& other\n(indicative)"}


def applicability_bars(q, name, title):
    ms = [m for m in order if METHODS[m][0] == q]
    nm, gap = len(ms), 1.2
    H = 3.2 + 0.42 * nm * len(GROUPS) / 2
    fig, axes = plt.subplots(1, 2, figsize=(15, H), sharey=True)
    for ax, stage in zip(axes, ("Conventional", "ML-corrected")):
        d = perf[(perf["Stage"] == stage) & perf["Lithology"].isin(GROUPS)].set_index(["Lithology", "Method"])
        yt = []
        for k, g in enumerate(GROUPS):
            y0 = k * (nm + gap)
            yt.append(y0 + (nm - 1) / 2)
            best = d.loc[g].reindex(ms)["MAE"].idxmin()
            for i, m in enumerate(ms):
                if (g, m) not in d.index:
                    continue
                r, y = d.loc[(g, m)], y0 + i
                ok = bool(r["Beats_guess"])
                ax.barh(y, r["MAE"], 0.8, color=METHOD_COLORS[m], edgecolor="k", lw=0.5,
                        hatch=None if ok else "///", alpha=1 if ok else 0.55)
                ax.errorbar(r["MAE"], y, xerr=[[r["MAE"] - r["MAE_CI_low"]], [r["MAE_CI_high"] - r["MAE"]]],
                            fmt="none", ecolor="0.25", elinewidth=0.9, capsize=2)
                ax.plot([r["MAE_mean_guess"]] * 2, [y - 0.42, y + 0.42], color="k", lw=2.2)
                ax.text(r["MAE_CI_high"] + (0.04 if q == "P" else 3), y,
                        f"{r['MAE']:.2f}" if q == "P" else f"{r['MAE']:.0f}",
                        va="center", fontsize=8.5, weight="bold" if m == best else "normal",
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
                if m == best:
                    ax.plot(0, y, marker="*", ms=13, color="gold", mec="k", mew=0.8, clip_on=False, zorder=5)
            if k:
                ax.axhline(y0 - gap / 2 - 0.5, color="0.6", lw=0.8)
        ax.set_yticks(yt, [LIT_LABEL[g] for g in GROUPS], fontsize=10.5)
        ax.tick_params(axis="y", pad=12)              # room for the stars
        if stage == "Conventional":          # shared y-axis: invert once only
            ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(left=0)
        ax.set(xlabel=f"MAE against {'GBPQ' if q == 'P' else 'GB00'} ({UNIT[q]})   (shorter = more accurate)",
               title=f"({'ab'[stage != 'Conventional']}) {'As published' if stage == 'Conventional' else 'After ML correction'}")
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=METHOD_COLORS[m], edgecolor="k", lw=0.5) for m in ms]
    lab = list(ms)
    extra = [plt.Line2D([], [], color="k", lw=2.2),
             plt.Line2D([], [], ls="", marker="*", ms=13, color="gold", mec="k"),
             plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="k", hatch="///")]
    fig.legend(h + extra, lab + ["Lithology mean guess", "Most accurate in this lithology",
                                 "Not better than the guess"],
               loc="lower center", ncol=min(nm + 3, 7), frameon=False, bbox_to_anchor=(0.5, 0.0),
               fontsize=10)
    fig.suptitle(title, fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0.75 / H, 1, 1))
    save(fig, name)


applicability_bars("P", "Fig4_barometer_applicability_by_lithology",
                   "Step 18.7 \u2014 Which barometer is most applicable in each lithology?")
applicability_bars("T", "Fig5_thermometer_applicability_by_lithology",
                   "Step 18.7 \u2014 Which thermometer is most applicable in each lithology?")
log.info("Figures saved: %s", FIG)

# =============================================================================
# 8. KEY FINDINGS AND WORKBOOK
# =============================================================================
findings = []
for stage in ("Conventional", "ML-corrected"):
    s = tests[(tests["Stage"] == stage)]
    sig_mae = s[s["MAE_diff_significant"].fillna(False).astype(bool)]
    sig_bias = s[s["Bias_diff_significant"].fillna(False).astype(bool)]
    findings.append(f"{stage}: MAE differs significantly between metabasic and metapelitic rocks for "
                    f"{len(sig_mae)} of {s['MAE_diff'].notna().sum()} methods"
                    + (": " + ", ".join(f"{r.Method} (better in {'metabasic' if r.MAE_diff < 0 else 'metapelitic'})"
                                        for r in sig_mae.itertuples()) if len(sig_mae) else "") + ".")
    findings.append(f"{stage}: bias differs significantly for {len(sig_bias)} methods"
                    + (": " + ", ".join(f"{r.Method} ({r.Bias_diff:+.2f})" for r in sig_bias.itertuples())
                       if len(sig_bias) else "") + ".")
for g in GROUPS:
    d = perf[(perf["Stage"] == "Conventional") & (perf["Lithology"] == g) & perf["Beats_guess"]]
    findings.append(f"Conventional, {g}: methods significantly better than the mean guess: "
                    + (", ".join(d["Method"]) if len(d) else "none")
                    + (" (indicative: few publications)" if g == GROUPS[2] else "") + ".")
    d = perf[(perf["Stage"] == "ML-corrected") & (perf["Lithology"] == g) & perf["Beats_guess"]]
    findings.append(f"ML-corrected, {g}: methods significantly better than the mean guess: "
                    + (", ".join(d["Method"]) if len(d) else "none") + ".")
findings.append("Within each lithology the benchmark is the mean P-T of that lithology in other "
                "publications, so 'better than the guess' means better than just knowing the rock type.")
findings.append("Lithology is linked to P-T and mineral chemistry (see Reference_PT_by_group): a lithology "
                "difference may partly reflect composition or P-T rather than rock type itself.")
for f in findings:
    log.info("FINDING: %s", f)

readme = pd.DataFrame({"Item": [
    "Question", "Lithology groups", "Relative error", "Mean guess", "ML-corrected",
    "CIs", "Lithology test", "Indicative", "Caution", "Calibrant_rock_types"], "Description": [
    "Does each method's performance depend on the lithology it is applied to?",
    "Metabasic = amphibolite, mafic granulite; Metapelitic = metapelite, metasemipelite; "
    "Calc-silicate & other = calcic schist, calcsilicate, calcareous metapelite, calcareous gneiss, "
    "charnockite, tonalitic gneiss (Table S4 column Rock)",
    "MAE / MAE of the mean guess on the same rocks; < 1 = better than guessing the average",
    "All rocks: mean reference value of all other publications; lithology groups: mean reference "
    "value of the same lithology in the other publications (stricter; leave-one-publication-out). "
    "RelErr_lithology_blind uses the all-rock guess. May differ slightly from Steps 16-18.4 "
    "(5-fold grouped folds)",
    "Saved out-of-publication predictions of Steps 16.3, 17, 18.2 and 18.3 (no retraining)",
    f"Publication-cluster bootstrap, {N_BOOT} resamples, seed {RANDOM_SEED}",
    "Metabasic minus metapelitic difference in MAE and bias; bootstrap over publications; "
    "Holm correction over the 16 methods for each stage",
    f"Groups with fewer than {MIN_PUBS} publications",
    "Lithology covaries with P-T and mineral chemistry; differences are associations, not causes",
    "Rock types each method was calibrated on: to be filled from the original papers"]})
with pd.ExcelWriter(OUT / f"{STEP}.xlsx", engine="openpyxl") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    pd.DataFrame({"No": range(1, len(findings) + 1), "Finding": findings}).to_excel(
        xw, sheet_name="Key_findings", index=False)
    perf.to_excel(xw, sheet_name="P1_Performance_by_lithology", index=False)
    tests.to_excel(xw, sheet_name="P2_Metabasic_vs_metapelitic", index=False)
    ctx.to_excel(xw, sheet_name="P3_Reference_PT_by_group", index=False)
    rock_types.to_excel(xw, sheet_name="P3_Rock_types", index=False)
    calib.to_excel(xw, sheet_name="P3_Calibration_vs_lithology", index=False)
    rocks.to_excel(xw, sheet_name="Rock_lithology", index=False)
log.info("Workbook saved: %s", OUT / f"{STEP}.xlsx")
