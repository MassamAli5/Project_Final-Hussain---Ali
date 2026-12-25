# -*- coding: utf-8 -*-
"""
STEP 17.1 — RELIABILITY CHECK: ARE THE S4 Hbl-Pl15 AND Hbl97 PRESSURES CORRECTLY COMPUTED?
========================================================================================
Self-contained script for Spyder: run it from run_all.py, or on its own (paths are automatic).

What it does
------------
1. Recomputes, in Python, from the OXIDE analyses in Table S4 and at T(GB00):
     * Hbl-Pl15 (Molina et al. 2015) — same equations as the calculator
       "Hbl-Pl P-T (P15T21).xls" (cells AJ..FE): amphibole on 23 O, Fe3+ by
       charge balance on 13eCNK, P from Al/Si partitioning (cell FE).
     * Hbl97 (Gerya et al. 1997) — same equations as "Hbl P-T (1997).xls"
       (cells T..BP): Fe3+ after Holland & Blundy (1994), cations to 13 (Si..Mg),
       P from cell BP.
   and compares them with the values stored in S4 -> implementation check.
2. Computes the alternative Gerya et al. amphibole formulations (V2, V3, V4) from
   the AUTHORS' OWN spreadsheet ("Hbl P-T (1997) authors' spreadsheet.xls",
   sheet "calculation") and compares all versions with GBPQ -> is the -4 kbar
   offset of Hbl97 a property of the formulation used?
Hbl-Pl07 (Bhadra & Bhattacharya 2007) cannot be checked: no calculator or paper
in the Geothermobarometers folder.

OUTPUT  results/Step17_1_Reliability_Checks/  (workbook, log, figure)
"""
import logging
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# =============================================================================
# 1. SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]   # project folder (holds data/, results/, figures/, logs/)
LOG_DIR = BASE_DIR / "logs"                       # one log file per step
S4_FILE = BASE_DIR / "data" / "raw" / "S4.xls"
OUT = BASE_DIR / "results" / "Step17_1_Reliability_Checks"
FIG = BASE_DIR / "figures" / OUT.name
TOL = 0.05          # kbar: recomputed value "matches" S4 if within this
S4_HEADER_ROW = 1
MW = dict(SiO2=60.0843, TiO2=79.8788, Al2O3=101.9612, FeO=71.8464, MnO=70.9375,
          MgO=40.3044, CaO=56.0774, Na2O=61.979, K2O=94.196)
OX = list(MW)

# =============================================================================
# 2. READ S4
# =============================================================================
for _d in (OUT, FIG, LOG_DIR): _d.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("s17_1")
log.handlers.clear()
log.setLevel(logging.INFO)
log.propagate = False
for h in (logging.FileHandler(LOG_DIR / "Step17_1_Reliability_Checks.log", "w", encoding="utf-8"),
          logging.StreamHandler(sys.stdout)):
    h.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    log.addHandler(h)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


raw = pd.read_excel(S4_FILE, header=None)
hdr = [norm(h) for h in raw.iloc[S4_HEADER_ROW]]
body = raw.iloc[S4_HEADER_ROW + 1:].reset_index(drop=True)


def col(label, start=0):
    i = next(i for i, h in enumerate(hdr) if i >= start and h == norm(label))
    return pd.to_numeric(body.iloc[:, i], errors="coerce").to_numpy(float)


ox_start = next(i for i, h in enumerate(hdr) if h == norm("SiO2(Pl)"))
d = pd.DataFrame({"Source": body.iloc[:, 0], "Sample": body.iloc[:, 2]})
d["T_GB00"], d["P_GBPQ"] = col("T(GB00)"), col("P(GBPQ)(ave)")
d["S4_Hbl-Pl15"], d["S4_Hbl97"] = col("P (Hbl-Pl-2015)"), col("P (Hbl97)")
# oxide labels in S4 (Mn and Ca are written without "O")
lab = dict(SiO2="SiO2", TiO2="TiO2", Al2O3="Al2O3", FeO="FeO", MnO="Mn", MgO="MgO",
           CaO="Ca", Na2O="Na2O", K2O="K2O")
for o in OX:
    d[f"{o}_Hbl"] = col(f"{lab[o]}(Hbl)", ox_start)
    d[f"{o}_Pl"] = col(f"{lab[o]}(Pl)", ox_start)
d = d[d["Source"].notna()].reset_index(drop=True)
for c in [c for c in d.columns if c.endswith(("_Hbl", "_Pl"))]:
    d[c] = d[c].fillna(0.0)
has_ox = (d["SiO2_Hbl"] > 0) & (d["SiO2_Pl"] > 0)
log.info("Rocks %d; with Hbl + Pl oxide analyses: %d", len(d), has_ox.sum())

# =============================================================================
# 3. AMPHIBOLE AND PLAGIOCLASE CATIONS (as in the calculators)
# =============================================================================
def cations23(prefix):
    """Cations on 23 O basis (anhydrous)."""
    mol_o = sum(d[f"{o}_{prefix}"] / MW[o] * k for o, k in
                zip(OX, [2, 2, 3, 1, 1, 1, 1, 1, 1]))
    r = 23 / mol_o
    cat = {"Si": d[f"SiO2_{prefix}"] / MW["SiO2"] * r, "Ti": d[f"TiO2_{prefix}"] / MW["TiO2"] * r,
           "Al": d[f"Al2O3_{prefix}"] / MW["Al2O3"] * r * 2, "Fe": d[f"FeO_{prefix}"] / MW["FeO"] * r,
           "Mn": d[f"MnO_{prefix}"] / MW["MnO"] * r, "Mg": d[f"MgO_{prefix}"] / MW["MgO"] * r,
           "Ca": d[f"CaO_{prefix}"] / MW["CaO"] * r, "Na": d[f"Na2O_{prefix}"] / MW["Na2O"] * r * 2,
           "K": d[f"K2O_{prefix}"] / MW["K2O"] * r * 2}
    return pd.DataFrame(cat)


A = cations23("Hbl")

# plagioclase on 8 O
mol_o = sum(d[f"{o}_Pl"] / MW[o] * k for o, k in zip(OX, [2, 2, 3, 1, 1, 1, 1, 1, 1]))
rp = 8 / mol_o
pl_si = d["SiO2_Pl"] / MW["SiO2"] * rp
pl_al = d["Al2O3_Pl"] / MW["Al2O3"] * rp * 2
pl_ca = d["CaO_Pl"] / MW["CaO"] * rp
pl_na = d["Na2O_Pl"] / MW["Na2O"] * rp * 2
pl_k = d["K2O_Pl"] / MW["K2O"] * rp * 2
x_ab = pl_na / (pl_ca + pl_na + pl_k)

# --- Hbl-Pl15 (calculator cells DW..FE): 13eCNK, Fe3+ by charge balance
s13 = A[["Si", "Ti", "Al", "Fe", "Mn", "Mg"]].sum(axis=1)
f13 = 13 / s13
B = A.mul(f13, axis=0)
fe3_13 = 46 - (4 * (B.Si + B.Ti) + 3 * B.Al + 2 * (B.Fe + B.Mn + B.Mg + B.Ca) + B.Na + B.K)
fe3_13 = fe3_13.clip(lower=0).clip(upper=B.Fe)          # sheet note: negative -> 0
TK = d["T_GB00"] + 273.15
x_alt1 = (8 - B.Si) / 4
ratio = np.log((pl_al / pl_si) / (B.Al / B.Si))
d["Recalc_Hbl-Pl15"] = (8.3144 * TK * ratio - 8.7 * TK + 23377 * x_alt1 + 7579 * x_ab - 11302) / (-274)

# --- Hbl97, calculator version (cells T..BP): Holland & Blundy (1994) Fe3+
tot = A.sum(axis=1)
f_min = np.minimum.reduce([16 / tot, 8 / A.Si, 15 / (tot - A.Na - A.K), 2 / A.Ca, np.ones(len(A))])
f_max = np.maximum.reduce([8 / (A.Si + A.Al), 15 / (tot - A.K),
                           13 / (tot - A.Ca - A.Mn - A.Na - A.K),       # sheet: AD-AA-Y-AB-AC
                           36 / (46 - A.Si - A.Ti - A.Al), 46 / (A.Fe + 46)])
fav = pd.Series(0.5 * f_min + 0.5 * f_max, index=A.index)
fe3_hb = (46 * (1 - fav)).clip(lower=0)                  # sheet note: negative -> 0
C = A.mul(fav, axis=0)
fe2 = C.Fe - fe3_hb
s13b = C.Si + C.Ti + C.Al + fe2 + fe3_hb + C.Mn + C.Mg
g = 13 / s13b
si_g, al_g, fe2_g, mg_g = C.Si * g, C.Al * g, fe2 * g, C.Mg * g
x_mg = mg_g / (mg_g + fe2_g)
d["Recalc_Hbl97"] = (2543 - 4.744 * TK + 175 * x_mg + 1.987 * TK * np.log(al_g + 1.433)) / 148.1

# --- Hbl97, authors' own versions (amphibol.de sheet "calculation")
#     inputs: Si, Al, Fe3+ and total cations, 13eCNK normalisation
si, al, ksum = B.Si, B.Al, B.sum(axis=1)
xalt = 8 / 15.5 - si / ksum + 0.07531
tk = 4701 / (1.825 - 1.987 * np.log(xalt))
d["Gerya_T_authors"] = tk - 273.15
for v, c0, cfe, cx, ctk, den in (("V4", 1.397, -1551, -400.6, -1.463, 0.2034),
                                 ("V3", 0.763, -1719, -425.0, -2.75, 0.2)):
    xalm = (si + al - 8) / 2 + c0
    xalf = xalm / (xalm + (fe3_13 / 2 + c0))
    pb = (cx + cfe * xalf - ctk * tk + 1.987 * tk * np.log(xalm)) / den
    d[f"Gerya_{v}_authors"] = (pb + 1) / 1000
xalm2 = (si + al - 8) / 2 + 2.158
d["Gerya_V2_authors"] = ((-1341 + 0.9522 * tk + 1.987 * tk * np.log(xalm2)) / 0.2152 + 1) / 1000
d.loc[~has_ox, [c for c in d.columns if c.startswith(("Recalc", "Gerya"))]] = np.nan

# =============================================================================
# 4. COMPARISONS
# =============================================================================
rows = []
for b in ("Hbl-Pl15", "Hbl97"):
    s4, rc = d[f"S4_{b}"], d[f"Recalc_{b}"]
    ok = s4.notna() & rc.notna()
    diff = (rc - s4)[ok]
    rows.append(dict(Barometer=b, N_compared=int(ok.sum()), Mean_diff=diff.mean(),
                     Median_abs_diff=diff.abs().median(), Max_abs_diff=diff.abs().max(),
                     Pct_within_tol=100 * (diff.abs() <= TOL).mean(),
                     r=np.corrcoef(rc[ok], s4[ok])[0, 1]))
impl = pd.DataFrame(rows)
log.info("IMPLEMENTATION CHECK (recomputed - S4, kbar; tolerance %.2f):\n%s", TOL,
         impl.round(3).to_string(index=False))


def agree(ref, est):
    ok = np.isfinite(ref) & np.isfinite(est) & (est > 0) & (est < 25)
    r, e = ref[ok], est[ok]
    cov = np.mean((r - r.mean()) * (e - e.mean()))
    return dict(N=int(ok.sum()), r=np.corrcoef(r, e)[0, 1], Bias=(e - r).mean(),
                MAE=np.abs(e - r).mean(), CCC=2 * cov / (r.var() + e.var() + (r.mean() - e.mean()) ** 2),
                Within_1kbar_pct=100 * np.mean(np.abs(e - r) <= 1))


ref = d["P_GBPQ"].to_numpy(float)
alt = pd.DataFrame([dict(Version=lab_, **agree(ref, d[c].to_numpy(float))) for lab_, c in (
    ("Hbl97 as in S4 (calculator, at T GB00)", "S4_Hbl97"),
    ("Hbl97 recomputed (calculator equations)", "Recalc_Hbl97"),
    ("Gerya authors' V3 (natural calibration)", "Gerya_V3_authors"),
    ("Gerya authors' V4", "Gerya_V4_authors"),
    ("Gerya authors' V2 (no Fe3+)", "Gerya_V2_authors"),
    ("Hbl-Pl15 as in S4", "S4_Hbl-Pl15"),
    ("Hbl-Pl15 recomputed", "Recalc_Hbl-Pl15"))])
log.info("AGREEMENT WITH GBPQ (all formulations):\n%s", alt.round(3).to_string(index=False))

# =============================================================================
# 5. FIGURE AND WORKBOOK
# =============================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
for ax, b, c in zip(axes[:2], ("Hbl-Pl15", "Hbl97"), ("#d35400", "#16a085")):
    ax.scatter(d[f"S4_{b}"], d[f"Recalc_{b}"], s=30, color=c, edgecolor="white")
    lim = [np.nanmin(d[[f"S4_{b}", f"Recalc_{b}"]].to_numpy()) - 1,
           np.nanmax(d[[f"S4_{b}", f"Recalc_{b}"]].to_numpy()) + 1]
    ax.plot(lim, lim, "k--")
    m = impl.set_index("Barometer").loc[b]
    ax.set(xlabel=f"{b} in S4 (kbar)", ylabel=f"{b} recomputed here (kbar)",
           title=f"({'ab'[ax is axes[1]]}) {b}: implementation check")
    ax.text(0.03, 0.97, f"N = {int(m['N_compared'])}\nmax |diff| = {m['Max_abs_diff']:.3f} kbar\n"
                        f"within \u00b1{TOL} kbar: {m['Pct_within_tol']:.0f}%",
            transform=ax.transAxes, va="top", bbox=dict(fc="white", ec="0.6"))
    ax.grid(alpha=0.3)
ax = axes[2]
for c, lab_, colr in (("S4_Hbl97", "Hbl97 (S4)", "#16a085"), ("Gerya_V3_authors", "Authors' V3", "#2c3e50"),
                      ("Gerya_V4_authors", "Authors' V4", "#8e44ad")):
    ax.scatter(d["P_GBPQ"], d[c], s=26, label=lab_, color=colr, alpha=0.8, edgecolor="white")
ax.plot([0, 16], [0, 16], "k--", lw=1.2)
ax.set(xlim=(0, 16), ylim=(0, 16), xlabel="GBPQ pressure (kbar)", ylabel="Hbl97 pressure (kbar)",
       title="(c) Gerya formulations vs GBPQ")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.suptitle("Step 17.1 \u2014 Are the S4 Hbl-Pl15 and Hbl97 pressures computed correctly?",
             fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(FIG / "Fig17_1_implementation_check.png", dpi=300)
plt.close(fig)

with pd.ExcelWriter(OUT / "Step17_1_Reliability_Checks.xlsx", engine="openpyxl") as xw:
    pd.DataFrame({"Item": ["Purpose", "Equations", "Not checked", "Fe3+"], "Description": [
        "Recompute S4 Hbl-Pl15 and Hbl97 from S4 oxides at T(GB00) and compare; test other Gerya formulations",
        "Copied from the calculator cells (P15T21.xls cell FE; Hbl P-T (1997).xls cell BP) and the "
        "authors' spreadsheet (sheet 'calculation', V2-V4)",
        "Hbl-Pl07: no calculator or paper available",
        "Negative Fe3+ set to 0, as instructed in the calculators"]}).to_excel(
        xw, sheet_name="README", index=False)
    impl.to_excel(xw, sheet_name="Implementation_check", index=False)
    alt.to_excel(xw, sheet_name="Formulations_vs_GBPQ", index=False)
    d[["Source", "Sample", "T_GB00", "P_GBPQ", "S4_Hbl-Pl15", "Recalc_Hbl-Pl15", "S4_Hbl97",
       "Recalc_Hbl97", "Gerya_T_authors", "Gerya_V2_authors", "Gerya_V3_authors",
       "Gerya_V4_authors"]].to_excel(xw, sheet_name="Rock_level", index=False)
log.info("Saved: %s", OUT)
