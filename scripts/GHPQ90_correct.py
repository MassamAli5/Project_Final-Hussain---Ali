# -*- coding: utf-8 -*-
"""
GHPQ90_correct.py — apply the ML correction of GHPQ90 to new rocks
==================================================================
Usage (command line or Spyder):
    python GHPQ90_correct.py  my_rocks.xlsx      (a filled GHPQ90_Correction_Calculator.xlsx)
    python GHPQ90_correct.py  my_rocks.csv       (columns named as RAW_INPUTS below, plus Sample)

For each rock it adds:
    P corrected, ML (kbar)   = P(GHPQ90) - predicted error (random forest + XGBoost average)
    ML 90% interval ±        = half-width of the 90% prediction interval
    Domain status            = Inside / Caution / Outside   (Outside: do not use the correction)

Excel input  -> writes <name>_ML.xlsx (formulas kept, ML columns filled)
CSV input    -> writes <name>_ML.csv
Needs GHPQ90_correction_model.joblib (made by Step19_GHPQ90_Correction_Tool.py).
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_FILE = Path(__file__).resolve().parents[1] / "results" / "Step19_GHPQ90_Correction_Tool" / "GHPQ90_correction_model.joblib"

RAW_LABELS = {"Grt_Fe": "Fe (Grt)", "Grt_Mg": "Mg (Grt)", "Grt_Ca": "Ca (Grt)", "Grt_Mn": "Mn (Grt)",
              "Pl_Ca": "Ca (Pl)", "Pl_Na": "Na (Pl)", "Pl_K": "K (Pl)",
              "Hbl_Si": "Si (Hbl)", "Hbl_Ti": "Ti (Hbl)", "Hbl_Al": "Al (Hbl)", "Hbl_Fe": "Fe (Hbl)",
              "Hbl_Mn": "Mn (Hbl)", "Hbl_Mg": "Mg (Hbl)", "Hbl_Ca": "Ca (Hbl)", "Hbl_Na": "Na (Hbl)",
              "Hbl_K": "K (Hbl)", "T": "T (°C)", "P_GHPQ90": "P GHPQ90 (kbar)"}


def add_features(d, calib):
    d = d.copy()
    gsum = d[["Grt_Fe", "Grt_Mg", "Grt_Ca", "Grt_Mn"]].sum(axis=1)
    d["Grt_XAlm"], d["Grt_XPrp"] = d["Grt_Fe"] / gsum, d["Grt_Mg"] / gsum
    d["Grt_XGrs"], d["Grt_XSps"] = d["Grt_Ca"] / gsum, d["Grt_Mn"] / gsum
    d["Pl_XAn"] = d["Pl_Ca"] / (d["Pl_Ca"] + d["Pl_Na"] + d["Pl_K"])
    d["Hbl_XFe"] = d["Hbl_Fe"] / (d["Hbl_Fe"] + d["Hbl_Mg"])
    p, (pmin, pmax), (tmin, tmax) = d["P_GHPQ90"], calib["P"], calib["T"]
    d["Calib_P_outside"] = np.maximum(0, np.maximum(pmin - p, p - pmax))
    d["Calib_T_outside"] = np.maximum(0, np.maximum(tmin - d["T"], d["T"] - tmax))
    d["Calib_n_violations"] = sum((~d[f].between(lo, hi)).astype(int) for f, lo, hi in calib["comp"])
    return d


def correct(df, bundle):
    """df: one row per rock with the RAW_INPUTS columns. Returns a results table."""
    d = add_features(df, bundle["calib"])
    X = d[bundle["features"]].to_numpy(float)
    m = bundle["models"]
    pred_err = (m["RandomForest"].predict(X) + m["XGBoost"].predict(X)) / 2
    dom = bundle["domain"]
    Xd = d[bundle["domain_vars"]].to_numpy(float)
    Z = (Xd - dom["mu"]) / dom["sd"]
    d2 = np.einsum("ij,jk,ik->i", Z, dom["inv_cov"], Z)
    span = dom["range_hi"] - dom["range_lo"]
    rex = np.maximum(np.maximum(0, dom["range_lo"] - Xd), np.maximum(0, Xd - dom["range_hi"])) / span
    rex_max = rex.max(1)
    n_out = (rex > 0).sum(1)
    status = np.where((rex_max > dom["range_margin"]) | (d2 > dom["d2_99"]), "Outside",
                      np.where((rex_max > 0) | (d2 > dom["d2_95"]), "Caution", "Inside"))
    names = np.array(bundle["domain_vars"])
    which = [", ".join(names[r > 0]) for r in rex]
    hw = bundle["interval_halfwidth"]["90"]
    p_ml = d["P_GHPQ90"].to_numpy(float) - pred_err
    return pd.DataFrame({"Sample": df.get("Sample", pd.Series(range(len(df)))).to_numpy(),
                         "P_GHPQ90": d["P_GHPQ90"].to_numpy(float),
                         "Predicted_error_ML": pred_err, "P_corrected_ML": p_ml,
                         "ML_90pct_halfwidth": hw, "P_low_90": p_ml - hw, "P_high_90": p_ml + hw,
                         "Mahalanobis_D2": d2, "Inputs_outside_range": n_out,
                         "Outside_variables": which, "Domain_status": status})


def run_excel(path, bundle):
    from openpyxl import load_workbook
    wb = load_workbook(path)
    ws = wb["Calculator"]
    hr = next(r for r in range(1, 20) if ws.cell(r, 1).value == "Sample")
    head = {ws.cell(hr, c).value: c for c in range(1, ws.max_column + 1) if ws.cell(hr, c).value}
    rows, recs = [], []
    for r in range(hr + 1, ws.max_row + 1):
        vals = {k: ws.cell(r, head[lab]).value for k, lab in RAW_LABELS.items()}
        if vals["P_GHPQ90"] in (None, ""):
            continue
        vals["Sample"] = ws.cell(r, 1).value
        rows.append(r); recs.append(vals)
    if not recs:
        print("No rocks found in the Calculator sheet."); return
    df = pd.DataFrame(recs)
    for c in RAW_LABELS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    res = correct(df, bundle)
    c_ml, c_hw = head["P corrected, ML (kbar)"], head["ML 90% interval ±"]
    for r, (_, x) in zip(rows, res.iterrows()):
        ws.cell(r, c_ml, round(float(x["P_corrected_ML"]), 3))
        ws.cell(r, c_hw, round(float(x["ML_90pct_halfwidth"]), 3))
    out = path.with_name(path.stem + "_ML.xlsx")
    wb.save(out)
    print(res.round(3).to_string(index=False))
    print(f"\nSaved: {out}")


def main(argv):
    if len(argv) < 2:
        print(__doc__); return
    path = Path(argv[1])
    bundle = joblib.load(MODEL_FILE)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        run_excel(path, bundle)
    else:
        df = pd.read_csv(path)
        res = correct(df, bundle)
        out = path.with_name(path.stem + "_ML.csv")
        res.to_csv(out, index=False)
        print(res.round(3).to_string(index=False)); print(f"\nSaved: {out}")


if __name__ == "__main__":
    main(sys.argv)
