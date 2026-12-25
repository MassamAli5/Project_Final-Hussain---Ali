# -*- coding: utf-8 -*-
"""
STEP 16.2b — SHAP IMPORTANCE OF RANDOM FOREST AND XGBOOST SEPARATELY (GHPQ89, GHPQ90, GHPQ00)
============================================================================================
Run in Spyder (F5). It must sit in the same folder as
Step16_2_GHPQ_Accuracy_and_ML_Error_Analysis.py.

Why
---
Step 16.2 Fig. 4 shows the AVERAGE of the random-forest and XGBoost SHAP values.
This step shows the two models separately, so you can check that both identify the
same mineral controls of the GHPQ error.

How
---
* Settings, helper functions, data loading and ML inputs are taken unchanged from the
  Step 16.2 script (sections 0-3), so the inputs are identical.
* For each GHPQ version, RF and XGBoost are tuned and fitted on all rocks exactly as in
  Step 16.2 (same seed, same grid, GroupKFold by publication), and SHAP values are
  computed with TreeExplainer.
* Check: the average of the two models must reproduce the mean |SHAP| values saved by
  Step 16.2 (sheet P2_SHAP_features). The check is written to the log.

Outputs  results/Step16_2b_SHAP_RF_vs_XGBoost/
         Step16_2b_SHAP_RF_vs_XGBoost.xlsx  (per-model importance, ranks, agreement)
         Step16_2b_SHAP_RF_vs_XGBoost.log
         figures/Fig1_SHAP_RF_vs_XGBoost.png / .pdf
"""
from pathlib import Path

# -----------------------------------------------------------------------------
# 0-3. Settings, helpers and data loading from the Step 16.2 script
# -----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
SRC_FILE = HERE / "Step16_2_GHPQ_Accuracy_and_ML_Error_Analysis.py"
src = SRC_FILE.read_text(encoding="utf-8")
part_0_2 = src[:src.index("# 3. LOAD DATA AND BUILD INPUTS")]
part_0_2 = part_0_2[:part_0_2.rindex("# ====")]
part_3 = src[src.index("# 3. LOAD DATA AND BUILD INPUTS"):src.index("# 4. PART 1")]
part_3 = part_3[:part_3.rindex("# ====")]

exec(part_0_2)
SAVED_WB = OUT / "Step16_2_GHPQ_Accuracy_ML.xlsx"        # Step 16.2 results, for the check
OUT = BASE_DIR / "results" / "Step16_2b_SHAP_RF_vs_XGBoost"
FIG = BASE_DIR / "figures" / OUT.name
for _d in (OUT, FIG, LOG_DIR): _d.mkdir(parents=True, exist_ok=True)
part_3 = part_3.replace('STEP = "Step16_2_GHPQ_Accuracy_ML"', 'STEP = "Step16_2b_SHAP_RF_vs_XGBoost"')
part_3 = part_3.replace("STEP 16.2 — GHPQ89 / 90 / 00 vs GBPQ: accuracy, precision and ML error analysis",
                        "STEP 16.2b — SHAP importance of random forest and XGBoost separately")
exec(part_3)

log.info("Inputs and model settings taken from %s", SRC_FILE.name)

# -----------------------------------------------------------------------------
# 4. FINAL RF AND XGBOOST MODELS AND THEIR SHAP VALUES
# -----------------------------------------------------------------------------
TOP_N = 10
feat_cols = list(FEATURES)
rows, agree_rows = [], []
for v, col in VERSIONS.items():
    p_out, t_out, viol = calibration_features(v)
    df["Calib_P_outside"], df["Calib_T_outside"] = p_out, t_out
    df["Calib_n_violations"] = viol.sum(axis=1)
    ok = df[col].notna().to_numpy()
    X = df.loc[ok, feat_cols].to_numpy(float)
    e = (df.loc[ok, col] - df.loc[ok, "P_GBPQ"]).to_numpy(float)
    g = df.loc[ok, "PubKey"].to_numpy()
    Xdf = pd.DataFrame(X, columns=feat_cols)

    svs = {}
    for n in ("RandomForest", "XGBoost"):
        model = fit_tuned(n, X, e, g, RANDOM_SEED, OUTER_FOLDS)
        svs[n] = shap.TreeExplainer(model).shap_values(Xdf)
    imp_rf = np.abs(svs["RandomForest"]).mean(0)
    imp_xg = np.abs(svs["XGBoost"]).mean(0)
    imp_ens = np.abs((svs["RandomForest"] + svs["XGBoost"]) / 2).mean(0)
    rho = stats.spearmanr(imp_rf, imp_xg)[0]

    rk_rf = pd.Series(imp_rf).rank(ascending=False).to_numpy()
    rk_xg = pd.Series(imp_xg).rank(ascending=False).to_numpy()
    for j, f in enumerate(feat_cols):
        rows.append(dict(Version=v, Feature=FEATURES[f][0], Group=FEATURES[f][1],
                         RF_mean_abs_SHAP_kbar=imp_rf[j], XGB_mean_abs_SHAP_kbar=imp_xg[j],
                         Ensemble_mean_abs_SHAP_kbar=imp_ens[j],
                         RF_share_pct=100 * imp_rf[j] / imp_rf.sum(),
                         XGB_share_pct=100 * imp_xg[j] / imp_xg.sum(),
                         RF_rank=int(rk_rf[j]), XGB_rank=int(rk_xg[j])))
    top3_rf = [FEATURES[feat_cols[j]][0] for j in np.argsort(-imp_rf)[:3]]
    top3_xg = [FEATURES[feat_cols[j]][0] for j in np.argsort(-imp_xg)[:3]]
    agree_rows.append(dict(Version=v, N_rocks=int(ok.sum()), Spearman_rho_importance=rho,
                           Top3_RF=", ".join(top3_rf), Top3_XGBoost=", ".join(top3_xg),
                           Same_top_variable=top3_rf[0] == top3_xg[0],
                           Top3_overlap=len(set(top3_rf) & set(top3_xg))))
    log.info("%s: RF vs XGBoost importance rho = %.2f | top-3 RF: %s | top-3 XGB: %s",
             v, rho, ", ".join(top3_rf), ", ".join(top3_xg))

imp = pd.DataFrame(rows)
agree = pd.DataFrame(agree_rows)

# check against the Step 16.2 results
check = []
if SAVED_WB.exists():
    saved = pd.read_excel(SAVED_WB, sheet_name="P2_SHAP_features")
    m = imp.merge(saved[["Version", "Feature", "Mean_abs_SHAP_kbar"]], on=["Version", "Feature"])
    m["Abs_diff"] = (m["Ensemble_mean_abs_SHAP_kbar"] - m["Mean_abs_SHAP_kbar"]).abs()
    for v, d in m.groupby("Version"):
        check.append(dict(Version=v, Max_abs_diff_kbar=d["Abs_diff"].max(),
                          Reproduces_Step16_2=bool(d["Abs_diff"].max() < 1e-6)))
    check = pd.DataFrame(check)
    log.info("Check against Step 16.2 (ensemble = mean of RF and XGB):\n%s",
             check.to_string(index=False))
else:
    check = pd.DataFrame([dict(Note="Step 16.2 workbook not found; check skipped")])
    log.warning("Step 16.2 workbook not found; check skipped")

# -----------------------------------------------------------------------------
# 5. FIGURE — RF and XGBoost side by side
# -----------------------------------------------------------------------------
vers = list(VERSIONS)
fig, axes = plt.subplots(1, 3, figsize=(18, 6.8))
H = 0.38
for ax, v in zip(axes, vers):
    d = imp[imp["Version"] == v].sort_values("Ensemble_mean_abs_SHAP_kbar", ascending=False)
    d = d.head(TOP_N).iloc[::-1]
    y = np.arange(len(d))
    cols = [GROUP_COLORS[gp] for gp in d["Group"]]
    ax.barh(y + H / 2, d["RF_mean_abs_SHAP_kbar"], H, color=cols, edgecolor="k", lw=0.4)
    ax.barh(y - H / 2, d["XGB_mean_abs_SHAP_kbar"], H, color=cols, alpha=0.45, hatch="///",
            edgecolor="k", lw=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(d["Feature"])
    ax.set_xlabel("Mean |SHAP| (kbar of error)")
    a = agree.set_index("Version").loc[v]
    ax.set_title(f"{v}   (RF vs XGBoost: \u03c1 = {a['Spearman_rho_importance']:.2f})",
                 fontsize=12, weight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, 1.15 * max(d["RF_mean_abs_SHAP_kbar"].max(), d["XGB_mean_abs_SHAP_kbar"].max()))

model_handles = [plt.Rectangle((0, 0), 1, 1, facecolor="0.55", edgecolor="k", lw=0.4),
                 plt.Rectangle((0, 0), 1, 1, facecolor="0.55", alpha=0.45, hatch="///",
                               edgecolor="k", lw=0.4)]
group_handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
fig.legend(model_handles + group_handles,
           ["Random forest (upper bar)", "XGBoost (lower bar, hatched)"] + list(GROUP_COLORS),
           loc="lower center", ncol=7, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Mineral controls of the GHPQ error: random forest and XGBoost SHAP importance "
             "(top 10 inputs, ordered by their average)", fontsize=14, weight="bold")
fig.tight_layout(rect=(0, 0.07, 1, 0.94), w_pad=3)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"Fig1_SHAP_RF_vs_XGBoost.{ext}", dpi=300)
plt.close(fig)

# -----------------------------------------------------------------------------
# 6. WORKBOOK
# -----------------------------------------------------------------------------
readme = pd.DataFrame({
    "Item": ["Purpose", "Models", "Importance", "Agreement", "Check"],
    "Description": [
        "SHAP importance of RF and XGBoost shown separately (Step 16.2 Fig. 4 shows their average)",
        "RF and XGBoost tuned and fitted on all rocks exactly as in Step 16.2 (same seed, grid, folds)",
        "Mean |SHAP| in kbar of error; share = % of that model's total",
        "Spearman rho between the two models' importances over all inputs; top-3 overlap",
        "Average of the two models must equal the Step 16.2 values (sheet Check)"]})
with pd.ExcelWriter(OUT / "Step16_2b_SHAP_RF_vs_XGBoost.xlsx") as xw:
    readme.to_excel(xw, sheet_name="README", index=False)
    agree.to_excel(xw, sheet_name="RF_vs_XGB_agreement", index=False)
    imp.to_excel(xw, sheet_name="Importance_by_model", index=False)
    check.to_excel(xw, sheet_name="Check", index=False)

log.info("Saved figure and workbook in %s | %.0f s", OUT, time.time() - t0)
