# An Explainable Machine-Learning-Based Evaluation of Geothermobarometer Performance

**Hbl + Pl + Qtz ± Grt metamorphic mineral assemblages: insights from mineral chemistry and calibration characteristics**

Hussain Rabbani<sup>a</sup> and Massam Ali<sup>b,c</sup>
<sup>a</sup> College of Earth and Planetary Sciences, University of Chinese Academy of Sciences (UCAS)
<sup>b</sup> Institute of Geochemistry, Chinese Academy of Sciences (CAS)
<sup>c</sup> University of Chinese Academy of Sciences (UCAS)

Can machine learning evaluate 16 published geothermobarometers for Hbl + Pl + Qtz ± Grt rocks: how accurate
each one is, which mineral compositions control its errors, whether ML can correct it, and in which rocks it
can be trusted? The full answer is in `reports/Geothermobarometers_Report.pdf`.

## Result in brief

| Item | Result |
|---|---|
| Data | 88 natural rocks from 44 publications (S4), 129 experiments (S1, S2), 2,084 metapelites (S3) |
| Reference | GBPQ + GB00; GBPQ reproduces GASP with RMSE 0.45 kbar (0.44 kbar inside the natural P-T window) |
| As published | No method beats a simple mean guess; seven are significantly worse |
| Best after ML correction | GHPQ90: MAE 1.43 → 0.52 kbar, the only method that adds information beyond the mineral chemistry |
| Thermometers | All six Grt-Hbl thermometers reach 29-37 °C after correction, but no better than chemistry alone |
| Verdicts | No method class A; GHPQ90 class B; nine class C; six class D |

## Project structure

```
Project_Final Hussain & Ali/
├── data/
│   └── raw/            S1.xls - S4.xls (input tables, never changed) + README.md
├── notebooks/          01_geothermobarometer_ML_pipeline.ipynb  <- all the analysis code, step by step
├── results/            one folder per step: workbooks (.xlsx), JSON, the GHPQ90 model and calculator
├── figures/            one folder per step: figures (.png, .pdf)
├── reports/            Geothermobarometers_Report.pdf, its LaTeX source (latex/) and the Word version
├── scripts/            the 16 step scripts, run_all.py (terminal runner) and GHPQ90_correct.py
├── logs/               one log per step, run summaries and AI_use_log.md
├── requirements.txt
├── README.md
└── .gitignore
```

The notebook and the scripts contain the same code. The notebook is split at the scripts' own section
headers and explains each step; the scripts are the terminal alternative.

## Reproduce (Windows, VS Code)

Open the project folder in VS Code, then in a terminal (**Terminal → New Terminal**):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

1. Open `notebooks/01_geothermobarometer_ML_pipeline.ipynb`.
2. Click **Select Kernel** (top right) and choose `.venv`.
3. Click **Restart**, then **Run All**.

By default the slow Step 18.6 (about 10 hours) is **not re-run**: its saved results in `results/` are used,
and the rest takes about an hour on the authors' PC. To run everything, set `RERUN_SLOW_STEPS = True` in
the settings cell (section 4.1). To continue after a problem, set `START_FROM = "18.2"` (for example).

Terminal alternative, from the project folder:

```powershell
.\.venv\Scripts\python.exe scripts\run_all.py --skip-slow     # every step except 18.6
.\.venv\Scripts\python.exe scripts\run_all.py --only 16.1     # one step
```

All random steps use seed 20261219. Every step writes `results/<step>/`, `figures/<step>/` and `logs/<step>.log`.

## Steps

| Step | What it does | Report | Time* |
|---|---|---|---|
| 16.1 | GBPQ reference barometer checked against GASP (S3) | §2.2, Fig. 2 | < 1 min |
| 16.2 | GHPQ89/90/00 accuracy and ML error analysis | §3.3 | 2 min |
| 16.2b | SHAP of random forest and XGBoost separately | §3.3, Fig. 4 | < 1 min |
| 16.3 | GHPQ correction ladder | §3.3, Figs. 3, 5 | 3 min |
| 16.4 | GHPQ applicability rules | §1.3, Fig. 18 | < 1 min |
| 17 | Hbl-Pl07, Hbl-Pl15 and Hbl97 barometers | §3.2, Tables 4, 5 | 5 min |
| 17.1 | Recalculation check of those barometers | §2.1 | < 1 min |
| 18.1 | Accuracy against experiments (S1, S2) | Table 4 | < 1 min |
| 18.2 | Six Grt-Hbl thermometers | §3.4, Figs. 6-8 | 22 min |
| 18.3 | Hbl-Pl and Hbl thermometers | §3.5, Figs. 9, 10 | 12 min |
| 18.4 | Synthesis of all 16 methods, verdicts | Tables 4, 5, §3.8, Fig. 18 | 8 min |
| 18.5 | Calibration characteristics | Table 2, §3.10 | < 1 min |
| 18.6 | Robustness checks | §3.9 | about 10 h |
| 18.7 | Applicability by rock type | §3.6, Figs. 11, 12 | < 1 min |
| 18.8 | Applicability by mineral chemistry | §3.7, Figs. 13-17 | 1 min |
| 19 | GHPQ90 correction tool and Excel calculator | not in the report | < 1 min |

\* Start-to-end time in the step logs of the authors' run (23-24 December 2026).

## Does the project reproduce the report?

The last section of the notebook checks this.

- **Numbers.** All 173 values of report Tables 4 and 5 match `results/Step18_4_Synthesis_All_Methods`, and
  the numbers checked in the text (baseline, correction ladder, paired and permutation tests, robustness)
  match the step workbooks.
- **Figures.** Figures 2, 3, 4, 5, 7, 8 and 18 are identical to files in `figures/`. Figures 6 and 9-17 show the
  same values with a different layout (titles removed, panels selected or enlarged); **the code that drew
  those report versions is not in this project**. Figure 1 is a schematic.
- **Re-run.** A fresh run of the notebook on Linux (`logs/verification_2026-12-25.md`) reproduced every result
  without XGBoost exactly. Results that use XGBoost differed slightly, because XGBoost is not bit-identical across
  operating systems: 172 of the 173 table values and all 16 verdicts stayed the same. One report sentence is
  borderline: corrected Hbl-Pl90 beats the mean guess with Holm p = 0.044 in the saved run and 0.054 in the fresh run.

## Correcting new rocks with GHPQ90

Fill `results/Step19_GHPQ90_Correction_Tool/GHPQ90_Correction_Calculator.xlsx`, then:

```powershell
.\.venv\Scripts\python.exe scripts\GHPQ90_correct.py my_rocks.xlsx
```

## Notes

- The scripts were moved from the earlier `DS_Pipeline` layout (`data/`, `outputs/`) to this one. Only their
  folder paths changed (1-10 lines per script); the analysis code is unchanged.
- In the saved logs, Steps 16.1 and 16.2 were last run on 24 December 22:50, after the other steps
  (23-24 December). `logs/run_all_summary_2026-12-24.txt` is the summary of an earlier run; its 388 min for
  Step 17 does not match Step 17's own log (5 min).
- Cross-validation is nested GroupKFold by publication (5 outer folds × 3 repeats, 4 inner folds).
  "Leave-one-publication-out" describes the mean-guess baselines and robustness check R3.
- AI assistance is recorded in `logs/AI_use_log.md`.
