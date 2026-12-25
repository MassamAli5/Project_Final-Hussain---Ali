"""
RUN ALL — explainable ML evaluation of metamorphic geothermobarometers
=======================================================================
One file runs the whole project, step by step, in the right order.

The notebook notebooks/01_geothermobarometer_ML_pipeline.ipynb runs the same code
with explanations. This file is the terminal alternative: each step runs as its own
Python process.

Every step writes:
    results/<Step name>/   workbook (.xlsx) and other result files
    figures/<Step name>/   figures (.png, .pdf)
    logs/<Step name>.log   log
A summary of the run is written to logs/run_all_summary.txt.

Options (terminal, from the project folder)
-------------------------------------------
    python scripts/run_all.py                  every step (about 11 hours on the authors' PC)
    python scripts/run_all.py --skip-slow      skip Step 18.6 robustness checks (saves about 10 hours)
    python scripts/run_all.py --from 18.2      start at Step 18.2 (earlier results must exist)
    python scripts/run_all.py --only 16.1      run one step
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
DATA = PROJECT / "data" / "raw"
LOGS = PROJECT / "logs"

# (step id, script, what it does, slow?) — order matters: later steps read earlier outputs
STEPS = [
    ("16.1", "Step16_1_Baseline_Validation.py", "GBPQ baseline checked against GASP (S3)", False),
    ("16.2", "Step16_2_GHPQ_Accuracy_and_ML_Error_Analysis.py", "GHPQ accuracy and ML error analysis", False),
    ("16.2b", "Step16_2b_SHAP_RF_vs_XGBoost.py", "SHAP: random forest vs XGBoost", False),
    ("16.3", "Step16_3_GHPQ_ML_Correction.py", "GHPQ ML correction ladder", False),
    ("16.4", "Step16_4_GHPQ_Applicability.py", "GHPQ applicability rules", False),
    ("17", "Step17_PH_Hbl_Barometers.py", "Hbl-Pl and Hbl barometers", False),
    ("17.1", "Step17_1_Reliability_Checks.py", "Barometer recalculation checks", False),
    ("18.1", "Step18_1_Experimental_Validation.py", "Validation against experiments (S1, S2)", False),
    ("18.2", "Step18_2_GrtHbl_Thermometers.py", "Grt-Hbl thermometers", False),
    ("18.3", "Step18_3_HblPl_Thermometers.py", "Hbl-Pl thermometers", False),
    ("18.4", "Step18_4_Synthesis_All_Methods.py", "Synthesis of all methods", False),
    ("18.5", "Step18_5_Calibration_Characteristics.py", "Calibration characteristics", False),
    ("18.6", "Step18_6_Robustness_Checks.py", "Robustness checks", True),
    ("18.7", "Step18_7_Lithology_Applicability.py", "Applicability by rock type", False),
    ("18.8", "Step18_8_Chemistry_Applicability.py", "Applicability by mineral chemistry", False),
    ("19", "Step19_GHPQ90_Correction_Tool.py", "GHPQ90 correction tool and calculator", False),
]


def main():
    ap = argparse.ArgumentParser(description="Run the geothermobarometer ML project.")
    ap.add_argument("--from", dest="start", help="first step to run, e.g. 18.2")
    ap.add_argument("--only", help="run just this step, e.g. 16.1")
    ap.add_argument("--skip-slow", action="store_true", help="skip Step 18.6 (saves about 10 hours)")
    args = ap.parse_args()

    ids = [s[0] for s in STEPS]
    for v in (args.start, args.only):
        if v and v not in ids:
            sys.exit(f"Unknown step '{v}'. Choose from: {', '.join(ids)}")
    todo = STEPS
    if args.only:
        todo = [s for s in STEPS if s[0] == args.only]
    elif args.start:
        todo = STEPS[ids.index(args.start):]
    if args.skip_slow:
        todo = [s for s in todo if not s[3]]

    missing = [f for f in ("S1.xls", "S2.xls", "S3.xls", "S4.xls") if not (DATA / f).exists()]
    if missing:
        sys.exit(f"Missing data files in {DATA}: {', '.join(missing)}")
    LOGS.mkdir(exist_ok=True)

    print(f"Project : {PROJECT}\nPython  : {sys.executable}\nSteps   : {len(todo)}\n", flush=True)
    results, t_all = [], time.time()
    for i, (sid, script, what, _) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] Step {sid} - {what} ...", flush=True)
        t0 = time.time()
        # each step runs in its own Python process, so steps cannot interfere with each other
        r = subprocess.run([sys.executable, str(SCRIPTS / script)], cwd=PROJECT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        mins = (time.time() - t0) / 60
        ok = r.returncode == 0
        results.append((sid, script, ok, mins))
        print(f"      {'done' if ok else 'FAILED'} in {mins:.1f} min", flush=True)
        if not ok:
            err = (r.stderr or r.stdout).strip().splitlines()[-15:]
            print("      Last lines of the error:\n        " + "\n        ".join(err), flush=True)
            print(f"\nStopped: later steps need the outputs of Step {sid}.\n"
                  f"Fix the problem, then continue with:  python scripts/run_all.py --from {sid}")
            break

    total = (time.time() - t_all) / 60
    lines = [f"Run finished {time.strftime('%Y-%m-%d %H:%M')} | total {total:.1f} min", ""]
    lines += [f"Step {sid:<6} {'OK    ' if ok else 'FAILED'} {mins:6.1f} min  {script}"
              for sid, script, ok, mins in results]
    (LOGS / "run_all_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nResults: {PROJECT / 'results'}\nFigures: {PROJECT / 'figures'}\nLogs:    {LOGS}")
    sys.exit(0 if all(r[2] for r in results) else 1)


if __name__ == "__main__":
    main()
