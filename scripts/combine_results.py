"""Put every result table of every step into one Excel file: reports/all_results.xlsx

Run from the project folder:   .venv/Scripts/python.exe scripts/combine_results.py
The first sheet, Contents, lists every table and the workbook it comes from.
The separate workbooks in results/ are not changed (later steps read them).
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "all_results.xlsx"


def step_order(folder):
    """Step16_2_... -> (16, 2, ''), Step16_2b_... -> (16, 2, 'b'), Step17_PH_... -> (17, 0, '')."""
    m = re.match(r"Step(\d+)(?:_(\d+)([a-z]?))?_", folder.name + "_")
    return (int(m.group(1)), int(m.group(2) or 0), m.group(3) or "") if m else (999, 0, "")


def step_label(folder):
    a, b, c = step_order(folder)
    return f"{a}.{b}{c}" if b else str(a)


folders = sorted((d for d in (ROOT / "results").iterdir() if d.is_dir()), key=step_order)
contents, used = [], set()

with pd.ExcelWriter(OUT, engine="openpyxl") as writer:
    pd.DataFrame().to_excel(writer, sheet_name="Contents")           # placeholder, filled at the end
    for folder in folders:
        label = step_label(folder)
        for workbook in sorted(folder.glob("*.xlsx")):
            with pd.ExcelFile(workbook) as xf:
                for sheet in xf.sheet_names:
                    table = pd.read_excel(xf, sheet_name=sheet)
                    name = f"{label} {sheet}"[:31]                   # Excel allows 31 characters
                    k = 2
                    while name.lower() in used:                      # keep names unique after cutting
                        name = f"{label} {sheet}"[:31 - len(str(k)) - 1] + f"~{k}"
                        k += 1
                    used.add(name.lower())
                    table.to_excel(writer, sheet_name=name, index=False)
                    contents.append(dict(Step=label, Sheet_in_this_file=name,
                                         Source=f"results/{folder.name}/{workbook.name}",
                                         Source_sheet=sheet, Rows=len(table), Columns=table.shape[1]))
    pd.DataFrame(contents).to_excel(writer, sheet_name="Contents", index=False)
    ws = writer.sheets["Contents"]
    for col, width in zip("ABCDEF", (7, 33, 80, 34, 7, 9)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A2"

print(f"{len(contents)} tables from {len(folders)} steps -> {OUT}")