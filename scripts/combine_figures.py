"""Put every PNG in figures/ into one PDF, one figure per page: reports/all_figures.pdf

Run from the project folder:   .venv/Scripts/python.exe scripts/combine_figures.py
The separate PNG files are not changed.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "all_figures.pdf"


def step_order(folder):
    """Step16_2_... -> (16, 2, ''), Step16_2b_... -> (16, 2, 'b'), Step17_PH_... -> (17, 0, '')."""
    m = re.match(r"Step(\d+)(?:_(\d+)([a-z]?))?_", folder.name + "_")
    return (int(m.group(1)), int(m.group(2) or 0), m.group(3) or "") if m else (999, 0, "")


folders = sorted((d for d in (ROOT / "figures").iterdir() if d.is_dir()), key=step_order)
pngs = [p for d in folders for p in sorted(d.glob("*.png"))]

with PdfPages(OUT) as pdf:
    for p in pngs:
        im = Image.open(p).convert("RGB")
        im.thumbnail((2000, 2000))                 # keeps the PDF a reasonable size
        w, h = im.size
        height = 11 * h / w
        fig = plt.figure(figsize=(11, height + 0.5))
        ax = fig.add_axes([0, 0, 1, height / (height + 0.5)])
        ax.imshow(im)
        ax.axis("off")
        fig.text(0.01, 0.985, f"{p.parent.name}  /  {p.name}", va="top", fontsize=10)
        pdf.savefig(fig, dpi=160)
        plt.close(fig)

print(f"{len(pngs)} figures from {len(folders)} steps -> {OUT}")