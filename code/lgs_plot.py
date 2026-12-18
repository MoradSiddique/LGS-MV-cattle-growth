"""Publication figure style: one font family, 8 pt text, journal column widths, and every figure
written as 600-dpi PNG plus vector PDF and SVG (text kept as text)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from config import OUT_FIG

SINGLE = 3.5      # inches, single column
DOUBLE = 7.2      # inches, double column

# Validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red)
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
PROPOSED_C = CAT[0]
NEUTRAL = "#8c8a85"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"


def setup():
    fams = {f.name for f in font_manager.fontManager.ttflist}
    family = "Arial" if "Arial" in fams else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "figure.titlesize": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
        "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 150,
    })


def panel_label(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {}), ("svg", {})):
        fig.savefig(OUT_FIG / f"{name}.{ext}", **kw)
    plt.close(fig)
    print("saved", name)
