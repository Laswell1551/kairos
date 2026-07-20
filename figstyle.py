"""High-end publication figure style for the KAIROS paper (Elsevier cas-sc, single column).

Import `apply_style()` once, then use the KAIROS palette and helpers.
Designed to visually match a polished IPM/IEEE paper: serif text, CM math,
trimmed spines, inward ticks, restrained colorblind-safe palette.
"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

# ---- Colorblind-safe, "high-end" muted palette -----------------------------
PALETTE = {
    "indigo":    "#2C3E76",  # primary
    "vermilion": "#C1432E",  # accent / "ours" highlight
    "teal":      "#2E8B8B",
    "gold":      "#C99A2E",
    "gray":      "#5A5A5A",
    "violet":    "#6A4C93",
    "stable":    "#3F8E5B",  # green  (EVOLVE-style "stable/low" shade)
    "evolve":    "#C1432E",  # red    (EVOLVE-style "evolving/high" shade)
}
SERIES = [PALETTE[k] for k in ("indigo", "vermilion", "teal", "gold", "violet", "gray")]
OURS = PALETTE["vermilion"]

# single-column ~3.5in; double-column ~7.16in for cas-sc
COL1, COL2 = 3.5, 7.16


def apply_style():
    mpl.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "axes.axisbelow": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
        "figure.constrained_layout.use": True,
    })


def trim(ax):
    """Trim the top/right spines for a cleaner look."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel(ax, label, dx=-0.02, dy=1.04):
    ax.text(dx, dy, label, transform=ax.transAxes, fontweight="bold",
            fontsize=9.5, va="bottom", ha="left")


def illustrative(fig, text="Illustrative (synthetic data) — regenerate with real experiments"):
    """Stamp a removable note so synthetic figures are never mistaken for results."""
    fig.text(0.995, 0.005, text, ha="right", va="bottom",
             fontsize=5.5, style="italic", color="#9A9A9A")


def save(fig, name, outdir=None):
    if outdir is None:
        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  saved {outdir}/{name}.pdf (+png)")
