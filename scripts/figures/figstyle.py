"""Shared style of the paper figures. Two-column paper: full width 6.875 in, column 3.25 in. Figures go to <AFR_WORK>/results/figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.paths import RESULTS_ROOT  # noqa: E402

OUT = RESULTS_ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0b0b0b"
INK2 = "#52514e"
RULE = "#d9d8d2"
FILL = "#f3f2ee"
BLUE = "#2a78d6"     # categorical slot 1 (MVTec AD / one noise)
ORANGE = "#eb6834"   # slot 2 (VisA / two independent noises)
AQUA = "#1baf7a"     # slot 3 (one antithetic pair)
VIOLET = "#6250d6"
CMAP = "inferno"
W_FULL, W_COL = 6.875, 3.25

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.4, "pdf.fonttype": 42,
    "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})


def load_img(path, size=256):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR))


def tile(ax, arr, cmap=None, vmin=None, vmax=None, mask=None, mask_color="#39ff14", lw=0.6, border=None):
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear" if arr.ndim == 2 else "nearest")
    if mask is not None:
        ax.contour(mask, [0.5], colors=mask_color, linewidths=lw)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(border is not None)
        if border is not None:
            s.set_edgecolor(border)
            s.set_linewidth(0.8)


def axes_in(fig, x, y, w, h):
    """Axes placed in inches from the bottom-left corner of the figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def box(fig, x, y, w, h, text="", fc=FILL, ec=INK2, lw=0.7, fs=7.5, color=INK, r=0.06, weight="normal", style="normal"):
    W, H = fig.get_size_inches()
    p = FancyBboxPatch((x / W, y / H), w / W, h / H, boxstyle=f"round,pad=0,rounding_size={r / W}", transform=fig.transFigure,
                       fc=fc, ec=ec, lw=lw, zorder=1)
    fig.patches.append(p)
    if text:
        fig.text((x + w / 2) / W, (y + h / 2) / H, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, style=style,
                 zorder=3)
    return p


def arrow(fig, x0, y0, x1, y1, color=INK2, lw=0.8, style="-|>", ms=6, ls="-", connection="arc3"):
    W, H = fig.get_size_inches()
    a = FancyArrowPatch((x0 / W, y0 / H), (x1 / W, y1 / H), transform=fig.transFigure, arrowstyle=style, mutation_scale=ms, color=color,
                        lw=lw, linestyle=ls, connectionstyle=connection, zorder=2)
    fig.patches.append(a)
    return a


def text(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    return fig.text(x / W, y / H, s, **kw)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")
