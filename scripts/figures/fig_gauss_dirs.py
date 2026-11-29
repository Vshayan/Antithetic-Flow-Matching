"""Figure 3: normal features spread differently along different directions.

A 2-D Gaussian with its samples, the 1-sigma and 2-sigma ellipses, the two
eigenvectors drawn to the 2-sigma ellipse, and the size of the noise at a heavy
and a light level (dashed circles).

Output: fig_gauss_dirs.pdf, 234 x 120.96 bp (same footprint as the old figure),
typeset by pdflatex with the fonts of the paper (Times text, Computer Modern math).

Usage: python scripts/figures/fig_gauss_dirs.py [output.pdf]
"""
import sys

import matplotlib as mpl

mpl.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, Polygon

mpl.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage{times}\usepackage{amsmath,amssymb}",
    "font.family": "serif",
    "font.size": 7,
})

# ---------------------------------------------------------------- style
W, H = 234.0, 120.96           # canvas in bp; one unit of the axes is 1 bp
INK = "#1F2328"                # text, eigenvectors
MUTED = "#5B6470"              # secondary text, leaders
DOT = "#98A1AD"                # samples
ELL = "#56606D"                # ellipse outlines
FILL2, FILL1 = "#EEF1F5", "#DFE5EC"   # 2-sigma and 1-sigma areas
BLUE = "#2F6DB5"               # heavy noise
HEAVY_FILL = "#F5F8FC"         # inside of the heavy-noise circle
GREEN = "#12855A"              # light noise

# ---------------------------------------------------------------- geometry
C = np.array([117.0, 60.6])    # mean
THETA = np.deg2rad(20.0)       # direction of the loose eigenvector
S1, S2 = 20.5, 5.8             # standard deviations sqrt(lambda_1), sqrt(lambda_2) in bp
R_HEAVY, R_LIGHT = 54.0, 17.0  # size of the noise at the two levels
N, SEED = 260, 76

U1 = np.array([np.cos(THETA), np.sin(THETA)])    # loose direction
U2 = np.array([-np.sin(THETA), np.cos(THETA)])   # stable direction


def mix(c, base, a):
    """Colour c laid over colour base with opacity a, as an opaque colour."""
    c, base = np.array(mpl.colors.to_rgb(c)), np.array(mpl.colors.to_rgb(base))
    return tuple(a * c + (1 - a) * base)


def arrow(ax, p0, p1, color=INK, lw=1.0, head=4.2, width=3.2, notch=0.28, z=7):
    """Straight arrow with a stealth head; all lengths in bp."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = (p1 - p0) / np.hypot(*(p1 - p0))
    n = np.array([-u[1], u[0]])
    base = p1 - head * u
    end = base + notch * head * u
    ax.plot([p0[0], end[0]], [p0[1], end[1]], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.add_patch(Polygon([p1, base + n * width / 2, end, base - n * width / 2],
                         closed=True, fc=color, ec=color, lw=0, zorder=z))


def leader(ax, p_label, p_target, color=MUTED, gap=1.6):
    """Thin callout line from a label towards the thing it names, stopping just short of it."""
    p_label, p_target = np.asarray(p_label, float), np.asarray(p_target, float)
    u = (p_target - p_label) / np.hypot(*(p_target - p_label))
    end = p_target - gap * u
    ax.plot([p_label[0], end[0]], [p_label[1], end[1]], color=color, lw=0.45,
            solid_capstyle="round", zorder=8)


def main(out):
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    deg = np.rad2deg(THETA)

    # noise at the heavy level: larger than all normal variation
    ax.add_patch(Circle(C, R_HEAVY, fc=HEAVY_FILL, ec=HEAVY_FILL, lw=0, zorder=1))

    # the Gaussian: 2-sigma and 1-sigma areas
    e2 = Ellipse(C, 4 * S1, 4 * S2, angle=deg, fc=FILL2, ec=FILL2, lw=0, zorder=2)
    e1 = Ellipse(C, 2 * S1, 2 * S2, angle=deg, fc=FILL1, ec=FILL1, lw=0, zorder=2)
    ax.add_patch(e2)
    ax.add_patch(e1)

    # noise at the light level: a tinted disc. The tint is mixed into each area it covers
    # (three clipped copies) so that the PDF needs no transparency.
    for base, clip in [(HEAVY_FILL, None), (FILL2, e2), (FILL1, e1)]:
        tint = mix(GREEN, base, 0.09)
        disc = Circle(C, R_LIGHT, fc=tint, ec=tint, lw=0, zorder=3)
        ax.add_patch(disc)
        if clip is not None:
            disc.set_clip_path(clip)

    # samples and outlines
    rng = np.random.default_rng(SEED)
    z = rng.standard_normal((N, 2))
    pts = C + z[:, :1] * S1 * U1 + z[:, 1:] * S2 * U2
    ax.scatter(pts[:, 0], pts[:, 1], s=1.9, fc=DOT, ec=DOT, lw=0, zorder=4)
    ax.add_patch(Ellipse(C, 4 * S1, 4 * S2, angle=deg, fc="none", ec=ELL, lw=0.5, zorder=5))
    ax.add_patch(Ellipse(C, 2 * S1, 2 * S2, angle=deg, fc="none", ec=ELL, lw=0.5, zorder=5))

    # noise circles (dashed)
    ax.add_patch(Circle(C, R_LIGHT, fc="none", ec=GREEN, lw=1.0, ls=(0, (3.2, 1.8)), zorder=6))
    ax.add_patch(Circle(C, R_HEAVY, fc="none", ec=BLUE, lw=1.0, ls=(0, (3.2, 1.8)), zorder=6))

    # eigenvectors, drawn to the 2-sigma ellipse
    tip1, tip2 = C + 2 * S1 * U1, C + 2 * S2 * U2
    arrow(ax, C, tip1, lw=1.1, head=4.6, width=3.4)
    arrow(ax, C, tip2, lw=1.1, head=3.6, width=3.0)
    ax.add_patch(Circle(C, 1.7, fc=INK, ec="white", lw=0.5, zorder=9))

    # ---------------------------------------------------------- labels
    t = dict(fontsize=7.5, color=INK, zorder=10)
    # the two directions: callouts in the upper corners
    ax.text(W - 3, 98.0, "loose direction,", ha="right", va="baseline", **t)
    ax.text(W - 3, 89.3, r"large $\lambda_1$", ha="right", va="baseline", **t)
    leader(ax, (W - 54.5, 92.5), tip1)
    ax.text(3, 98.0, "stable direction,", ha="left", va="baseline", **t)
    ax.text(3, 89.3, r"small $\lambda_2$", ha="left", va="baseline", **t)
    leader(ax, (57.5, 92.5), tip2)

    # the two noise levels: each label sits on its circle
    a = np.deg2rad(-40)
    p = C + R_HEAVY * np.array([np.cos(a), np.sin(a)])
    ax.text(p[0] + 4.5, p[1] - 2.0, "heavy noise", ha="left", va="center", fontsize=7.5, color=BLUE, zorder=9)
    a = np.deg2rad(-52)
    p = C + R_LIGHT * np.array([np.cos(a), np.sin(a)])
    ax.text(p[0] + 3.0, p[1] - 4.6, "light noise", ha="left", va="center", fontsize=7.5, color=GREEN, zorder=9)

    # the samples: callout in the lower left corner
    ax.text(3, 26.0, r"normal patch", ha="left", va="baseline", fontsize=7.5, color=MUTED, zorder=9)
    ax.text(3, 17.3, r"features", ha="left", va="baseline", fontsize=7.5, color=MUTED, zorder=9)
    target = C - 1.55 * S1 * U1 - 0.9 * S2 * U2
    nearest = pts[np.argmin(np.hypot(*(pts - target).T))]   # end the callout on a real sample
    leader(ax, (46.5, 27.5), nearest, gap=1.4)

    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_gauss_dirs.pdf")
