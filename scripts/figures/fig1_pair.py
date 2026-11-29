"""Figure 1: independent noise draws against one antithetic pair.

Both sketches and both patch maps come from one 2-D toy model. Normal data lie on an
arc, a noisy input is Z = t x + (1 - t) eps, and the prediction drawn for it is the
exact posterior mean E[x | Z] under the arc distribution. The noise draws shown in the
sketches are fixed values picked so that the marks do not overlap; where the
predictions, their mean and the residuals land is computed, not drawn by hand.
In the patch maps every patch gets one random draw (top) or that same draw and its
mirror image (bottom); both maps share one colour scale.

Output: fig1_pair.pdf, 234 x 148.42 bp (same aspect ratio as the old figure), typeset
by pdflatex with the fonts of the paper (Times text, Computer Modern math).

Usage: python scripts/figures/fig1_pair.py [output.pdf]
"""
import sys

import matplotlib as mpl

mpl.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

mpl.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage{times}\usepackage{amsmath,amssymb}",
    "font.family": "serif",
    "font.size": 7,
})

# ---------------------------------------------------------------- style
W, H = 234.0, 148.42            # canvas in bp; one unit of the axes is 1 bp
PH = 72.4                       # panel height
INK = "#1F2328"
MUTED = "#5B6470"
DATA = "#A4ACB8"                # normal data points
BAND = "#E2E6EC"                # the manifold under the points
BLUE = "#2F6DB5"                # noisy inputs and predictions
RED = "#C9372C"                 # defect
ORANGE = "#E08600"              # residual (the quantity the maps show)
ORANGE_TXT = "#A85800"
GREEN = "#12855A"               # mean of the pair
PANEL = {"base": ("#F6F7F9", "#C5CBD3"), "ours": ("#F0F8F3", "#8CC5A6")}
CMAP = mpl.colormaps["inferno"]

# ---------------------------------------------------------------- toy model (panel coordinates, bp)
R = 135.0                       # radius of the arc of normal data
TOP = np.array([72.0, 41.5])    # highest point of the arc
ARC_C = TOP - np.array([0.0, R])
PHI_MAX = np.deg2rad(25.0)      # the arc spans +-25 degrees
THICK = 1.5                     # thickness of the data around the arc
ORIGIN = np.array([55.0, -107.0])  # origin of the feature space (far below the panel)
T = 0.80                        # noise level; t = 1 is clean data
SIGMA = 6.7                     # (1 - t) * one unit of noise, in bp
PHI_DEFECT, D_DEFECT = np.deg2rad(-15.5), 18.5   # the defect sits 18.5 bp off the arc
PHI_NORMAL = np.deg2rad(13.0)


def on_arc(phi, off=0.0):
    """Point at angle phi (from the vertical) on the arc, moved `off` bp outwards."""
    phi = np.asarray(phi, float)
    n = np.stack([np.sin(phi), np.cos(phi)], -1)
    return ARC_C + (R + np.asarray(off, float)[..., None]) * n


_rng = np.random.default_rng(0)
ATOMS = on_arc(_rng.uniform(-PHI_MAX * 1.3, PHI_MAX * 1.3, 8000), _rng.normal(0, THICK, 8000))


def local(phi, eps):
    """Noise given along (tangent, normal) of the arc at angle phi -> canvas x, y. A rotation, so still N(0, I)."""
    eps = np.atleast_2d(eps)
    tau, nrm = np.array([np.cos(phi), -np.sin(phi)]), np.array([np.sin(phi), np.cos(phi)])
    return eps[:, :1] * tau + eps[:, 1:] * nrm


def noisy(x, eps):
    """Z = t x + (1 - t) eps, with eps in units of the noise standard deviation."""
    return ORIGIN + T * (np.asarray(x, float) - ORIGIN) + SIGMA * np.asarray(eps, float)


def predict(z):
    """Exact posterior mean E[x | Z = z] under the arc distribution."""
    z = np.atleast_2d(z)
    centres = ORIGIN + T * (ATOMS - ORIGIN)
    d2 = ((z[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
    w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * SIGMA ** 2))
    return (w[:, :, None] * ATOMS[None]).sum(1) / w.sum(1, keepdims=True)


X_DEFECT = on_arc(PHI_DEFECT, D_DEFECT)
X_NORMAL = on_arc(PHI_NORMAL)

# noise draws shown in the sketches, in units of the noise standard deviation
EPS_DEFECT = local(PHI_DEFECT, [[-1.65, 0.20], [-0.85, -0.75], [-0.10, 0.40], [0.75, -0.60], [1.60, 0.15]])
EPS_NORMAL = local(PHI_NORMAL, [[-1.70, 0.35], [-0.95, -0.20], [0.90, 0.45], [1.75, -0.15]])
PAIR_DEFECT = local(PHI_DEFECT, [1.55, -0.30])[0]    # eps_+ ; eps_- = -eps_+
PAIR_NORMAL = local(PHI_NORMAL, [1.45, 0.20])[0]

# ---------------------------------------------------------------- drawing helpers


class Panel:
    """Draws in panel coordinates; (ox, oy) is the lower left corner of the panel on the canvas."""

    def __init__(self, ax, ox, oy):
        self.ax, self.o = ax, np.array([ox, oy], float)

    def p(self, q):
        return np.asarray(q, float) + self.o

    def line(self, pts, **kw):
        pts = self.p(pts)
        kw.setdefault("solid_capstyle", "round")
        self.ax.plot(pts[:, 0], pts[:, 1], **kw)

    def arrow(self, p0, p1, color, lw=0.7, head=3.0, width=2.3, notch=0.25, a=0.0, b=0.0, z=4):
        """Straight arrow with a stealth head; `a` and `b` shorten it at the start and the end."""
        p0, p1 = self.p(p0), self.p(p1)
        u = (p1 - p0) / np.hypot(*(p1 - p0))
        n = np.array([-u[1], u[0]])
        p0, p1 = p0 + a * u, p1 - b * u
        base = p1 - head * u
        end = base + notch * head * u
        self.ax.plot([p0[0], end[0]], [p0[1], end[1]], color=color, lw=lw, solid_capstyle="butt", zorder=z)
        self.ax.add_patch(Polygon([p1, base + n * width / 2, end, base - n * width / 2],
                                  closed=True, fc=color, ec=color, lw=0, zorder=z))

    def dot(self, c, r=2.0, filled=True, color=BLUE, z=6):
        c = self.p(c)
        if filled:
            self.ax.add_patch(Circle(c, r, fc=color, ec="white", lw=0.5, zorder=z))
        else:
            self.ax.add_patch(Circle(c, r - 0.4, fc="white", ec=color, lw=0.9, zorder=z))

    def square(self, c, s=3.7, filled=True, color=BLUE, z=6):
        c = self.p(c)
        if filled:
            self.ax.add_patch(Rectangle(c - s / 2, s, s, fc=color, ec="white", lw=0.5, zorder=z))
        else:
            s -= 0.8
            self.ax.add_patch(Rectangle(c - s / 2, s, s, fc="white", ec=color, lw=0.9, zorder=z))

    def star(self, c, r=4.6, color=RED, z=8):
        c = self.p(c)
        ang = np.pi / 2 + np.arange(10) * np.pi / 5
        rad = np.where(np.arange(10) % 2 == 0, r, 0.42 * r)
        pts = c + np.stack([rad * np.cos(ang), rad * np.sin(ang)], -1)
        self.ax.add_patch(Polygon(pts, closed=True, fc=color, ec="white", lw=0.5, joinstyle="round", zorder=z))

    def ring(self, c, r=3.9, z=7):
        self.ax.add_patch(Circle(self.p(c), r, fc="white", ec=INK, lw=1.1, zorder=z))

    def diamond(self, c, r=2.7, color=GREEN, z=9):
        c = self.p(c)
        pts = c + r * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
        self.ax.add_patch(Polygon(pts, closed=True, fc=color, ec="white", lw=0.5, joinstyle="round", zorder=z))

    def text(self, q, s, **kw):
        q = self.p(q)
        kw.setdefault("fontsize", 7)
        kw.setdefault("color", INK)
        kw.setdefault("va", "baseline")
        kw.setdefault("zorder", 10)
        return self.ax.text(q[0], q[1], s, **kw)


def frame(ax, oy, kind):
    fc, ec = PANEL[kind]
    ax.add_patch(FancyBboxPatch((0.4, oy), W - 0.8, PH, boxstyle="round,pad=0,rounding_size=4.0",
                                fc=fc, ec=ec, lw=0.6, zorder=0))


def manifold(pn, seed=3, n=230):
    """The arc of normal data: a soft band with sample points on it."""
    phi = np.linspace(-PHI_MAX, PHI_MAX, 120)
    pn.line(on_arc(phi), color=BAND, lw=6.0, solid_capstyle="round", zorder=1)
    rng = np.random.default_rng(seed)
    pts = pn.p(on_arc(rng.uniform(-PHI_MAX, PHI_MAX, n), np.clip(rng.normal(0, THICK, n), -1.8 * THICK, 1.8 * THICK)))
    pn.ax.scatter(pts[:, 0], pts[:, 1], s=1.5, fc=DATA, ec=DATA, lw=0, zorder=2)


# ---------------------------------------------------------------- patch maps
GRID = 10
MASK = np.zeros((GRID, GRID), bool)             # the defect; row 0 is the top row
for r, c in [(3, 5), (3, 6), (4, 4), (4, 5), (4, 6), (5, 5), (5, 6)]:
    MASK[r, c] = True


def patch_residuals(seed=41):
    """Squared residual of every patch for one draw and for the antithetic pair of that draw."""
    rng = np.random.default_rng(seed)
    n = GRID * GRID
    mask = MASK.ravel()
    phi = rng.uniform(-0.8 * PHI_MAX, 0.8 * PHI_MAX, n)
    off = np.where(mask, D_DEFECT * rng.uniform(0.9, 1.15, n), rng.normal(0, THICK, n))
    x = on_arc(phi, off)
    eps = rng.standard_normal((n, 2))
    plus, minus = predict(noisy(x, eps)), predict(noisy(x, -eps))
    one = ((plus - x) ** 2).sum(1)
    pair = ((0.5 * (plus + minus) - x) ** 2).sum(1)
    return one.reshape(GRID, GRID), pair.reshape(GRID, GRID)


def outline(mask):
    """Closed boundary loops of a cell mask, as lists of grid corners (col, row)."""
    edges = {}
    for r, c in zip(*np.nonzero(mask)):
        for (a, b), (dr, dc) in [(((c, r), (c + 1, r)), (-1, 0)), (((c + 1, r), (c + 1, r + 1)), (0, 1)),
                                 (((c + 1, r + 1), (c, r + 1)), (1, 0)), (((c, r + 1), (c, r)), (0, -1))]:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[rr, cc]):
                edges[a] = b
    loops = []
    while edges:
        start, nxt = next(iter(edges.items()))
        loop = [start]
        del edges[start]
        while nxt != start:
            loop.append(nxt)
            nxt = edges.pop(nxt)
        loops.append(loop)
    return loops


def patch_map(pn, values, vmax, x0, y0, size):
    cell = size / GRID
    gap = 0.3
    pn.ax.add_patch(FancyBboxPatch(pn.p((x0, y0)), size, size, boxstyle="round,pad=0.5,rounding_size=1.2",
                                   fc="#0A0A12", ec="#0A0A12", lw=0, zorder=2))
    for r in range(GRID):
        for c in range(GRID):
            q = pn.p((x0 + c * cell + gap / 2, y0 + size - (r + 1) * cell + gap / 2))
            col = CMAP(min(values[r, c] / vmax, 1.0))
            pn.ax.add_patch(Rectangle(q, cell - gap, cell - gap, fc=col, ec=col, lw=0, zorder=3))
    for loop in outline(MASK):
        pts = np.array([(x0 + c * cell, y0 + size - r * cell) for c, r in loop])
        pn.ax.add_patch(Polygon(pn.p(pts), closed=True, fc="none", ec="#4BE38A", lw=0.9, joinstyle="round", zorder=4))


def to_map(pn, x0, x1, y):
    pn.arrow((x0, y), (x1, y), MUTED, lw=0.9, head=3.6, width=2.8, z=3)
    pn.text(((x0 + x1) / 2 - 0.5, y + 3.6), r"$\|\hat{x}-x\|^2$", fontsize=6.5, ha="center")


MAP_X, MAP_Y, MAP_S = 174.5, 3.4, 51.0


def right_column(pn, values, vmax, line1, line2):
    cx = MAP_X + MAP_S / 2
    pn.text((cx, PH - 8.8), rf"\textit{{{line1}}}", fontsize=6.5, ha="center", color=MUTED)
    pn.text((cx, PH - 15.9), rf"\textit{{{line2}}}", fontsize=6.5, ha="center", color=MUTED)
    patch_map(pn, values, vmax, MAP_X, MAP_Y, MAP_S)
    to_map(pn, 145.5, MAP_X - 3.0, MAP_Y + MAP_S / 2)


def title(pn, name, formula):
    t = pn.text((6.0, PH - 9.6), rf"\textbf{{{name}}}", fontsize=7.5)
    bb = t.get_window_extent(pn.ax.figure.canvas.get_renderer())
    x_end = pn.ax.transData.inverted().transform((bb.x1, bb.y0))[0] - pn.o[0]
    pn.text((x_end + 5.0, PH - 9.6), formula, fontsize=7)


# ---------------------------------------------------------------- the two panels


def panel_independent(ax, oy, values, vmax):
    frame(ax, oy, "base")
    pn = Panel(ax, 0.0, oy)
    title(pn, "Independent noise draws", r"$Z_i = t\,x + (1-t)\,\epsilon_i$")
    manifold(pn)

    for x, eps in [(X_DEFECT, EPS_DEFECT), (X_NORMAL, EPS_NORMAL)]:
        z = noisy(x, eps)
        xh = predict(z)
        for zi, xi in zip(z, xh):
            pn.arrow(zi, xi, BLUE, a=2.3, b=2.4, z=4)
            if x is X_DEFECT:
                pn.arrow(x, xi, ORANGE, lw=1.0, head=3.4, width=2.6, a=4.2, b=2.3, z=5)
            else:   # short residuals of the normal point: narrower, drawn over the predictions so they stay visible
                pn.arrow(x, xi, ORANGE, lw=0.6, head=2.4, width=1.8, a=4.2, b=0.6, z=6.5)
        for zi, xi in zip(z, xh):
            pn.square(zi)
            pn.dot(xi)
        # one Z_i label per group, centred under its squares
        if x is X_DEFECT:
            pn.text((z[:, 0].mean(), z[:, 1].min() - 9.0), r"$Z_i$", color=BLUE, fontsize=6.5, ha="center")
            pn.text(xh[-1] + (3.6, -9.6), r"$\hat{x}_i$", color=BLUE, fontsize=6.5)
        else:   # the lowest square sits near the frame, so the label goes under the two middle squares
            mid = z[np.argsort(z[:, 0])[1:3]]
            pn.text((mid[:, 0].mean(), mid[:, 1].min() - 6.6), r"$Z_i$", color=BLUE, fontsize=6.5, ha="center")
    pn.star(X_DEFECT)
    pn.ring(X_NORMAL)

    pn.text(X_DEFECT + (6.5, -2.3), r"defect $x$", color=RED)
    pn.text(X_NORMAL + (6.5, 13.4), r"normal $x$")
    pn.text(X_NORMAL + (6.5, 6.2), r"residual $\neq 0$", color=ORANGE_TXT)
    right_column(pn, values, vmax, "one draw per patch:", "normal patches light up")


def panel_pair(ax, oy, values, vmax):
    frame(ax, oy, "ours")
    pn = Panel(ax, 0.0, oy)
    title(pn, "One antithetic pair (ours)", r"$Z_\pm = t\,x + (1-t)\,\epsilon_\pm$")
    manifold(pn)

    for x, eps in [(X_DEFECT, PAIR_DEFECT), (X_NORMAL, PAIR_NORMAL)]:
        zp, zm = noisy(x, eps), noisy(x, -eps)
        xp, xm = predict(zp)[0], predict(zm)[0]
        mean = 0.5 * (xp + xm)
        pn.line(np.array([zm, zp]), color=MUTED, lw=0.45, ls=(0, (1.5, 1.5)), zorder=3)
        pn.arrow(zp, xp, BLUE, a=2.3, b=2.4, z=4)
        pn.arrow(zm, xm, BLUE, a=2.3, b=2.4, z=4)
        pn.line(np.array([xm, xp]), color=GREEN, lw=0.9, ls=(0, (2.2, 1.4)), solid_capstyle="butt", zorder=5)
        pn.square(zp)
        pn.square(zm, filled=False)
        pn.dot(xp)
        pn.dot(xm, filled=False)
        pn.text(zp + (3.8, -2.0), r"$Z_+$", color=BLUE, fontsize=6.5)
        pn.text(zm + (-3.6, -2.0), r"$Z_-$", color=BLUE, fontsize=6.5, ha="right")
        if x is X_DEFECT:
            pn.arrow(x, mean, ORANGE, lw=1.2, head=3.8, width=2.9, a=4.2, b=2.9, z=5)
            pn.star(x)
            pn.text(xp + (2.4, 5.0), r"$\hat{x}_+$", color=BLUE, fontsize=6.5)   # above the data, like x_-
            pn.text(xm + (-2.6, 3.0), r"$\hat{x}_-$", color=BLUE, fontsize=6.5, ha="right")
            pn.text(mean + (0.9, -11.6), "mean", color=GREEN, fontsize=6.5, ha="center")
            pn.text(0.5 * (x + mean) + (-4.2, -0.5), "residual", color=ORANGE_TXT, ha="right")
            # the two noisy inputs are mirror images of each other about t x
            pn.text((0.5 * (zp + zm)[0], min(zp[1], zm[1]) - 10.3), r"$\epsilon_- = -\epsilon_+$", color=MUTED,
                    fontsize=6.5, ha="center")
        else:
            pn.ring(x)
        pn.diamond(mean)

    pn.text(X_DEFECT + (6.5, -2.3), r"defect $x$", color=RED)
    pn.text(X_NORMAL + (6.5, 13.4), r"normal $x$")
    pn.text(X_NORMAL + (6.5, 6.2), r"residual $\approx 0$", color=ORANGE_TXT)
    right_column(pn, values, vmax, "one pair per patch:", "only the defect lights up")


def main(out):
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=72)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    one, pair = patch_residuals()
    vmax = 1.05 * pair[MASK].max()
    panel_independent(ax, H - PH - 0.4, one, vmax)
    panel_pair(ax, 0.4, pair, vmax)

    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig1_pair.pdf")
