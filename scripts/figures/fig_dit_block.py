"""Supplementary figure: the flow model, DiT-B with x-prediction, block by block (afr/models/dit.py, ADiT, size "B", 768 channels, 32 x 32 grid):
12 blocks, width 768, 12 heads, per-head RMSNorm of queries and keys, MLP 768 -> 3072 -> 768 with GELU (tanh), adaLN-Zero (SiLU, Linear
768 -> 6 x 768, zero-initialized), fixed 2-D sine-cosine position embedding, time embedding of 1000 t (256 frequencies, MLP 256 -> 768 -> 768),
final layer with its own adaLN (shift and scale) and Linear 768 -> 768; 130.69M parameters.
Writes <AFR_WORK>/results/figures/fig_dit_block.drawio (editable in draw.io) and a matching rendering fig_dit_block.{pdf,png}.
Usage: python scripts/figures/fig_dit_block.py"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.paths import RESULTS_ROOT  # noqa: E402

OUT = RESULTS_ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DX, DY = 1080, 45                                   # shift of the original coordinates
W, H = 535, 550                                     # page in draw.io pixels
GREEN, GREEN_L, GREEN_F, PANEL_F = "#2e8b57", "#7fb89a", "#e3f4ea", "#f3fbf6"
ORANGE, ORANGE_F, INK, GREY, MUTED = "#d9622b", "#fff4ec", "#1a1a1a", "#4d4d4d", "#555555"

# id, x, y, w, h (original draw.io coordinates), fill, stroke, stroke width, font size, align, html label, matplotlib lines
BOX = "white"
CELLS = [
    ("c35", 1090, 55, 515, 530, PANEL_F, GREEN, 2.0, 15, "top-left",
     "<b>flow model <i>f</i><sub><i>θ</i></sub></b>: DiT-B, <i>x</i>-prediction",
     [(r"flow model $f_\theta$: DiT-B, $x$-prediction", "bold")]),
    ("c36", 1105, 92, 290, 34, BOX, GREEN_L, 1.0, 13, "center",
     "input <i>x</i><sub><i>t</i></sub>: 32×32 patches, 768 channels each",
     [(r"input $x_t$: $32\times32$ patches, 768 channels each", "normal")]),
    ("c37", 1105, 140, 290, 46, BOX, GREEN_L, 1.0, 13, "center",
     "patch embedding: Linear 768 → 768<br>+ fixed 2-D sin-cos position embedding",
     [(r"patch embedding: Linear 768 $\rightarrow$ 768", "normal"), ("+ fixed 2-D sin-cos position embedding", "normal")]),
    ("c38", 1100, 202, 300, 262, GREEN_F, GREEN, 1.5, 12, "top-left",
     "<b>DiT block × 12</b>", [(r"DiT block $\times$ 12", "bold")]),
    ("c39", 1114, 228, 278, 26, BOX, GREEN_L, 1.0, 12, "center",
     "LayerNorm, then ·(1 + <i>γ</i><sub>1</sub>) + <i>β</i><sub>1</sub>",
     [(r"LayerNorm, then $\cdot(1 + \gamma_1) + \beta_1$", "normal")]),
    ("c40", 1114, 262, 278, 40, BOX, GREEN_L, 1.0, 12, "center",
     "multi-head self-attention, 12 heads,<br>over all 1024 patches (QK-RMSNorm)",
     [("multi-head self-attention, 12 heads,", "normal"), ("over all 1024 patches (QK-RMSNorm)", "normal")]),
    ("c41", 1114, 308, 278, 24, BOX, GREEN_L, 1.0, 12, "center",
     "× <i>α</i><sub>1</sub>, add to the residual stream",
     [(r"$\times\,\alpha_1$, add to the residual stream", "normal")]),
    ("c42", 1114, 346, 278, 26, BOX, GREEN_L, 1.0, 12, "center",
     "LayerNorm, then ·(1 + <i>γ</i><sub>2</sub>) + <i>β</i><sub>2</sub>",
     [(r"LayerNorm, then $\cdot(1 + \gamma_2) + \beta_2$", "normal")]),
    ("c43", 1114, 380, 278, 26, BOX, GREEN_L, 1.0, 12, "center",
     "MLP: 768 → 3072 → 768, GELU", [(r"MLP: 768 $\rightarrow$ 3072 $\rightarrow$ 768, GELU", "normal")]),
    ("c44", 1114, 414, 278, 24, BOX, GREEN_L, 1.0, 12, "center",
     "× <i>α</i><sub>2</sub>, add to the residual stream",
     [(r"$\times\,\alpha_2$, add to the residual stream", "normal")]),
    ("c52", 1105, 478, 290, 46, BOX, GREEN_L, 1.0, 13, "center",
     "final layer: LayerNorm, ·(1 + <i>γ</i>) + <i>β</i>,<br>Linear 768 → 768",
     [(r"final layer: LayerNorm, $\cdot(1 + \gamma) + \beta$,", "normal"), (r"Linear 768 $\rightarrow$ 768", "normal")]),
    ("c53", 1105, 538, 290, 32, BOX, GREEN, 1.5, 13, "center",
     "output <i>x̂</i>: 32×32×768 (clean features)",
     [(r"output $\hat{x}$: $32\times32\times768$ (clean features)", "normal")]),
    ("c58", 1445, 92, 140, 30, ORANGE_F, ORANGE, 1.0, 14, "center",
     "noise level <i>t</i>", [(r"noise level $t$", "normal")]),
    ("c59", 1420, 138, 175, 44, ORANGE_F, ORANGE, 1.0, 12, "center",
     "sinusoidal embedding<br>of 1000·<i>t</i> (256-d)", [("sinusoidal embedding", "normal"), (r"of $1000\,t$ (256-d)", "normal")]),
    ("c60", 1420, 196, 175, 44, ORANGE_F, ORANGE, 1.0, 12, "center",
     "MLP: Linear 256 → 768,<br>SiLU, Linear 768 → 768",
     [(r"MLP: Linear 256 $\rightarrow$ 768,", "normal"), (r"SiLU, Linear 768 $\rightarrow$ 768", "normal")]),
    ("c61", 1420, 252, 175, 24, None, None, 0.0, 13, "center",
     "time embedding <i>c</i> ∈ ℝ<sup>768</sup>", [(r"time embedding $c \in \mathbb{R}^{768}$", "normal")]),
    ("c62", 1420, 292, 175, 112, ORANGE_F, ORANGE, 1.0, 12, "center",
     "<b>adaLN-Zero</b>, in every block:<br>SiLU, Linear 768 → 6·768<br>→ <i>γ</i><sub>1</sub>, <i>β</i><sub>1</sub>, <i>α</i><sub>1</sub>, "
     "<i>γ</i><sub>2</sub>, <i>β</i><sub>2</sub>, <i>α</i><sub>2</sub><br>(initialized at zero)",
     [("adaLN-Zero, in every block:", "bold"), (r"SiLU, Linear 768 $\rightarrow$ $6\cdot768$", "normal"),
      (r"$\rightarrow \gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2$", "normal"), ("(initialized at zero)", "normal")]),
    ("c69", 1420, 470, 175, 70, None, None, 0.0, 11, "left",
     "12 blocks, width 768, 12 heads<br>130.7M parameters<br>no class label, one model per dataset",
     [("12 blocks, width 768, 12 heads", "normal"), ("130.7M parameters", "normal"), ("no class label, one model per dataset", "normal")]),
]
TEXT_COLOR = {"c61": ORANGE, "c69": MUTED}
# edges: id, color, dashed, waypoints in original coordinates (first = start, last = arrow tip), label
EDGES = [
    ("c54", GREY, False, [(1250, 126), (1250, 140)], ""), ("c55", GREY, False, [(1250, 186), (1250, 202)], ""),
    ("c56", GREY, False, [(1250, 464), (1250, 478)], ""), ("c57", GREY, False, [(1250, 524), (1250, 538)], ""),
    ("c45", GREY, False, [(1253, 254), (1253, 262)], ""), ("c46", GREY, False, [(1253, 302), (1253, 308)], ""),
    ("c47", GREY, False, [(1253, 332), (1253, 346)], ""), ("c48", GREY, False, [(1253, 372), (1253, 380)], ""),
    ("c49", GREY, False, [(1253, 406), (1253, 414)], ""),
    ("c50", GREEN, True, [(1114, 222), (1106, 222), (1106, 320), (1114, 320)], ""),
    ("c51", GREEN, True, [(1114, 340), (1106, 340), (1106, 426), (1114, 426)], ""),
    ("c63", GREY, False, [(1515, 122), (1515, 138)], ""), ("c64", GREY, False, [(1507, 182), (1507, 196)], ""),
    ("c65", GREY, False, [(1507, 240), (1507, 252)], ""), ("c66", GREY, False, [(1507, 276), (1507, 292)], ""),
    ("c67", ORANGE, False, [(1420, 331), (1400, 331)], ""),
    ("c68", ORANGE, False, [(1420, 264), (1410, 264), (1410, 501), (1395, 501)], "γ, β"),
]


def drawio():
    st_box = "rounded=1;whiteSpace=wrap;html=1;arcSize=10;fontFamily=Times New Roman;fontColor={fc};fillColor={fill};strokeColor={stroke};" \
             "strokeWidth={sw};fontSize={fs};{al}"
    al = {"center": "", "left": "align=left;", "top-left": "align=left;verticalAlign=top;spacingLeft=8;spacingTop=3;arcSize=3;"}
    out = ['<mxfile host="drawio"><diagram name="DiT block" id="dit"><mxGraphModel dx="800" dy="800" grid="1" gridSize="10" '
           f'page="1" pageWidth="{W}" pageHeight="{H}" math="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>']
    for cid, x, y, w, h, fill, stroke, sw, fs, align, html, _ in CELLS:
        if fill is None:
            style = (f"text;html=1;whiteSpace=wrap;strokeColor=none;fillColor=none;fontFamily=Times New Roman;fontSize={fs};"
                     f"fontColor={TEXT_COLOR.get(cid, INK)};{al[align]}")
        else:
            style = st_box.format(fc=INK, fill=fill, stroke=stroke, sw=sw, fs=fs, al=al[align])
        out.append(f'<mxCell id="{cid}" value="{escape(html, {chr(34): "&quot;"})}" style="{style}" vertex="1" parent="1">'
                   f'<mxGeometry x="{x - DX}" y="{y - DY}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for eid, col, dashed, pts, label in EDGES:
        style = (f"edgeStyle=none;html=1;endArrow=block;endFill=1;endSize=4;strokeColor={col};strokeWidth=1;fontFamily=Times New Roman;"
                 f"fontSize=12;fontColor={col};" + ("dashed=1;" if dashed else ""))
        (sx, sy), (tx, ty) = pts[0], pts[-1]
        mid = "".join(f'<mxPoint x="{px - DX}" y="{py - DY}"/>' for px, py in pts[1:-1])
        out.append(f'<mxCell id="{eid}" value="{escape(label)}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                   f'<mxPoint x="{sx - DX}" y="{sy - DY}" as="sourcePoint"/><mxPoint x="{tx - DX}" y="{ty - DY}" as="targetPoint"/>'
                   + (f'<Array as="points">{mid}</Array>' if mid else "") + "</mxGeometry></mxCell>")
    out.append("</root></mxGraphModel></diagram></mxfile>")
    (OUT / "fig_dit_block.drawio").write_text("\n".join(out))


def render():
    mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
    inch = 4.3 / W                                      # figure is 4.3 in wide
    pt = inch * 72                                      # points per draw.io pixel
    fig = plt.figure(figsize=(W * inch, H * inch))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    for cid, x, y, w, h, fill, stroke, sw, fs, align, _, lines in CELLS:
        x, y = x - DX, y - DY
        if fill is not None:
            r = 4 if align != "top-left" else 8
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=stroke, lw=sw * 0.75,
                                        zorder=1 if align == "top-left" else 3))
        size, lh = fs * pt * 0.92, fs * 1.18
        if align == "top-left":
            for k, (s, wt) in enumerate(lines):
                ax.text(x + 8, y + 4 + k * lh, s, fontsize=size, weight=wt, color=INK, ha="left", va="top", zorder=5)
            continue
        n = len(lines)
        y0 = y + h / 2 - (n - 1) * lh / 2
        for k, (s, wt) in enumerate(lines):
            xx, ha = (x + 2, "left") if align == "left" else (x + w / 2, "center")
            ax.text(xx, y0 + k * lh, s, fontsize=size, weight=wt, color=TEXT_COLOR.get(cid, INK), ha=ha, va="center", zorder=5)
    for eid, col, dashed, pts, label in EDGES:
        p = [(px - DX, py - DY) for px, py in pts]
        (x1, y1), (x2, y2) = p[-2], p[-1]
        L = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        head, half = 5.0, 2.6
        base = (x2 - head * ux, y2 - head * uy)
        line = p[:-1] + [base]
        ax.plot([q[0] for q in line], [q[1] for q in line], color=col, lw=0.8, ls=(0, (3, 2)) if dashed else "-", zorder=4,
                solid_capstyle="butt")
        ax.add_patch(Polygon([(x2, y2), (base[0] - half * uy, base[1] + half * ux), (base[0] + half * uy, base[1] - half * ux)],
                             closed=True, fc=col, ec=col, lw=0, zorder=4))
        if label:
            ax.text(p[1][0] + 4, 400, r"$\gamma, \beta$", fontsize=12 * pt * 0.92, color=col, ha="left", va="center", zorder=5)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_dit_block.{ext}", dpi=300)
    plt.close(fig)


drawio()
render()
print("saved", OUT / "fig_dit_block.drawio", OUT / "fig_dit_block.pdf")
