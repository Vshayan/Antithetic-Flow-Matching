"""Figure: each of AFR's 10 noise levels used alone, against AFR's plain average over them, for MVTec AD, VisA and BTAD (full image, mAD).
y = mAD of level j alone minus mAD of the 10-level average, so 0 is AFR. Data: <AFR_WORK>/results/ablation_<dataset>.csv (scripts/ablation.py).
Writes <AFR_WORK>/results/figures/fig_levels.{pdf,png}. Usage: python scripts/figures/fig_levels.py"""
import numpy as np
import pandas as pd

from figstyle import AQUA, BLUE, INK2, ORANGE, OUT, RULE, W_COL, plt
from afr.paths import RESULTS_ROOT  # figstyle puts the repository on the path


def series():
    out = {}
    for ds, name in (("mvtec", "MVTec AD"), ("visa", "VisA"), ("btad", "BTAD")):
        a = pd.read_csv(RESULTS_ROOT / f"ablation_{ds}.csv")
        a = a[a.protocol == "full image"]
        single = np.array([a[a.variant.str.startswith(f"single level j={j} ")].mAD.iloc[0] for j in range(1, 11)])
        avg = a[(a.variant == "one antithetic pair") & (a.levels == "AFR (10)")].mAD.iloc[0]
        out[name] = (single, avg)
    return out


S = series()
COL = {"MVTec AD": BLUE, "VisA": ORANGE, "BTAD": AQUA}
LO, HI = -3.45, 0.7
j = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(W_COL, 1.75))
fig.subplots_adjust(left=0.13, right=0.98, bottom=0.22, top=0.97)
ax.axhline(0, color=INK2, lw=0.8, zorder=1)
ax.text(10.3, 0.08, "AFR: average over all 10 levels", ha="right", va="bottom", fontsize=6.3, color=INK2)
for y in (-3, -2, -1):
    ax.axhline(y, color=RULE, lw=0.5, zorder=0)
for name, (single, avg) in S.items():
    d = single - avg
    off = d < -3.1                                  # off-scale levels: line broken, marker on the floor with the value
    ax.plot(j, np.where(off, np.nan, d), color=COL[name], lw=1.3, marker="o", ms=2.6, mec="white", mew=0.5, zorder=3, label=name)
    k = int(np.argmax(d))
    ax.plot(j[k], d[k], marker="o", ms=4.6, color=COL[name], mec="white", mew=0.7, zorder=4)
    for i in np.nonzero(off)[0]:
        ax.plot(j[i], LO + 0.09, marker="v", ms=3.6, color=COL[name], zorder=4, clip_on=False)
        ax.text(j[i] + 0.2, LO + 0.1, f"{d[i]:.1f}".replace("-", "−"), fontsize=6, color=INK2, ha="left", va="center")
    print(f"{name}: average {avg:.2f}; best level {j[k]} ({single[k]:.2f}, {d[k]:+.2f}); worst {j[int(np.argmin(d))]} ({d.min():+.2f})")
ax.set_xlim(0.6, 10.4)
ax.set_ylim(LO, HI)
ax.set_xticks(list(range(1, 11)))
ax.set_yticks([-3, -2, -1, 0])
ax.set_yticklabels(["−3", "−2", "−1", "0"])
ax.set_xlabel("noise level $j$ used alone ($t_j = (2j-1)/21$; heavy noise at left)")
ax.set_ylabel("mAD minus average")
ax.legend(loc="lower center", ncol=3, frameon=False, handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_levels.{ext}")
print("saved", OUT / "fig_levels.pdf")
