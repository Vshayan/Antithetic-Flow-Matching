"""Figure: AFR anomaly maps on MVTec AD, VisA and BTAD. Rows: test image, ground-truth mask (strict), AFR map, all on the central crop
of Table 1 at 256 x 256. Display scale: black up to the 99th percentile of the map on the normal test images, full brightness at the 99.9th
percentile of all test pixels, one scale per dataset; BTAD: one scale per product, from the 99.9th percentile of its normal maps, values squared.
Maps from <AFR_WORK>/passes/<dataset>/test_d.npy (python -m afr.score). The images (test-set positions) are fixed in PICK.
Writes <AFR_WORK>/results/figures/fig_examples.{pdf,png}. Usage: python scripts/figures/fig_examples.py"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figstyle import INK, INK2, OUT, W_FULL, axes_in, plt  # noqa: E402

from afr.paths import FEAT_ROOT, PASS_ROOT  # noqa: E402
from afr.postprocess import token_to_pixel  # noqa: E402
NAME = {"mvtec": "MVTec AD", "visa": "VisA", "btad": "BTAD"}
PICK = {"mvtec": [396, 640, 931, 1172],     # carpet cut, hazelnut hole, pill color, screw scratch_neck
        "visa": [60, 275, 817, 1843],       # candle, capsules, macaroni1, pcb4
        "btad": [48, 119, 738]}             # product 01 (arc at the bottom), 02 (one bar), 03 (one compact blob)


@torch.no_grad()
def crop_pixel(tok):
    pix = torch.cat([token_to_pixel(tok[i:i + 64].cuda())[:, None, 16:240, 16:240] for i in range(0, len(tok), 64)])
    return F.interpolate(pix, size=(256, 256), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()


def crop_image(path):
    im = Image.open(path).convert("RGB").resize((448, 448), Image.BILINEAR).crop((28, 28, 420, 420)).resize((256, 256), Image.BILINEAR)
    return np.asarray(im)


cols = []
for ds in ("mvtec", "visa", "btad"):
    test = torch.load(FEAT_ROOT / ds / "F-DINO-32" / "test.pt", mmap=True)
    test.pop("features")
    lab = test["labels"].numpy()
    mm = F.interpolate(test["masks"][:, None].float(), size=(448, 448), mode="nearest")[:, :, 28:420, 28:420]
    gt = (F.interpolate(mm, size=(256, 256), mode="nearest")[:, 0] > 0.5).numpy()
    d = torch.from_numpy(np.load(PASS_ROOT / ds / "test_d.npy").astype(np.float32).clip(0))
    afr_map = crop_pixel(torch.sqrt(d.mean(1)))
    lo = float(np.quantile(afr_map[lab == 0][:, ::3, ::3], 0.99))
    hi = float(np.quantile(afr_map[:, ::3, ::3], 0.999))
    cats = np.array(test["categories"])
    for i in PICK[ds]:
        assert lab[i] == 1
        if ds == "btad":    # per product, squared (see the docstring)
            sel = np.nonzero(cats == cats[i])[0]
            lo_i = float(np.quantile(afr_map[sel][lab[sel] == 0][:, ::2, ::2], 0.999))
            hi_i = float(np.quantile(afr_map[sel][:, ::2, ::2], 0.999))
            m = np.clip((afr_map[i] - lo_i) / (hi_i - lo_i), 0, 1) ** 2
        else:
            m = np.clip((afr_map[i] - lo) / (hi - lo), 0, 1)
        cols.append(dict(ds=ds, cat=test["categories"][i], img=crop_image(test["paths"][i]), gt=gt[i], map=m))
        print(NAME[ds], i, test["categories"][i], test["defects"][i])
    del afr_map

nc, nr = len(cols), 3
lab_w, gap, top, bot, dsgap = 0.20, 0.03, 0.17, 0.02, 0.07
ngroups = len({c["ds"] for c in cols})
tile = (W_FULL - lab_w - gap * (nc - 1) - dsgap * (ngroups - 1)) / nc
H = top + nr * tile + (nr - 1) * gap + bot
fig = plt.figure(figsize=(W_FULL, H))
xs, x, prev = [], lab_w, None
for c in cols:
    if prev is not None and c["ds"] != prev:
        x += dsgap
    xs.append(x)
    prev = c["ds"]
    x += tile + gap
box = dict(boxstyle="square,pad=0.12", fc="black", ec="none", alpha=0.55)
for c, x0 in zip(cols, xs):
    for r, (arr, kw) in enumerate(((c["img"], {}), (c["gt"].astype(float), dict(cmap="gray", vmin=0, vmax=1)),
                                    (c["map"], dict(cmap="inferno", vmin=0, vmax=1)))):
        ax = axes_in(fig, x0, H - top - (r + 1) * tile - r * gap, tile, tile)
        ax.imshow(arr, interpolation="nearest" if r == 1 else "bilinear", **kw)
        if r == 0:
            name = ("product " + c["cat"]) if c["ds"] == "btad" else c["cat"].replace("_", " ")
            ax.text(0.04, 0.96, name, transform=ax.transAxes, fontsize=5.4, color="white", ha="left", va="top", bbox=box)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(r == 1)
            sp.set_edgecolor(INK2)
            sp.set_linewidth(0.4)
for ds in dict.fromkeys(c["ds"] for c in cols):
    idx = [k for k, c in enumerate(cols) if c["ds"] == ds]
    a, b = xs[idx[0]], xs[idx[-1]] + tile
    fig.text(((a + b) / 2) / W_FULL, (H - 0.065) / H, NAME[ds], ha="center", va="center", fontsize=7.5, color=INK, weight="bold")
    fig.add_artist(plt.Line2D([a / W_FULL, b / W_FULL], [(H - 0.135) / H] * 2, color=INK2, lw=0.5))
for r, name in enumerate(("Image", "Ground truth", "AFR (ours)")):
    y = H - top - r * (tile + gap) - tile / 2
    fig.text((lab_w - 0.07) / W_FULL, y / H, name, ha="center", va="center", fontsize=6.6, color=INK, rotation=90)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_examples.{ext}", dpi=300)
print("saved", OUT / "fig_examples.pdf", f"height {H:.2f} in")
