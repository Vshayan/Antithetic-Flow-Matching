"""Figure: one defect that shows at heavy noise and not at light noise, one that does the reverse, and the AFR map that reads all levels
(MVTec AD bottles, broken rim and contaminated base). One level: sqrt(d_j) at t = 3/21 (AFR level j = 2) and t = 17/21 (j = 9); AFR:
sqrt(mean_j d_j). Central crop, 256 x 256. Display scale per map: 0 at the 99th percentile on the normal test images, 1 at the 99.9th
percentile of all test pixels. Maps from <AFR_WORK>/passes/mvtec/test_d.npy (python -m afr.score).
Writes <AFR_WORK>/results/figures/fig_level_example.{pdf,png}. Usage: python scripts/figures/fig_level_example.py"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figstyle import INK, INK2, OUT, W_COL, W_FULL, axes_in, plt  # noqa: E402

from afr.paths import FEAT_ROOT, PASS_ROOT  # noqa: E402
from afr.postprocess import token_to_pixel  # noqa: E402

HEAVY, LIGHT = 3, 17                                         # t = 3/21 and 17/21 (AFR levels j = 2 and 9)
FINAL = (("mvtec", 28), ("mvtec", 58))                       # chosen from the sheet: bottle, broken_small / contamination


@torch.no_grad()
def crop_pixel(tok):
    pix = torch.cat([token_to_pixel(tok[i:i + 64].cuda())[:, None, 16:240, 16:240] for i in range(0, len(tok), 64)])
    return F.interpolate(pix, size=(256, 256), mode="bilinear", align_corners=False)[:, 0]


def crop_image(path):
    im = Image.open(path).convert("RGB").resize((448, 448), Image.BILINEAR).crop((28, 28, 420, 420)).resize((256, 256), Image.BILINEAR)
    return np.asarray(im)


def load(items):
    """{(ds, idx): dict(img, gt, maps={HEAVY:, LIGHT:, 'afr':}, cat, defect)} with the per-dataset, per-map display scale."""
    out = {}
    for ds in sorted({d for d, _ in items}):
        test = torch.load(FEAT_ROOT / ds / "F-DINO-32" / "test.pt", mmap=True)
        test.pop("features")
        lab = test["labels"].numpy()
        mm = F.interpolate(test["masks"][:, None].float(), size=(448, 448), mode="nearest")[:, :, 28:420, 28:420]
        gt = (F.interpolate(mm, size=(256, 256), mode="nearest")[:, 0] > 0.5).numpy()
        dg = torch.from_numpy(np.load(PASS_ROOT / ds / "test_d.npy").astype(np.float32).clip(0))   # AFR levels t = (2j - 1)/21
        idx = [i for d, i in items if d == ds]
        maps = {}
        for key in (HEAVY, LIGHT, "afr"):
            m = crop_pixel(torch.sqrt(dg.mean(1)) if key == "afr" else torch.sqrt(dg[:, (key - 1) // 2]))
            lo = torch.quantile(m[torch.from_numpy(lab == 0).cuda()][:, ::3, ::3].flatten()[::7], 0.99)
            hi = torch.quantile(m[:, ::3, ::3].flatten()[::7], 0.999)
            maps[key] = ((m[idx] - lo) / (hi - lo)).clamp(0, 1).cpu().numpy()
            del m
            torch.cuda.empty_cache()
        for k, i in enumerate(idx):
            out[(ds, i)] = dict(img=crop_image(test["paths"][i]), gt=gt[i], maps={key: v[k] for key, v in maps.items()},
                                cat=test["categories"][i], defect=test["defects"][i])
    return out


def tile(ax, arr, gt=None, cmap=None):
    ax.imshow(arr, cmap=cmap, vmin=0, vmax=1, interpolation="bilinear")
    if gt is not None:
        ax.contour(gt, [0.5], colors="#39ff14", linewidths=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


D = load(list(FINAL))
lab_w, gap, top = 0.17, 0.03, 0.2
ts = (W_COL - lab_w - 3 * gap) / 4
Hf = top + 2 * ts + gap + 0.02
fig = plt.figure(figsize=(W_COL, Hf))
heads = ("image", rf"$t = {HEAVY / 21:.2f}$ (heavy)", rf"$t = {LIGHT / 21:.2f}$ (light)", "AFR (10 levels)")
rows = ("broken", "contamination")
for r, key in enumerate(FINAL):
    e = D[key]
    y = Hf - top - (r + 1) * ts - r * gap
    for k, (arr, g, cm) in enumerate(((e["img"], e["gt"], None), (e["maps"][HEAVY], None, "inferno"),
                                      (e["maps"][LIGHT], None, "inferno"), (e["maps"]["afr"], None, "inferno"))):
        tile(axes_in(fig, lab_w + k * (ts + gap), y, ts, ts), arr, g, cm)
    fig.text((lab_w - 0.05) / W_COL, (y + ts / 2) / Hf, rows[r], rotation=90, ha="center", va="center", fontsize=6.6, color=INK)
for k, h in enumerate(heads):
    fig.text((lab_w + k * (ts + gap) + ts / 2) / W_COL, (Hf - top + 0.04) / Hf, h, ha="center", va="bottom", fontsize=6.6, color=INK)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_level_example.{ext}", dpi=300)
print("saved", OUT / "fig_level_example.pdf", f"{W_COL:.2f} x {Hf:.2f} in")
