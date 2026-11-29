"""Odd and even parts of the residual noise (supplementary material, the antithetic pair).
At each level the model sees 12 noisy versions of every image: four antithetic pairs (+e_p, -e_p), p = 0..3, and four more independent draws
(+e_p, p = 4..7). With r(e) the residual of one draw (prediction minus x), standardized by the per-draw variance over normal-validation patches:
  odd  = mean over the 4 pairs of mean_c ((r(+e_p) - r(-e_p)) / 2)_c^2      the part that flips sign with the noise (a pair cancels it)
  even = sample variance over the 4 pairs of the pair means, mean over c       the part a pair keeps
odd + even is the noise of one draw; one pair keeps even, two independent draws keep (odd + even) / 2. The odd share is odd / (odd + even).
Reported: the share per level on normal-validation patches, normal test patches and patches inside defects (mask coverage >= 0.5), the
minimum and median per-image share over the test images, and, at t = 10/21, the full-image mAD of the map built from the odd part alone against
the map of the pair-mean residual (channel-standardized) at the same level.
Levels: AFR's t = (2j - 1)/21 and t = 10/21, 20/21.
Usage: python scripts/supplementary/odd_share.py --dataset mvtec --ckpt <AFR model>. Writes <AFR_WORK>/results/odd_share_<dataset>.csv,
odd_share_per_image_<dataset>.csv and odd_alone_<dataset>.csv"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.evaluate import Evaluator  # noqa: E402
from afr.features import load_split  # noqa: E402
from afr.noise import Net, image_noise  # noqa: E402
from afr.paths import RESULTS_ROOT  # noqa: E402
from afr.score import load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--ckpt", required=True)
args = ap.parse_args()
ds, dev = args.dataset, "cuda"
STEPS = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 10, 20]
T = torch.tensor(STEPS, device=dev, dtype=torch.float32) / 21
L = len(STEPS)
model, cfg, _ = load_model(args.ckpt, ds)
net = Net(model, cfg["model"]["pred"], max_batch=80)
xv, _ = load_split(ds, "F-DINO-32", "val_normal")
xs, test = load_split(ds, "F-DINO-32", "test")
C, G = xv.shape[1], xv.shape[2]


@torch.no_grad()
def batches(x):
    """Yields (start, residuals (m, L, 12, C, G, G)): draws 0-7 = +e_0, -e_0, ..., +e_3, -e_3; draws 8-11 = +e_4 .. +e_7."""
    for s in range(x.shape[0]):
        xb = x[s:s + 1].to(dev)
        ids = [s]
        e = []
        for p in range(4):
            ep = image_noise(ids, p, (C, G, G), dev)
            e += [ep, -ep]
        e += [image_noise(ids, p, (C, G, G), dev) for p in range(4, 8)]
        e = torch.stack(e, 1)
        tt = T.view(1, L, 1, 1, 1, 1)
        z = (1 - tt) * e[:, None] + tt * xb[:, None, None]
        xh = net(z.reshape(-1, C, G, G), T.view(1, L, 1).expand(1, L, 12).reshape(-1))
        yield s, xh.view(1, L, 12, C, G, G) - xb[:, None, None]


with torch.no_grad():
    S1 = torch.zeros(L, C, device=dev, dtype=torch.float64)
    S2 = torch.zeros(L, C, device=dev, dtype=torch.float64)
    P1 = torch.zeros(L, C, device=dev, dtype=torch.float64)
    P2 = torch.zeros(L, C, device=dev, dtype=torch.float64)
    cnt = 0
    for s, r in batches(xv):
        S1 += r.double().sum((0, 2, 4, 5)) / 12
        S2 += r.double().pow(2).sum((0, 2, 4, 5)) / 12
        rb = r[:, :, :2].mean(2).double()
        P1 += rb.sum((0, 3, 4))
        P2 += rb.pow(2).sum((0, 3, 4))
        cnt += G * G
    v1 = (S2 / cnt - (S1 / cnt) ** 2).float().clamp_min(1e-8)[None, :, None, :, None, None]   # per-draw variance
    v2 = (P2 / cnt - (P1 / cnt) ** 2).float().clamp_min(1e-8)[None, :, :, None, None]         # variance of the pair mean
    out = {}
    for split, x in (("val_normal", xv), ("test", xs)):
        odd = torch.zeros(x.shape[0], L, G, G)
        even = torch.zeros(x.shape[0], L, G, G)
        pair = torch.zeros(x.shape[0], L, G, G)
        for s, r in batches(x):
            o = (r[:, :, 0:8:2] - r[:, :, 1:8:2]) / 2
            pm = (r[:, :, 0:8:2] + r[:, :, 1:8:2]) / 2
            ev_ = (pm - pm.mean(2, keepdim=True)).pow(2).sum(2) / 3
            odd[s] = (o.pow(2) / v1).mean((2, 3))[0].cpu()
            even[s] = (ev_ / v1[:, :, 0]).mean(2)[0].cpu()
            pair[s] = (r[:, :, :2].mean(2).pow(2) / v2).mean(2)[0].cpu()
            if s % 500 == 0:
                print(split, s, "/", x.shape[0], flush=True)
        out[split] = (odd, even, pair)

lab = test["labels"].numpy()
cov = F.adaptive_avg_pool2d(test["masks"].float()[:, None], G)[:, 0]
good = torch.from_numpy(lab == 0)
dmask = (cov >= 0.5) & ~good[:, None, None]
ov, evv, _ = out["val_normal"]
ot, et, pt = out["test"]
rows, img_rows = [], []
for j, st in enumerate(STEPS):
    for where, o, e in (("normal validation", ov[:, j].mean(), evv[:, j].mean()),
                        ("normal test", ot[good, j].mean(), et[good, j].mean()),
                        ("inside defects", ot[:, j][dmask].mean(), et[:, j][dmask].mean())):
        rows.append(dict(dataset=ds, step=st, t=st / 21, patches=where, odd=float(o), even=float(e), odd_share=float(o / (o + e))))
    share = ot[:, j].mean((1, 2)) / (ot[:, j].mean((1, 2)) + et[:, j].mean((1, 2)))
    img_rows.append(dict(dataset=ds, step=st, t=st / 21, min_share=float(share.min()), median_share=float(share.median()),
                         min_share_normal=float(share[good].min()), min_share_defective=float(share[~good].min())))
pd.DataFrame(rows).to_csv(RESULTS_ROOT / f"odd_share_{ds}.csv", index=False, float_format="%.4f")
pd.DataFrame(img_rows).to_csv(RESULTS_ROOT / f"odd_share_per_image_{ds}.csv", index=False, float_format="%.4f")
tab = pd.DataFrame(rows).pivot(index="patches", columns="t", values="odd_share")
print(tab.round(3).to_string())
print(pd.DataFrame(img_rows).round(3).to_string(index=False))
ev = Evaluator(ds, protocols=("full image",))
j = STEPS.index(10)
res = []
for name, m in (("odd part alone", ot[:, j]), ("pair-mean residual", pt[:, j])):
    df = ev(m.clamp_min(0).sqrt())["full image"]
    res.append(dict(dataset=ds, t=10 / 21, map=name, **df.loc["mean"].to_dict()))
    print(f"t = 10/21, {name}: mAD {df.loc['mean', 'mAD']:.2f} (full image)", flush=True)
pd.DataFrame(res).to_csv(RESULTS_ROOT / f"odd_alone_{ds}.csv", index=False, float_format="%.4f")
