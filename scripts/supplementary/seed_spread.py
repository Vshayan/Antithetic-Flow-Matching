"""How much does the anomaly map depend on the random noise? (supplementary material, the antithetic pair)
At the five levels t = 1, 5, 9, 13, 17 (/21), repeated with 5 noise seeds. Per seed s: one draw (+e_s), two independent draws (e_s, e'_s) and
the antithetic pair (e_s, -e_s), each with channel variances from its own normal-validation residuals. Reported per noise choice: mAD of every
seed (full image), its spread over seeds, the correlation of image scores between seeds and the mean correlation between seeds of the patch maps
of defective images. This analysis draws its noise from its own generator (below), independent of afr.noise.
Usage: python scripts/supplementary/seed_spread.py --dataset mvtec --ckpt <AFR model>. Writes <AFR_WORK>/results/seed_spread_<dataset>.csv"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.evaluate import Evaluator  # noqa: E402
from afr.features import load_split  # noqa: E402
from afr.metrics import METRICS  # noqa: E402
from afr.noise import Net  # noqa: E402
from afr.paths import RESULTS_ROOT  # noqa: E402
from afr.score import load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()
ds, dev = args.dataset, "cuda"
STEPS = [1, 5, 9, 13, 17]
T = torch.tensor(STEPS, device=dev, dtype=torch.float32) / 21
L = len(STEPS)
model, cfg, _ = load_model(args.ckpt, ds)
net = Net(model, cfg["model"]["pred"], max_batch=80)
xv, _ = load_split(ds, "F-DINO-32", "val_normal")
xs, test = load_split(ds, "F-DINO-32", "test")
EV = Evaluator(ds, protocols=("full image",))
C, G = xv.shape[1], xv.shape[2]


def noise(ids, seed, shape):
    out = []
    for i in ids:
        g = torch.Generator(device="cpu").manual_seed(1_000_003 * seed + 7919 * i + 17)
        out.append(torch.randn(shape, generator=g))
    return torch.stack(out).to(dev)


@torch.no_grad()
def residuals(x, seed, chunk=4):
    for s in range(0, len(x), chunk):
        xb = x[s:s + chunk].to(dev)
        m = xb.shape[0]
        ids = list(range(s, s + m))
        e0, e1 = noise(ids, 2 * seed, (C, G, G)), noise(ids, 2 * seed + 1, (C, G, G))
        e = torch.stack([e0, -e0, e1], 1)
        tt = T.view(1, L, 1, 1, 1, 1)
        xt = (1 - tt) * e[:, None] + tt * xb[:, None, None]
        xh = net(xt.reshape(-1, C, G, G), T.view(1, L, 1).expand(m, L, 3).reshape(-1))
        r = xh.view(m, L, 3, C, G, G) - xb[:, None, None]
        yield {"one draw": r[:, :, 0], "antithetic pair": (r[:, :, 0] + r[:, :, 1]) / 2, "two independent": (r[:, :, 0] + r[:, :, 2]) / 2}


KINDS = ("one draw", "two independent", "antithetic pair")
maps, rows = {}, []
for seed in range(args.seeds):
    S1 = {k: torch.zeros(L, C, device=dev, dtype=torch.float64) for k in KINDS}
    S2 = {k: torch.zeros(L, C, device=dev, dtype=torch.float64) for k in KINDS}
    cnt = 0
    for rs in residuals(xv, seed):
        for k, r in rs.items():
            S1[k] += r.double().sum((0, 3, 4))
            S2[k] += r.double().pow(2).sum((0, 3, 4))
        cnt += rs["one draw"].shape[0] * G * G
    var = {k: (S2[k] / cnt - (S1[k] / cnt) ** 2).float().clamp_min(1e-8) for k in KINDS}
    dgs = {k: [] for k in KINDS}
    for rs in residuals(xs, seed):
        for k, r in rs.items():
            dgs[k].append((r.pow(2) / var[k][None, :, :, None, None]).mean(2).cpu())
    for k in KINDS:
        tok = torch.sqrt(torch.cat(dgs[k]).mean(1))
        maps[(k, seed)] = tok
        r = EV(tok)["full image"].loc["mean", METRICS].to_numpy(dtype=float)
        rows.append(dict(dataset=ds, noise=k, seed=seed, **dict(zip(METRICS, r)), mAD=float(r.mean())))
        print(ds, k, seed, f"mAD {r.mean():.3f}", flush=True)
df = pd.DataFrame(rows)
lab = test["labels"].numpy() == 1
agree = []
S = args.seeds
for k in KINDS:
    img = [torch.quantile(maps[(k, s)].flatten(1), 0.99, dim=1).numpy() for s in range(S)]
    cors = [np.corrcoef(img[a], img[b])[0, 1] for a in range(S) for b in range(a + 1, S)]
    tok = [maps[(k, s)][lab].flatten(1) for s in range(S)]
    tcor = []
    for a in range(S):
        for b in range(a + 1, S):
            x0, x1 = tok[a] - tok[a].mean(1, keepdim=True), tok[b] - tok[b].mean(1, keepdim=True)
            tcor.append(float(((x0 * x1).sum(1) / (x0.norm(dim=1) * x1.norm(dim=1))).mean()))
    sub = df[df.noise == k]
    agree.append(dict(dataset=ds, noise=k, mAD_mean=sub.mAD.mean(), mAD_std=sub.mAD.std(), mAD_range=sub.mAD.max() - sub.mAD.min(),
                      image_score_corr=float(np.mean(cors)), map_corr_defective=float(np.mean(tcor))))
pd.concat([df, pd.DataFrame(agree)]).to_csv(RESULTS_ROOT / f"seed_spread_{ds}.csv", index=False)
print(pd.DataFrame(agree).round(4).to_string(index=False))
