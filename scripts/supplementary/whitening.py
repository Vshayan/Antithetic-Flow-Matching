"""Full whitening against AFR's per-channel standardization (supplementary material, channel standardization).
One antithetic pair at AFR's 10 levels. Per level, the mean and the full 768 x 768 covariance S_j of the pair-mean residual are estimated on
the normal-validation patches. Per test patch and level:
  diagonal (AFR)   d_j = (1/C) sum_c r_c^2 / S_j[c, c]
  full whitening   (1/C) r^T (S_j + rho I)^-1 r, ridge rho = 1e-3 x the mean eigenvalue of S_j
Both are averaged over the levels and evaluated like AFR (python -m afr.evaluate protocols).
Usage: python scripts/supplementary/whitening.py --dataset mvtec --ckpt <AFR model>. Writes <AFR_WORK>/results/whitening_<dataset>.csv"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.evaluate import Evaluator  # noqa: E402
from afr.features import load_split  # noqa: E402
from afr.noise import Net  # noqa: E402
from afr.paths import RESULTS_ROOT  # noqa: E402
from afr.score import DRAWS, LEVELS, load_model, residuals  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--rho", type=float, default=1e-3)
args = ap.parse_args()
dev = "cuda"
model, cfg, _ = load_model(args.ckpt, args.dataset)
net = Net(model, cfg["model"]["pred"], max_batch=80)
times, draws = LEVELS["afr"], DRAWS["pair"]
L = len(times)
xv, _ = load_split(args.dataset, "F-DINO-32", "val_normal")
xt, _ = load_split(args.dataset, "F-DINO-32", "test")
C, G = xv.shape[1], xv.shape[-1]
with torch.no_grad():
    S1 = torch.zeros(L, C, device=dev, dtype=torch.float64)
    S2 = torch.zeros(L, C, C, device=dev, dtype=torch.float64)
    cnt = 0
    for s, r in residuals(net, xv, times, draws, chunk=4):
        rr = r.permute(1, 2, 0, 3, 4).reshape(L, C, -1)     # (L, C, patches)
        S1 += rr.double().sum(2)
        S2 += torch.bmm(rr, rr.transpose(1, 2)).double()
        cnt += rr.shape[2]
    mu = S1 / cnt
    S = S2 / cnt - mu[:, :, None] * mu[:, None, :]
    diag = torch.diagonal(S, dim1=1, dim2=2).float().clamp_min(1e-8)
    evals, evecs = torch.linalg.eigh(S)
    lam = evals.clamp_min(0) + args.rho * evals.clamp_min(0).mean(1, keepdim=True)
    W = ((evecs / lam[:, None, :]) @ evecs.transpose(1, 2)).float()   # (S_j + rho I)^-1
    dg = torch.zeros(xt.shape[0], L, G, G)
    wh = torch.zeros(xt.shape[0], L, G, G)
    for s, r in residuals(net, xt, times, draws, chunk=4):
        m = r.shape[0]
        dg[s:s + m] = (r.pow(2) / diag[None, :, :, None, None]).mean(2).half().float().cpu()
        rr = r.permute(1, 2, 0, 3, 4).reshape(L, C, -1)
        wh[s:s + m] = ((rr * torch.bmm(W, rr)).sum(1) / C).view(L, m, G, G).permute(1, 0, 2, 3).half().float().cpu()
ev = Evaluator(args.dataset)
rows = []
for name, x in (("diagonal (AFR)", dg), ("full whitening", wh)):
    res = ev(x.clamp_min(0).mean(1).sqrt())
    for p, df in res.items():
        rows.append(dict(dataset=args.dataset, variant=name, protocol=p, **df.loc["mean"].to_dict()))
    print(name, "  ".join(f"{p}: {df.loc['mean', 'mAD']:.2f}" for p, df in res.items()), flush=True)
pd.DataFrame(rows).to_csv(RESULTS_ROOT / f"whitening_{args.dataset}.csv", index=False, float_format="%.4f")
