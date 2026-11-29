"""Paired bootstrap of AFR against baselines on the same test images (crop region, maps of afr.evaluate --save-maps and
scripts/baselines/baseline_maps.py). Each replicate resamples, within every category, the normal and the defective test images separately
with replacement, so every category keeps both classes and its size. All methods are evaluated on the same resample with the same metric code
(AUPRO weights rebuilt from the per-image region sizes) and the seven metrics are averaged over categories.
Reported per baseline and metric: the difference AFR - baseline on the full test set, the 95% percentile interval over replicates and the
share of replicates in which AFR is ahead. The paper uses 300 replicates and strict masks.
Usage: python scripts/bootstrap.py --dataset mvtec --baselines released dinomaly [--masks strict|loose] [--n 300]
Writes <AFR_WORK>/results/bootstrap_<dataset>_<masks>.csv"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afr.evaluate import DEVICE, Evaluator, aupro_cached  # noqa: E402
from afr.metrics import METRICS, binary_metrics  # noqa: E402
from afr.paths import RESULTS_ROOT, WORK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--baselines", nargs="+", required=True)
ap.add_argument("--afr", help="AFR result folder with crop_maps.npz (default: the dataset)")
ap.add_argument("--masks", default="strict", choices=["strict", "loose"])
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
dev = DEVICE
prot = f"crop, {args.masks}"
ev = Evaluator(args.dataset, protocols=(prot,))
labels, cats, CATS = ev.labels, ev.cats, ev.CATS
masks = ev.gt[prot].numpy()
files = {"AFR": RESULTS_ROOT / (args.afr or args.dataset) / "crop_maps.npz"}
files.update({t: WORK / "baselines" / f"{t}_{args.dataset}.npz" for t in args.baselines})
M = {k: np.load(f) for k, f in files.items()}
W = np.zeros(masks.shape, np.float32)   # per-pixel 1 / region size, and the number of regions per image
NR = np.zeros(len(masks), np.int64)
for i in range(len(masks)):
    if masks[i].any():
        lab, n = ndimage.label(masks[i], structure=np.ones((3, 3), int))
        W[i] = np.where(lab > 0, 1.0 / np.bincount(lab.ravel())[lab], 0.0)
        NR[i] = n
G = {k: torch.from_numpy(v["map"]).to(dev) for k, v in M.items()}
IMG = {k: torch.from_numpy(v["score"]).float() for k, v in M.items()}
MASK, WT, LAB = torch.from_numpy(masks).to(dev), torch.from_numpy(W).to(dev), torch.from_numpy(labels)


def score(idx):
    out = {k: [] for k in M}
    for c in CATS:
        i = idx[c]
        it = torch.from_numpy(i).to(dev)
        lab, w = MASK[it], WT[it].double() / max(int(NR[i].sum()), 1)
        for k in M:
            out[k].append([*binary_metrics(IMG[k][i], LAB[i], "cpu"), *binary_metrics(G[k][it], lab, dev), aupro_cached(G[k][it], lab, w)])
    return {k: 100 * np.mean(v, 0) for k, v in out.items()}


base = {c: np.nonzero(cats == c)[0] for c in CATS}
full = score(base)
for k, v in full.items():
    print(f"{k:12s} " + " ".join(f"{x:6.2f}" for x in v) + f"  mAD {v.mean():6.2f}", flush=True)
rng = np.random.default_rng(args.seed)
reps = []
for b in range(args.n):
    idx = {}
    for c, i in base.items():
        a, n = i[labels[i] == 1], i[labels[i] == 0]
        idx[c] = np.concatenate([rng.choice(n, len(n)), rng.choice(a, len(a))])
    reps.append(score(idx))
    if (b + 1) % 50 == 0:
        print(b + 1, "replicates", flush=True)
rows = []
for k in args.baselines:
    d = np.array([r["AFR"] - r[k] for r in reps])
    for j, name in enumerate([*METRICS, "mAD"]):
        x = d.mean(1) if name == "mAD" else d[:, j]
        a, b_ = (full["AFR"].mean(), full[k].mean()) if name == "mAD" else (full["AFR"][j], full[k][j])
        rows.append(dict(baseline=k, metric=name, afr=a, base=b_, diff=a - b_, lo=np.percentile(x, 2.5), hi=np.percentile(x, 97.5),
                         afr_ahead=float((x > 0).mean())))
df = pd.DataFrame(rows)
df.to_csv(RESULTS_ROOT / f"bootstrap_{args.dataset}_{args.masks}.csv", index=False)
print(df.round(3).to_string(index=False))
