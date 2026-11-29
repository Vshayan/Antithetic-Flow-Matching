"""Evaluates baseline maps (scripts/baselines/baseline_maps.py) and AFR's crop maps (python -m afr.evaluate --save-maps) with the same metric
code, on the crop region with strict and with loose masks.
Usage: python scripts/baselines/evaluate_baselines.py --dataset mvtec --maps released dinomaly [--afr mvtec]
Writes <AFR_WORK>/results/baselines_<dataset>.csv (per category and mean, every method and mask rule)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.evaluate import Evaluator  # noqa: E402
from afr.paths import RESULTS_ROOT, WORK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--maps", nargs="+", required=True, help="tags of <AFR_WORK>/baselines/<tag>_<dataset>.npz")
ap.add_argument("--afr", help="AFR result folder with crop_maps.npz (default: the dataset)")
args = ap.parse_args()
ev = Evaluator(args.dataset, protocols=("crop, strict", "crop, loose"))
methods = {t: WORK / "baselines" / f"{t}_{args.dataset}.npz" for t in args.maps}
methods["AFR"] = RESULTS_ROOT / (args.afr or args.dataset) / "crop_maps.npz"
tabs = {}
for name, f in methods.items():
    z = np.load(f)
    pix, img = torch.from_numpy(z["map"]), torch.from_numpy(z["score"]).float()
    for p in ev.protocols:
        tabs[(name, p)] = ev.table(pix, img, p)
df = pd.concat(tabs, names=["method", "protocol", "category"])
df.to_csv(RESULTS_ROOT / f"baselines_{args.dataset}.csv", float_format="%.4f")
with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 200, "display.max_columns", 20):
    print(df.xs("mean", level="category"))
