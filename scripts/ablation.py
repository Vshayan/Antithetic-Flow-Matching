"""All rows of the ablation table (Table 2) and the single-level curve of one dataset, plus the per-level-noise variant of the supplementary
material. Every variant is evaluated under the three protocols of afr.evaluate (the table uses 'crop, loose').

Passes (each stored under <AFR_WORK>/passes/<dataset>_<variant>, reused when present):
  pair20           one antithetic pair at all 20 levels t = j/21. Gives AFR (odd steps), (b) plain energy, (c) E(j) weights,
                   (d) 20 levels, shifted levels t = 2j/21, five levels, and every single level of AFR.
  one, two_independent, four_pairs   (a) other noise draws at AFR's 10 levels.
  perlevel         a fresh antithetic pair at every level (supplementary material).
Also writes the spread of the normal residual variance over channels per level (99th over 1st percentile), channel_spread_<dataset>.csv.
Denoisers (e): --denoiser name=path/to/ema_stepN.pt (16 x 16 models of configs/ablation, the config is read from the run folder).

Usage: python scripts/ablation.py --dataset mvtec --ckpt <AFR model> [--denoiser dit16=... unet16=...]
Writes <AFR_WORK>/results/ablation_<dataset>.csv"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afr.evaluate import Evaluator  # noqa: E402
from afr.features import load_split  # noqa: E402
from afr.noise import Net  # noqa: E402
from afr.paths import PASS_ROOT, RESULTS_ROOT  # noqa: E402
from afr.score import DRAWS, LEVELS, load_model, run_pass  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--denoiser", nargs="*", default=[])
ap.add_argument("--skip", nargs="*", default=[], help="passes to skip, e.g. four_pairs perlevel")
args = ap.parse_args()
ds = args.dataset
AFR_IDX = list(range(0, 20, 2))   # AFR's levels (2j - 1)/21 inside the 20-level grid j/21


def get_pass(tag, ckpt, levels, draws, per_level=False):
    out = PASS_ROOT / f"{ds}_{tag}"
    if (out / "pass.json").exists():
        z = np.load(out / "variance.npz")
        return np.load(out / "test_d.npy"), np.load(out / "test_b.npy"), z["E"], json.load(open(out / "pass.json"))["feature"]
    out.mkdir(parents=True, exist_ok=True)
    model, cfg, feature = load_model(ckpt, ds)
    xv, _ = load_split(ds, feature, "val_normal")
    xt, _ = load_split(ds, feature, "test")
    v, E, d, b = run_pass(Net(model, cfg["model"]["pred"], max_batch=80), xv, xt, LEVELS[levels], DRAWS[draws], per_level, out=out,
                          log=lambda m: print(tag, m, flush=True))
    np.savez(out / "variance.npz", v=v, E=E, levels=np.array(LEVELS[levels]))
    json.dump(dict(dataset=ds, ckpt=str(ckpt), feature=feature, levels=levels, draws=draws, per_level_noise=per_level), open(out / "pass.json", "w"))
    del model
    torch.cuda.empty_cache()
    return np.load(out / "test_d.npy"), np.load(out / "test_b.npy"), E, feature


def sq(s2):
    return torch.from_numpy(np.asarray(s2, dtype=np.float32)).clamp_min(0).sqrt()


RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
rows = []
EV = {}


def add(variant, levels, tok, feature="F-DINO-32", protocols=None):
    key = (feature, protocols)
    if key not in EV:
        EV[key] = Evaluator(ds, feature) if protocols is None else Evaluator(ds, feature, protocols)
    res = EV[key](tok)
    for p, df in res.items():
        rows.append(dict(dataset=ds, variant=variant, levels=levels, protocol=p, **df.loc["mean"].to_dict()))
    print(f"{variant:32s} {levels:10s} " + "  ".join(f"{p}: {df.loc['mean', 'mAD']:.2f}" for p, df in res.items()), flush=True)


d, b, E, _ = get_pass("pair20", args.ckpt, "20", "pair")
v = np.load(PASS_ROOT / f"{ds}_pair20" / "variance.npz")["v"]   # (20, C): normal residual variance per level and channel
spread = pd.DataFrame(dict(dataset=ds, t=[(j + 1) / 21 for j in range(20)],
                           p99_over_p1=[np.percentile(v[j], 99) / np.percentile(v[j], 1) for j in range(20)]))
spread.to_csv(RESULTS_ROOT / f"channel_spread_{ds}.csv", index=False, float_format="%.3f")
print("channel spread (99th / 1st percentile of v_jc) at t = 0.05, 0.24, 0.48:", spread.p99_over_p1.iloc[[0, 4, 9]].round(1).tolist())
d, b = d.astype(np.float32).clip(0), b.astype(np.float32).clip(0)
grids = {"AFR (10)": AFR_IDX, "20": list(range(20)), "10 shifted": list(range(1, 20, 2)), "5": list(range(0, 20, 4))}
for g, lv in grids.items():
    add("one antithetic pair", g, sq(d[:, lv].mean(1)))
lv = AFR_IDX
add("plain energy", "AFR (10)", sq((b[:, lv] / E[lv].reshape(1, -1, 1, 1)).mean(1)))
w = E[lv] / E[lv].sum()
add("E(j) weights", "AFR (10)", sq(np.einsum("nlgh,l->ngh", d[:, lv], w)))
for j, i in enumerate(AFR_IDX, 1):
    add(f"single level j={j} (t={(2 * j - 1) / 21:.2f})", "1", sq(d[:, i]))
del d, b
for tag in ("one", "two_independent", "four_pairs"):
    if tag in args.skip:
        continue
    d, _, _, _ = get_pass(tag, args.ckpt, "afr", tag)
    add(tag.replace("_", " "), "AFR (10)", sq(d.astype(np.float32).clip(0).mean(1)))
if "perlevel" not in args.skip:
    d, _, _, _ = get_pass("perlevel", args.ckpt, "afr", "pair", per_level=True)
    add("fresh pair at every level", "AFR (10)", sq(d.astype(np.float32).clip(0).mean(1)))
for spec in args.denoiser:
    name, ck = spec.split("=", 1)
    d, _, _, feature = get_pass(f"denoiser_{name}", ck, "afr", "pair")
    add(f"denoiser {name}", "AFR (10)", sq(d.astype(np.float32).clip(0).mean(1)), feature)
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(RESULTS_ROOT / f"ablation_{ds}.csv", index=False, float_format="%.4f")
print("written:", RESULTS_ROOT / f"ablation_{ds}.csv")
