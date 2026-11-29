"""AFR: antithetic flow-matching residuals of a trained flow model.

For every image, the standardized features x are noised at T levels, x_t = t x + (1 - t) e (t = 1 is clean), and the flow model predicts the clean
features x_hat. AFR uses T = 10 levels t_j = (2j - 1)/21, j = 1..10, and one antithetic pair (+e, -e) per image, the same e at every level
(20 network calls). The pair-mean residual is r_j = (x_hat(+e) + x_hat(-e))/2 - x. With v_jc the variance of r_jc over the patches of the
held-out normal images, d_j = mean_c r_jc^2 / v_jc is the standardized residual of a patch at level j, and AFR's patch score is
S = sqrt(mean_j d_j).

The options select the ablation variants of the paper:
  --levels  afr (default) | 20 (t = j/21, j = 1..20) | even (t = 2j/21, j = 1..10) | five (t = 1/21, 5/21, 9/21, 13/21, 17/21)
  --draws   pair (default) | one (+e) | two_independent (+e, +e') | four_pairs (four independent pairs)
  --per-level-noise  a new independent pair at every level instead of one shared pair

Usage: python -m afr.score --dataset mvtec --ckpt work/runs/mvtec/ckpt/ema_step40000.pt [--name mvtec] [options]
Writes <AFR_WORK>/passes/<name>/: variance.npz (v (T, C), E (T,) = normal mean of b_j, levels t_j, count of patches),
test_d.npy (n, T, G, G) float16 with d_j, and test_b.npy with the plain residual energy b_j = mean_c r_jc^2.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from afr.features import load_split
from afr.models import build_model
from afr.noise import Net, image_noise
from afr.paths import PASS_ROOT

LEVELS = {
    "afr": [(2 * j - 1) / 21 for j in range(1, 11)],
    "20": [j / 21 for j in range(1, 21)],
    "even": [2 * j / 21 for j in range(1, 11)],
    "five": [j / 21 for j in (1, 5, 9, 13, 17)],
}
DRAWS = {   # (noise seed, sign) of every draw
    "one": [(0, 1)],
    "pair": [(0, 1), (0, -1)],
    "two_independent": [(0, 1), (1, 1)],
    "four_pairs": [(k, s) for k in range(4) for s in (1, -1)],
}


def load_model(ckpt, dataset, config=None, device="cuda"):
    """EMA weights of a flow model. config: its config.yaml. Default: the run folder's config.yaml (<run>/ckpt/<file> -> <run>/config.yaml)
    when it exists, otherwise the repository config named like the checkpoint (configs/ablation/<name>.yaml for <name>.pt), otherwise
    configs/<dataset>.yaml (the released AFR checkpoints). Returns (model, config dict, feature id)."""
    from afr.paths import REPO
    from afr.train import load_config
    run_cfg = Path(ckpt).resolve().parents[1] / "config.yaml"
    named = REPO / "configs" / "ablation" / f"{Path(ckpt).stem}.yaml"
    if config is None and run_cfg.exists():
        config = run_cfg
    if config is not None:
        cfg = yaml.safe_load(open(config))
    else:
        cfg = load_config(named if named.exists() else REPO / "configs" / f"{dataset}.yaml")
    feature = cfg.get("feature", "F-DINO-32")
    model = build_model(cfg, 768, {"F-DINO-32": 32, "F-DINO-16": 16}[feature])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.to(device).eval().requires_grad_(False), cfg, feature


def residuals(net, x, times, draws, per_level_noise=False, chunk=2, device="cuda"):
    """Yields (start, r) with r the draw-mean residual (m, T, C, G, G) of images start..start+m-1 (their positions in the split)."""
    n, C, G, _ = x.shape
    T = torch.tensor(times, device=device, dtype=torch.float32)
    L, D = len(times), len(draws)
    tt = T.view(1, L, 1, 1, 1, 1)
    for s in range(0, n, chunk):
        xb = x[s:s + chunk].to(device)
        m = xb.shape[0]
        ids = list(range(s, s + m))
        if per_level_noise:   # level j (1-based) gets seed 100 (k + 1) + j
            e = torch.stack([torch.stack([sg * image_noise(ids, 100 * (k + 1) + j, (C, G, G), device) for (k, sg) in draws], 1)
                             for j in range(1, L + 1)], 1)                                             # (m, T, D, C, G, G)
        else:
            noise = {k: image_noise(ids, k, (C, G, G), device) for k in sorted({k for k, _ in draws})}
            e = torch.stack([sg * noise[k] for k, sg in draws], 1)[:, None].expand(m, L, D, C, G, G)
        z = tt * xb[:, None, None] + (1 - tt) * e
        xh = net(z.reshape(-1, C, G, G), T.view(1, L, 1).expand(m, L, D).reshape(-1))
        del z, e
        yield s, xh.view(m, L, D, C, G, G).mean(2) - xb[:, None]
        del xh


@torch.no_grad()
def run_pass(net, x_val, x_test, times, draws, per_level_noise=False, chunk=2, device="cuda", out=None, log=print):
    """Phase 1: v_jc on the normal-validation patches. Phase 2: d_j and b_j of every test patch. Returns (v, E, d, b)."""
    L, C, G = len(times), x_val.shape[1], x_val.shape[-1]
    S1 = torch.zeros(L, C, device=device, dtype=torch.float64)
    S2 = torch.zeros(L, C, device=device, dtype=torch.float64)
    cnt = 0
    t0 = time.time()
    for s, r in residuals(net, x_val, times, draws, per_level_noise, chunk, device):
        S1 += r.double().sum((0, 3, 4))
        S2 += r.double().pow(2).sum((0, 3, 4))
        cnt += r.shape[0] * G * G
    v = (S2 / cnt - (S1 / cnt) ** 2).float().clamp_min(1e-8)
    E = (S2 / cnt).mean(1).float()
    log(f"phase 1 (normal validation, {x_val.shape[0]} images) done in {time.time() - t0:.0f}s")
    n = x_test.shape[0]
    if out is not None:
        d = np.lib.format.open_memmap(out / "test_d.npy", mode="w+", dtype=np.float16, shape=(n, L, G, G))
        b = np.lib.format.open_memmap(out / "test_b.npy", mode="w+", dtype=np.float16, shape=(n, L, G, G))
    else:
        d, b = np.zeros((n, L, G, G), np.float16), np.zeros((n, L, G, G), np.float16)
    for s, r in residuals(net, x_test, times, draws, per_level_noise, chunk, device):
        m = r.shape[0]
        r2 = r.pow(2)
        b[s:s + m] = r2.mean(2).half().cpu().numpy()
        d[s:s + m] = (r2 / v[None, :, :, None, None]).mean(2).half().cpu().numpy()
        if s % (chunk * 250) == 0:
            log(f"test {s}/{n} {time.time() - t0:.0f}s")
    return v.cpu().numpy(), E.cpu().numpy(), d, b


def afr_map(d):
    """Patch scores S = sqrt(mean_j d_j) from d (n, T, G, G)."""
    d = torch.from_numpy(np.array(d, dtype=np.float32)).clamp_min(0)
    return d.mean(1).sqrt()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mvtec", "visa", "btad"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", help="the run's config.yaml (default: <run>/config.yaml if present, else configs/<dataset>.yaml)")
    ap.add_argument("--name", help="output folder under <AFR_WORK>/passes (default: the dataset)")
    ap.add_argument("--levels", default="afr", choices=list(LEVELS))
    ap.add_argument("--draws", default="pair", choices=list(DRAWS))
    ap.add_argument("--per-level-noise", action="store_true")
    ap.add_argument("--chunk", type=int, default=2, help="images per network batch group")
    args = ap.parse_args()
    model, cfg, feature = load_model(args.ckpt, args.dataset, args.config)
    net = Net(model, cfg["model"]["pred"], max_batch=80)
    out = PASS_ROOT / (args.name or args.dataset)
    out.mkdir(parents=True, exist_ok=True)
    x_val, _ = load_split(args.dataset, feature, "val_normal")
    x_test, _ = load_split(args.dataset, feature, "test")
    times, draws = LEVELS[args.levels], DRAWS[args.draws]
    v, E, _, _ = run_pass(net, x_val, x_test, times, draws, args.per_level_noise, args.chunk, out=out,
                          log=lambda m: print(m, flush=True))
    np.savez(out / "variance.npz", v=v, E=E, levels=np.array(times))
    json.dump(dict(dataset=args.dataset, ckpt=str(args.ckpt), feature=feature, levels=args.levels, draws=args.draws,
                   per_level_noise=args.per_level_noise, n_calls_per_image=len(times) * len(draws)), open(out / "pass.json", "w"), indent=1)
    print("done:", out, flush=True)


if __name__ == "__main__":
    main()
