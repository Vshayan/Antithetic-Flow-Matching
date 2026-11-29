"""Flow-matching training of the flow model on cached features.

Path x_t = t x + (1 - t) e, e ~ N(0, I), t = 1 clean. t is drawn from a logit-normal distribution (location -0.8, scale 0.8). The network
predicts the clean features x_hat (x-prediction), and the loss is the velocity loss mean_c (v_hat - (x - e))^2 with v_hat = (x_hat - x_t) / (1 - t)
(1 - t clipped at 0.05). AdamW (betas 0.9, 0.95, no weight decay), learning rate 1e-4 after a linear warm-up, batch 128, gradient clipping
at 1, and an exponential moving average of the weights (decay 0.9999, bias-corrected). One model per dataset, all categories, no labels.

Usage: python -m afr.train --config configs/mvtec.yaml   (writes <AFR_WORK>/runs/mvtec)
`kill -USR1 <pid>` saves ckpt/last.pt (complete state) and exits; running the same command again resumes exactly.
init_from in the config continues a finished run from its EMA weights with a fresh optimizer (used for VisA, 40k -> 95k steps).
"""
import argparse
import copy
import csv
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch
import yaml

from afr.models import build_model
from afr.paths import FEAT_ROOT, REPO, RUNS_ROOT, WORK


def deep_update(base, new):
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    return deep_update(yaml.safe_load(open(REPO / "configs" / "default.yaml")), yaml.safe_load(open(path)))


def load_raw_features(cfg, split, device):
    """Raw float16 features on the device and the per-channel standardization (applied per batch)."""
    fdir = FEAT_ROOT / cfg["dataset"] / cfg["feature"]
    d = torch.load(fdir / f"{split}.pt")
    st = torch.load(fdir / "stats.pt")
    mean = st["mean"].to(device).view(1, -1, 1, 1)
    std = st["std"].clamp_min(1e-6).to(device).view(1, -1, 1, 1)
    return d["features"].to(device), mean, std


def sample_t(n, tcfg, gen, device):
    """Logit-normal noise levels, t = sigmoid(m + s z)."""
    return torch.sigmoid(tcfg["ln_mean"] + tcfg["ln_std"] * torch.randn(n, generator=gen, device=device))


class DebiasedEMA:
    """EMA with decay beta, normalized over the steps seen so far (no weight on the initialization)."""

    def __init__(self, model, beta):
        self.beta, self.t = beta, 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.t += 1
        b = self.beta
        d = b * (1 - b ** (self.t - 1)) / (1 - b ** self.t)
        torch._foreach_lerp_(list(self.model.parameters()), [p.detach() for p in model.parameters()], 1 - d)


def flow_loss(model, x, t, cfg):
    e = torch.randn_like(x)
    tm = t.view(-1, 1, 1, 1)
    x_t = (1 - tm) * e + tm * x
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x_t, t).float()
    v_hat = (out - x_t) / (1 - tm).clamp_min(cfg["loss"]["clip"]) if cfg["model"]["pred"] == "x" else out
    err = (v_hat - (x - e)).pow(2).mean(1)   # (B, G, G): mean over channels
    return err.sum() / err.numel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="run folder (default: <AFR_WORK>/runs/<config name>)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out) if args.out else RUNS_ROOT / Path(args.config).stem
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out / "config.yaml", "w"), sort_keys=False)
    dev = "cuda"
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    X, x_mean, x_std = load_raw_features(cfg, "train", dev)
    Nimg, C, G, _ = X.shape
    model = build_model(cfg, C, G).to(dev)
    oc = cfg["optim"]
    opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], betas=tuple(oc["betas"]), weight_decay=oc["weight_decay"], fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / oc["warmup"]))
    ema = DebiasedEMA(model, oc["ema"])
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 17)   # noise levels
    cpu_gen = torch.Generator().manual_seed(cfg["seed"] + 29)         # data order

    step = 0
    last = out / "ckpt" / "last.pt"
    info = dict(seed=cfg["seed"], gpu=torch.cuda.get_device_name(), n_params=sum(p.numel() for p in model.parameters()),
                n_train_images=Nimg, start=time.strftime("%Y-%m-%d %H:%M:%S"))
    perm, pos = None, 0
    if last.exists():
        st = torch.load(last, map_location=dev)
        model.load_state_dict(st["model"])
        ema.model.load_state_dict(st["ema"])
        ema.t = st["ema_t"]
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"].cpu() if hasattr(st["gen"], "cpu") else st["gen"])
        cpu_gen.set_state(st["cpu_gen"].cpu())
        torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        step, perm, pos = st["step"], st["perm"].cpu(), st["pos"]
        info["resumed_from"] = step
        print(f"resumed at step {step}", flush=True)
    elif cfg.get("init_from"):
        ini = cfg["init_from"]
        p = Path(ini["ckpt"])
        w = torch.load(p if p.is_absolute() else WORK / p, map_location=dev)
        model.load_state_dict(w)
        ema.model.load_state_dict(w)
        ema.t = step = ini["step"]
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / ini.get("warmup", 1000)))
        info["initialised_from"] = dict(ini)
        print(f"initialised from {ini['ckpt']} at step {step} (fresh optimizer)", flush=True)
    if perm is None:
        perm, pos = torch.randperm(Nimg, generator=cpu_gen), 0

    pause = {"req": False}
    signal.signal(signal.SIGUSR1, lambda *_: pause.update(req=True))

    def save_last():
        torch.save(dict(model=model.state_dict(), ema=ema.model.state_dict(), ema_t=ema.t, opt=opt.state_dict(),
                        sched=sched.state_dict(), gen=gen.get_state(), cpu_gen=cpu_gen.get_state(), step=step, perm=perm, pos=pos,
                        cuda_rng=torch.cuda.get_rng_state()), str(last) + ".tmp")
        os.replace(str(last) + ".tmp", last)

    log_f = open(out / "train_log.csv", "a", newline="")
    log = csv.writer(log_f)
    if step == 0:
        log.writerow(["step", "loss", "lr", "grad_norm", "elapsed_s"])
    t0 = time.time()
    B = oc["batch"]
    acc = None
    model.train()
    while step < cfg["steps"]:
        if pos + B > Nimg:
            perm, pos = torch.randperm(Nimg, generator=cpu_gen), 0
        idx = perm[pos:pos + B].to(dev)
        pos += B
        x = (X[idx].float() - x_mean) / x_std
        t = sample_t(B, cfg["time"], gen, dev)
        loss = flow_loss(model, x, t, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), oc["grad_clip"])
        opt.step()
        sched.step()
        ema.update(model)
        step += 1
        row = torch.stack([loss.detach(), gn.detach(), torch.ones((), device=dev)])
        acc = row if acc is None else acc + row
        if step % cfg["log_every"] == 0:
            a = acc.tolist()
            log.writerow([step, f"{a[0] / a[2]:.5f}", f"{sched.get_last_lr()[0]:.3e}", f"{a[1] / a[2]:.4f}", f"{time.time() - t0:.1f}"])
            log_f.flush()
            acc = None
            if step % (10 * cfg["log_every"]) == 0:
                print(f"step {step} loss {a[0] / a[2]:.4f} {time.time() - t0:.0f}s", flush=True)
        if step in cfg["ckpt_steps"]:
            torch.save(ema.model.state_dict(), out / "ckpt" / f"ema_step{step}.pt")
        if (step % cfg["resume_every"] == 0 or pause["req"]) and step < cfg["steps"]:
            save_last()
            if pause["req"]:
                log_f.flush()
                print(f"paused at step {step}: ckpt/last.pt saved", flush=True)
                sys.exit(75)
    info.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), steps=step, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
    json.dump(info, open(out / "run_info.json", "w"), indent=1)
    last.unlink(missing_ok=True)
    print("done", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
