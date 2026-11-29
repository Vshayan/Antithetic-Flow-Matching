"""Toy study of the noise choice (antithetic pair vs one noise vs two independent noises vs no noise) with an exact flow-matching denoiser.
Data: a Gaussian mixture in d dimensions, 8 components, shared diagonal covariance with a log-uniform spectrum (0.01 to 1), unit overall scale.
Path: x_t = t x + (1 - t) eps (t = 1 clean), as in our model. The optimal x-prediction E[x | x_t] is available in closed form:
  per component k:  E[x | x_t, k] = mu_k + S_t (x_t - t mu_k),  S_t = t Sigma (t^2 Sigma + (1-t)^2 I)^-1 (diagonal),
  weights w_k(x_t) proportional to pi_k N(x_t; t mu_k, t^2 Sigma + (1-t)^2 I).
Anomalies (test points): 'precise' = shift along the 10% lowest-variance coordinates; 'loose' = shift along the 10% highest-variance ones;
'between' = midpoint of two component means plus normal within-component noise; 'random' = shift in a random direction. Shift sizes are set
so that each type is neither trivial nor hopeless.
Measured per level: odd and even parts of the residual on normal points (exact Monte Carlo over 64 noises), the share of the odd part, the noise
left by each estimator; detection AUROC (normal vs each anomaly type) of the residual energy, plain and channel-standardised, at single levels and
averaged over 20 levels, for D1, I2, A2, Z (no noise) and REF (mean over 64 independent noises, a near-noise-free reference).
Part 2 trains a small learned denoiser (MLP, x-prediction, velocity loss, logit-normal t, as our DiT) on the same data and repeats the comparison.
Writes <AFR_WORK>/results/toy_exact.csv and toy_learned.csv (supplementary material, toy model of the antithetic pair).
Usage: python scripts/supplementary/toy_pair.py"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.paths import RESULTS_ROOT  # noqa: E402

OUT = RESULTS_ROOT
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"
LEVELS = torch.arange(1, 21, dtype=torch.float64) / 21


class GMM:
    def __init__(self, d, K=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.d, self.K = d, K
        lam = torch.exp(torch.empty(d, dtype=torch.float64).uniform_(math.log(0.01), math.log(1.0), generator=g))
        self.lam = lam[torch.randperm(d, generator=g)]
        mu = torch.randn(K, d, dtype=torch.float64, generator=g)
        self.mu = mu / mu.norm(dim=1, keepdim=True) * 1.5 * math.sqrt(self.lam.sum().item())   # means ~1.5 within-component spreads from 0
        self.mu, self.lam = self.mu.to(dev), self.lam.to(dev)

    def sample(self, n, g):
        k = torch.randint(0, self.K, (n,), generator=g, device="cpu").to(dev)
        z = torch.randn(n, self.d, dtype=torch.float64, generator=g).to(dev)
        return self.mu[k] + z * self.lam.sqrt()

    @torch.no_grad()
    def denoise(self, xt, t):
        """Exact E[x | x_t] for x_t = t x + (1 - t) eps; xt (n, d), t scalar."""
        v = t * t * self.lam + (1 - t) ** 2                         # diagonal of Var(x_t | k)
        S = t * self.lam / v
        diff = xt[:, None, :] - t * self.mu[None]                   # (n, K, d)
        logw = -0.5 * (diff.pow(2) / v).sum(-1)
        w = torch.softmax(logw, dim=1)                              # equal priors
        cond = self.mu[None] + S * diff
        return (w[..., None] * cond).sum(1)


def anomalies(gmm, n, g, kind, size):
    x = gmm.sample(n, g)
    d = gmm.d
    if kind == "between":
        a = torch.randint(0, gmm.K, (n,), generator=g).to(dev)
        b = (a + 1 + torch.randint(0, gmm.K - 1, (n,), generator=g).to(dev)) % gmm.K
        z = torch.randn(n, d, dtype=torch.float64, generator=g).to(dev)
        return 0.5 * (gmm.mu[a] + gmm.mu[b]) + z * gmm.lam.sqrt()
    order = torch.argsort(gmm.lam)
    m = max(1, d // 10)
    idx = {"precise": order[:m], "loose": order[-m:]}.get(kind)
    u = torch.zeros(n, d, dtype=torch.float64, device=dev)
    if idx is None:   # random direction
        u = torch.randn(n, d, dtype=torch.float64, generator=g).to(dev)
    else:
        u[:, idx] = torch.randn(n, len(idx), dtype=torch.float64, generator=g).to(dev)
    u = u / u.norm(dim=1, keepdim=True)
    return x + size * u


SIZES = {"precise": 0.6, "loose": 1.2, "random": 0.9}


def residual_sets(den, x, t, g, n_ref=64):
    """Residual (prediction - x) of each estimator at level t; den(xt, t) -> x_hat."""
    eps = torch.randn((n_ref,) + x.shape, dtype=x.dtype, generator=g).to(dev)
    f = lambda e: den(t * x + (1 - t) * e, t) - x
    r0, r1, r2 = f(eps[0]), f(-eps[0]), f(eps[1])
    ref = torch.stack([f(eps[k]) for k in range(n_ref)]).mean(0)
    return {"D1": r0, "I2": (r0 + r2) / 2, "A2": (r0 + r1) / 2, "Z": f(torch.zeros_like(x)), "REF": ref}


def odd_even(den, x, t, g, n=64):
    """Exact decomposition on normal points: residual f(e) = m + o(e) + e'(e); returns V_o, V_e per point averaged."""
    eps = torch.randn((n,) + x.shape, dtype=x.dtype, generator=g).to(dev)
    fp = torch.stack([den(t * x + (1 - t) * eps[k], t) for k in range(n)])
    fm = torch.stack([den(t * x - (1 - t) * eps[k], t) for k in range(n)])
    o, e = (fp - fm) / 2, (fp + fm) / 2
    Vo = o.pow(2).sum(-1).mean().item()
    Ve = (e - e.mean(0, keepdim=True)).pow(2).sum(-1).mean().item()
    return Vo, Ve


def run(den, gmm, seed, tag):
    g = torch.Generator().manual_seed(1000 + seed)
    xn_val = gmm.sample(2000, g)
    xn = gmm.sample(2000, g)
    xa = {k: anomalies(gmm, 1000, g, k, SIZES.get(k, 0)) for k in ("precise", "loose", "between", "random")}
    rows = []
    acc = {}
    for j, t in enumerate(LEVELS.tolist()):
        Vo, Ve = odd_even(den, xn[:500], t, g)
        rv = residual_sets(den, xn_val, t, g)
        var = {k: v.var(0) + 1e-12 for k, v in rv.items()}
        rn = residual_sets(den, xn, t, g)
        ra = {k: residual_sets(den, v, t, g) for k, v in xa.items()}
        for est in rn:
            for std in (False, True):
                sc = lambda r: (r.pow(2) / var[est]).mean(-1) if std else r.pow(2).mean(-1)
                sn = sc(rn[est])
                acc.setdefault((est, std, "normal"), []).append(sn)
                for kind in xa:
                    sa = sc(ra[kind][est])
                    acc.setdefault((est, std, kind), []).append(sa)
                    y = np.r_[np.zeros(len(sn)), np.ones(len(sa))]
                    auc = roc_auc_score(y, torch.cat([sn, sa]).cpu().numpy())
                    rows.append(dict(tag=tag, d=gmm.d, seed=seed, t=t, step=j + 1, estimator=est, standardised=std, anomaly=kind, auroc=auc,
                                     V_odd=Vo, V_even=Ve, odd_share=Vo / (Vo + Ve)))
    for (est, std, kind), lst in acc.items():   # 20-level plain average
        if kind == "normal":
            continue
        sn = torch.stack(acc[(est, std, "normal")]).mean(0)
        sa = torch.stack(lst).mean(0)
        y = np.r_[np.zeros(len(sn)), np.ones(len(sa))]
        rows.append(dict(tag=tag, d=gmm.d, seed=seed, t=-1, step=0, estimator=est, standardised=std, anomaly=kind,
                         auroc=roc_auc_score(y, torch.cat([sn, sa]).cpu().numpy())))
    return rows


# ---------------- part 1: exact denoiser ----------------
rows = []
for d in (2, 16, 128, 768):
    for seed in range(3):
        gmm = GMM(d, seed=seed)
        rows += run(gmm.denoise, gmm, seed, "exact")
    print("exact d =", d, "done", flush=True)
pd.DataFrame(rows).to_csv(OUT / "toy_exact.csv", index=False)


# ---------------- part 2: learned denoiser ----------------
class MLP(nn.Module):
    def __init__(self, d, h=512):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(64, h), nn.SiLU(), nn.Linear(h, h))
        self.inp = nn.Linear(d, h)
        self.body = nn.Sequential(nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.out = nn.Linear(h, d)

    def forward(self, xt, t):
        f = torch.exp(-math.log(1e4) * torch.arange(32, device=xt.device) / 32)
        a = 1000 * t[:, None] * f
        te = self.temb(torch.cat([a.cos(), a.sin()], -1))
        return self.out(self.body(self.inp(xt) + te))


rows = []
for d in (16, 128):
    for seed in range(3):
        gmm = GMM(d, seed=seed)
        net = MLP(d).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
        g = torch.Generator().manual_seed(seed)
        for step in range(6000):
            x = gmm.sample(2048, g).float()
            t = torch.sigmoid(-0.8 + 0.8 * torch.randn(2048, device=dev))
            e = torch.randn_like(x)
            xt = t[:, None] * x + (1 - t[:, None]) * e
            xh = net(xt, t)
            v = (xh - xt) / (1 - t[:, None]).clamp_min(0.05)
            loss = (v - (x - e)).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step == 4000:
                for pg in opt.param_groups:
                    pg["lr"] = 2e-4
        net.eval()

        @torch.no_grad()
        def den(xt, t, net=net):
            return net(xt.float(), torch.full((xt.shape[0],), float(t), device=dev)).double()
        rows += run(den, gmm, seed, "learned")
        print("learned d =", d, "seed", seed, "final loss", float(loss), flush=True)
pd.DataFrame(rows).to_csv(OUT / "toy_learned.csv", index=False)
print("done", flush=True)
