"""DiT on a grid of patch features with x-prediction (the flow model f_theta of AFR).

Input: noisy features x_t (B, C, G, G) and the noise level t (B,), t = 1 being clean data. Output: the predicted clean features
(B, C, G, G). DiT-B: 12 blocks, width 768, 12 heads, adaLN-Zero conditioning on t, per-head RMSNorm of queries and keys.
token_mixing=False removes self-attention, so each patch is predicted from itself only (ablation (e) of the paper).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

DIT_SIZES = {"S": (12, 384, 6), "B": (12, 768, 12), "L": (24, 1024, 16)}


def timestep_embedding(t, dim=256, max_period=10000):
    """Sinusoidal embedding of 1000 * t (t in [0, 1])."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (1000.0 * t.float())[..., None] * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimeEmbedder(nn.Module):
    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.mlp(timestep_embedding(t, self.freq_dim))


def sincos_2d(dim, grid):
    """Fixed 2-D sine-cosine position embedding (as in DiT and MAE), shape (grid * grid, dim)."""
    def emb_1d(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    gh, gw = np.meshgrid(np.arange(grid, dtype=np.float32), np.arange(grid, dtype=np.float32), indexing="ij")
    emb = np.concatenate([emb_1d(dim // 2, gh), emb_1d(dim // 2, gw)], axis=1)
    return torch.from_numpy(emb).float()


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout=0.0):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.drop(self.proj(x.transpose(1, 2).reshape(B, N, D)))


class Mlp(nn.Module):
    def __init__(self, dim, hidden, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0, attn=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads, dropout) if attn else None
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)   # adaLN-Zero
        if self.attn is not None:
            x = x + g1 * self.attn(modulate(self.norm1(x), s1, sc1))
        return x + g2 * self.mlp(modulate(self.norm2(x), s2, sc2))


class FinalLayer(nn.Module):
    def __init__(self, dim, out):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.linear = nn.Linear(dim, out)

    def forward(self, x, c):
        shift, scale = self.ada(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm(x), shift, scale))


class ADiT(nn.Module):
    def __init__(self, in_ch=768, grid=32, size="B", dropout=0.0, grad_checkpoint=False, token_mixing=True):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        depth, dim, heads = DIT_SIZES[size]
        self.in_ch, self.grid, self.dim = in_ch, grid, dim
        self.x_embed = nn.Linear(in_ch, dim)
        self.register_buffer("pos", sincos_2d(dim, grid)[None], persistent=False)
        self.t_embed = TimeEmbedder(dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, 4.0, dropout, token_mixing) for _ in range(depth)])
        self.final = FinalLayer(dim, in_ch)
        self._init()

    def _init(self):
        def basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(basic)
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)
        for b in self.blocks:
            nn.init.zeros_(b.ada[-1].weight)
            nn.init.zeros_(b.ada[-1].bias)
        nn.init.zeros_(self.final.ada[-1].weight)
        nn.init.zeros_(self.final.ada[-1].bias)
        nn.init.zeros_(self.final.linear.weight)
        nn.init.zeros_(self.final.linear.bias)

    def forward(self, x, t):
        B, C, G, _ = x.shape
        h = self.x_embed(x.flatten(2).transpose(1, 2)) + self.pos
        c = self.t_embed(t[:, None])   # (B, 1, D), shared by all patches
        for blk in self.blocks:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(blk, h, c, use_reentrant=False)
            else:
                h = blk(h, c)
        out = self.final(h, c)
        return out.transpose(1, 2).reshape(B, C, G, G)
