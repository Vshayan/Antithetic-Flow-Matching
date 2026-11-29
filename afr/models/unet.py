"""A-UNet: ADM-style U-Net on the token grid with a per-pixel time map (PLAN section 5.6).

Base 192 channels, multipliers (1, 2, 4), 2 residual blocks per level, self-attention at the two lowest
resolutions. Time: the embedding of every token's tau forms a map (B, E, G, G); each residual block gets a
per-location scale and shift from a 1x1 convolution of that map, average-pooled to the block's resolution.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from afr.models.dit import TimeEmbedder, sincos_2d


def zero(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


def norm(c):
    return nn.GroupNorm(32, c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.0):
        super().__init__()
        self.in_layers = nn.Sequential(norm(cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1))
        self.emb = nn.Conv2d(emb_dim, 2 * cout, 1)  # applied to SiLU(time map), pooled to this resolution
        self.out_norm = norm(cout)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Dropout(dropout), zero(nn.Conv2d(cout, cout, 3, padding=1)))
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x, emb):
        h = self.in_layers(x)
        scale, shift = self.emb(emb).chunk(2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        return self.skip(x) + self.out_layers(h)


class AttnBlock(nn.Module):
    def __init__(self, c, head_ch=64):
        super().__init__()
        self.heads = c // head_ch
        self.norm = norm(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = zero(nn.Conv2d(c, c, 1))

    def forward(self, x, emb=None):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.op = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x, emb=None):
        return self.op(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x, emb=None):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class Seq(nn.ModuleList):
    def forward(self, x, embs):
        for m in self:
            x = m(x, embs[x.shape[-1]]) if isinstance(m, ResBlock) else m(x)
        return x


class AUNet(nn.Module):
    def __init__(self, in_ch=272, grid=16, base=192, mult=(1, 2, 4), num_res=2, attn_levels=(1, 2), dropout=0.0,
                 pos_embed=False, resample=True):
        super().__init__()
        self.grid = grid
        emb_dim = 4 * base
        self.t_embed = TimeEmbedder(emb_dim)
        self.inp = nn.Conv2d(in_ch, base, 3, padding=1)
        # Stage 11 C2: DiT's fixed 2D sine-cosine embedding (base channels) added after the first convolution
        self.register_buffer("pos", sincos_2d(base, grid).T.reshape(1, base, grid, grid) if pos_embed else None,
                             persistent=False)
        self.down = nn.ModuleList()
        chans, ch = [base], base
        for lvl, m in enumerate(mult):
            for _ in range(num_res):
                blk = Seq([ResBlock(ch, base * m, emb_dim, dropout)])
                ch = base * m
                if lvl in attn_levels:
                    blk.append(AttnBlock(ch))
                self.down.append(blk)
                chans.append(ch)
            if lvl != len(mult) - 1:
                # Stage 12 R-flat (resample=False): no down-sampling; the skip connection is kept (an identity step), so
                # the block structure, channels and skips match W-UNet and every block runs at the full grid
                self.down.append(Seq([Down(ch)] if resample else []))
                chans.append(ch)
        self.mid = Seq([ResBlock(ch, ch, emb_dim, dropout), AttnBlock(ch), ResBlock(ch, ch, emb_dim, dropout)])
        self.up = nn.ModuleList()
        for lvl, m in list(enumerate(mult))[::-1]:
            for i in range(num_res + 1):
                blk = Seq([ResBlock(ch + chans.pop(), base * m, emb_dim, dropout)])
                ch = base * m
                if lvl in attn_levels:
                    blk.append(AttnBlock(ch))
                if lvl and i == num_res and resample:
                    blk.append(Up(ch))
                self.up.append(blk)
        self.out = nn.Sequential(norm(ch), nn.SiLU(), zero(nn.Conv2d(ch, in_ch, 3, padding=1)))

    def forward(self, x, tau, key_mask=None):
        assert key_mask is None, "attention masks are DiT-only"
        B, C, G, _ = x.shape
        if tau.dim() == 1:
            e = self.t_embed(tau)[:, :, None, None]  # (B, E, 1, 1), broadcast over the grid
        else:
            e = self.t_embed(tau).transpose(1, 2).reshape(B, -1, G, G)
        e = F.silu(e)
        embs = {}
        for r in (G, G // 2, G // 4, G // 8):
            if r >= 1:
                embs[r] = e if e.shape[-1] == 1 else F.avg_pool2d(e, G // r)
        h = self.inp(x)
        if self.pos is not None:
            h = h + self.pos
        hs = [h]
        for blk in self.down:
            h = blk(h, embs)
            hs.append(h)
        h = self.mid(h, embs)
        for blk in self.up:
            h = blk(torch.cat([h, hs.pop()], dim=1), embs)
        return self.out(h)
