"""Frozen DINOv2 features and their cache.

Features: DINOv2 ViT-B/14 with registers (torch.hub, pinned commit). The patch outputs of blocks 3 to 10 (counting from 0) are each
layer-normalized (no affine parameters) and averaged. A 448 x 448 input gives a 32 x 32 grid of 768-channel patch features
(F-DINO-32, the main setting), a 224 x 224 input a 16 x 16 grid (F-DINO-16, used by the denoiser ablation).

Usage: python -m afr.features --dataset mvtec [--feature F-DINO-32]
Writes <AFR_WORK>/features/<dataset>/<feature>/{train,val_normal,test,stats}.pt. train excludes the held-out normal images (val_normal);
stats.pt holds the per-channel mean and standard deviation over all train patches, used to standardize every split.
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from afr.data import ImageList, get_split, list_dataset
from afr.paths import FEAT_ROOT

FEATURE_SPECS = {"F-DINO-32": (448, 32), "F-DINO-16": (224, 16)}   # id: (input size, grid)
DINOV2_HUB = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"


class DINOv2Features(nn.Module):
    def __init__(self, grid, blocks=tuple(range(3, 11))):
        super().__init__()
        self.net = torch.hub.load(DINOV2_HUB, "dinov2_vitb14_reg", trust_repo=True)
        self.blocks, self.grid, self.channels = list(blocks), grid, 768
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        outs = self.net.get_intermediate_layers(x, n=self.blocks, reshape=False, norm=False)   # (B, N, 768) each
        f = torch.stack([F.layer_norm(o, (o.shape[-1],)) for o in outs]).mean(0)
        B, N, C = f.shape
        assert N == self.grid * self.grid
        return f.transpose(1, 2).reshape(B, C, self.grid, self.grid)


def build_extractor(feature_id):
    size, grid = FEATURE_SPECS[feature_id]
    return DINOv2Features(grid), size


def extract(model, items, size, with_mask, bs, workers, device):
    dl = torch.utils.data.DataLoader(ImageList(items, size, with_mask=with_mask), batch_size=bs, num_workers=workers,
                                     shuffle=False, pin_memory=True)
    feats, masks = [], []
    for batch in dl:
        x = batch[0] if with_mask else batch
        with torch.no_grad():
            f = model(x.to(device, non_blocking=True))
        feats.append(f.half().cpu())
        if with_mask:
            masks.append(batch[1])
    return torch.cat(feats), (torch.cat(masks) if with_mask else None)


def channel_stats(f):
    """Per-channel mean and (unbiased) standard deviation over all patches, in float64 chunks. f: (n, C, G, G)."""
    C = f.shape[1]
    s1 = torch.zeros(C, dtype=torch.float64)
    s2 = torch.zeros(C, dtype=torch.float64)
    n = 0
    for i in range(0, f.shape[0], 256):
        x = f[i:i + 256].double().permute(0, 2, 3, 1).reshape(-1, C)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        n += x.shape[0]
    mean = s1 / n
    std = ((s2 - n * mean * mean) / (n - 1)).clamp_min(0).sqrt()
    return mean, std, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mvtec", "visa", "btad"])
    ap.add_argument("--feature", default="F-DINO-32", choices=list(FEATURE_SPECS))
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    device = "cuda"
    model, size = build_extractor(args.feature)
    model = model.to(device)
    out = FEAT_ROOT / args.dataset / args.feature
    out.mkdir(parents=True, exist_ok=True)
    train, test = list_dataset(args.dataset)
    val_paths = {p for ps in get_split(args.dataset).values() for p in ps}
    tr_items = [it for it in train if it["path"] not in val_paths]
    va_items = [it for it in train if it["path"] in val_paths]
    assert len(va_items) == len(val_paths), "held-out paths not found: check the dataset root"
    t0 = time.time()
    for name, items, with_mask in [("train", tr_items, False), ("val_normal", va_items, False), ("test", test, True)]:
        f, m = extract(model, items, size, with_mask, args.bs, args.workers, device)
        rec = dict(features=f, paths=[it["path"] for it in items], categories=[it["category"] for it in items], feature_id=args.feature)
        if with_mask:
            rec.update(masks=m, labels=torch.tensor([it["label"] for it in items]), defects=[it["defect"] for it in items],
                       mask_paths=[it["mask"] for it in items])
        torch.save(rec, out / f"{name}.pt")
        print(f"{name}: {tuple(f.shape)}  ({time.time() - t0:.0f}s)", flush=True)
        if name == "train":
            mean, std, n = channel_stats(f)
            torch.save(dict(mean=mean.float(), std=std.float(), n_tokens=n,
                            source="train split (held-out normal images excluded), all categories pooled"), out / "stats.pt")


def load_split(dataset, feature, split, device="cpu"):
    """Standardized features (n, C, G, G) in float32 and the record of the split (paths, categories, masks, labels, ...)."""
    fdir = FEAT_ROOT / dataset / feature
    d = torch.load(fdir / f"{split}.pt")
    st = torch.load(fdir / "stats.pt")
    x = (d["features"].float() - st["mean"].view(1, -1, 1, 1)) / st["std"].clamp_min(1e-6).view(1, -1, 1, 1)
    return x.to(device), d


if __name__ == "__main__":
    main()
