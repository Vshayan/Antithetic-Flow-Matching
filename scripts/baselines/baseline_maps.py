"""Anomaly maps and image scores of INP-Former or Dinomaly on our test lists, made exactly as their own test code makes them, so that all
methods are evaluated by one metric code on one set of masks.
  INP-Former: github.com/luow23/INP-Former, commit 17d2653 (INP_Former_Multi_Class.py + utils.evaluation_batch).
  Dinomaly:   github.com/guojiajeremy/Dinomaly, commit 1f252be (dinomaly_mvtec_uni.py / dinomaly_visa_uni.py + utils.evaluation_batch).
Map: 1 - cosine similarity between encoder and decoder features of the two fused layer groups, upsampled to 392 (bilinear), averaged,
resized to 256 (bilinear) and blurred with their 5-tap Gaussian (sigma 4), on the central 392 x 392 region of the 448 x 448 resize.
Image score: mean of the top 1% of the map, as in their test code.
Usage: python scripts/baselines/baseline_maps.py --method inp|dinomaly --repo <their repo> --weights <model.pth> --dataset mvtec --tag released
Writes <AFR_WORK>/baselines/<tag>_<dataset>.npz with map (n, 256, 256) float32 and score (n,), in the order of our test.pt."""
import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.paths import FEAT_ROOT, WORK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--method", required=True, choices=["inp", "dinomaly"])
ap.add_argument("--repo", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--dataset", required=True, choices=["mvtec", "visa", "btad"])
ap.add_argument("--tag", required=True)
args = ap.parse_args()
sys.path.insert(0, str(Path(args.repo).resolve()))
import models.vit_encoder as vit_encoder  # noqa: E402
from dataset import get_data_transforms  # noqa: E402
from utils import cal_anomaly_maps, get_gaussian_kernel  # noqa: E402

dev = "cuda"
vit_encoder._WEIGHTS_DIR = str(Path(args.repo) / "backbones" / "weights")
target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
fuse = [[0, 1, 2, 3], [4, 5, 6, 7]]
encoder = vit_encoder.load("dinov2reg_vit_base_14")
D, H = 768, 12
if args.method == "inp":   # as in INP_Former_Multi_Class.py (ViT-B, INP_num 6)
    from models.uad import INP_Former
    from models.vision_transformer import Aggregation_Block, Mlp, Prototype_Block
    bottleneck = nn.ModuleList([Mlp(D, D * 4, D, drop=0.)])
    inp = nn.ParameterList([nn.Parameter(torch.randn(6, D)) for _ in range(1)])
    extractor = nn.ModuleList([Aggregation_Block(dim=D, num_heads=H, mlp_ratio=4., qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))])
    decoder = nn.ModuleList([Prototype_Block(dim=D, num_heads=H, mlp_ratio=4., qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))
                             for _ in range(8)])
    model = INP_Former(encoder=encoder, bottleneck=bottleneck, aggregation=extractor, decoder=decoder, target_layers=target_layers,
                       remove_class_token=True, fuse_layer_encoder=fuse, fuse_layer_decoder=fuse, prototype_token=inp)
else:                      # as in dinomaly_mvtec_uni.py (ViT-B, linear-attention decoder, noisy bottleneck)
    from models.uad import ViTill
    from models.vision_transformer import Block as VitBlock, LinearAttention2, bMlp
    bottleneck = nn.ModuleList([bMlp(D, D * 4, D, drop=0.2)])
    decoder = nn.ModuleList([VitBlock(dim=D, num_heads=H, mlp_ratio=4., qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
                                      attn=LinearAttention2) for _ in range(8)])
    model = ViTill(encoder=encoder, bottleneck=bottleneck, decoder=decoder, target_layers=target_layers, mask_neighbor_size=0,
                   fuse_layer_encoder=fuse, fuse_layer_decoder=fuse)
model = model.to(dev)
model.load_state_dict(torch.load(args.weights, map_location="cpu"), strict=True)
model.eval()

tf, _ = get_data_transforms(448, 392)
paths = torch.load(FEAT_ROOT / args.dataset / "F-DINO-32" / "test.pt", mmap=True)["paths"]
gk = get_gaussian_kernel(kernel_size=5, sigma=4).to(dev)
n = len(paths)
MAP = np.zeros((n, 256, 256), np.float32)
SC = np.zeros(n, np.float32)
with torch.no_grad():
    for s in range(0, n, 16):
        ps = paths[s:s + 16]
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in ps]).to(dev)
        en, de = model(x)[:2]
        a, _ = cal_anomaly_maps(en, de, x.shape[-1])
        a = gk(F.interpolate(a, size=256, mode="bilinear", align_corners=False))
        MAP[s:s + len(ps)] = a[:, 0].cpu().numpy()
        f = a.flatten(1)
        SC[s:s + len(ps)] = torch.sort(f, dim=1, descending=True)[0][:, :int(f.shape[1] * 0.01)].mean(1).cpu().numpy()
out = WORK / "baselines"
out.mkdir(parents=True, exist_ok=True)
np.savez(out / f"{args.tag}_{args.dataset}.npz", map=MAP, score=SC)
print("written:", out / f"{args.tag}_{args.dataset}.npz", flush=True)
