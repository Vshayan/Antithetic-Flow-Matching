"""Evaluation of patch-score maps under the three protocols of the paper.

Every protocol upsamples the (G, G) patch scores bilinearly to 256 x 256 and smooths them with a Gaussian (sigma = 4 pixels); the image score is
the maximum of the map plus the mean of its top 1%.
  full image     the whole 256 x 256 map against the masks resized to 256 x 256 (nearest neighbor).
  crop, strict   the central 392 x 392 region of the 448 x 448 resize used by INP-Former and Dinomaly ([16:240] of the 256 map), resampled
                 to 256 x 256, against strict masks: nearest-neighbor resizing, so every pixel keeps its label.
  crop, loose    the same region against loose masks, the rule of Dinomaly's and INP-Former's evaluation code: the binarized mask is resized
                 to 448 x 448 bilinearly, center-cropped to 392, resized to 256 (nearest) and every nonzero pixel counts as defective.
Metrics (fractions times 100, averaged over categories): image AUROC, AP and F1max, pixel AUROC, AP and F1max, AUPRO up to a false-positive
rate of 0.3, and mAD, the mean of the seven.

Usage: python -m afr.evaluate --dataset mvtec [--pass mvtec] [--save-maps]
Reads <AFR_WORK>/passes/<pass>/test_d.npy, writes <AFR_WORK>/results/<pass>/{metrics.csv, per_category.csv} (and crop_maps.npz with the
crop maps and image scores, used by the paired bootstrap).
"""
import argparse
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from afr.data import list_dataset
from afr.metrics import METRICS, _cum_counts, _trapz, binary_metrics, pro_weights
from afr.paths import FEAT_ROOT, PASS_ROOT, RESULTS_ROOT
from afr.postprocess import token_to_pixel

PROTOCOLS = ("full image", "crop, strict", "crop, loose")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def aupro_cached(maps, labels, weights, limit=0.3):
    """AUPRO with precomputed per-pixel weights (1 / (region size x number of regions)), see afr.metrics.pro_weights."""
    _, fps, pro = _cum_counts(maps.flatten().float(), labels.flatten(), weights.flatten())
    zero = torch.zeros(1, device=maps.device, dtype=torch.float64)
    fpr = torch.cat([zero, fps / (~labels).sum().double()])
    pro = torch.cat([zero, pro])
    k = int(torch.searchsorted(fpr, torch.tensor([limit], device=fpr.device, dtype=fpr.dtype), right=True))
    area = _trapz(fpr[:k], pro[:k])
    if k < fpr.numel() and fpr[k - 1] < limit:
        x0, x1, y0, y1 = fpr[k - 1], fpr[k], pro[k - 1], pro[k]
        area += float((limit - x0) * (y0 + y0 + (y1 - y0) * (limit - x0) / (x1 - x0)) / 2)
    return area / limit


def strict_masks(masks256):
    """Strict masks of the crop region from the 256 x 256 masks: nearest to 448, crop [28:420], nearest to 256."""
    m = F.interpolate(masks256[:, None].float(), size=(448, 448), mode="nearest")[:, :, 28:420, 28:420]
    return F.interpolate(m, size=(256, 256), mode="nearest")[:, 0] > 0.5


_LOOSE_TF = transforms.Compose([transforms.Resize((448, 448)), transforms.CenterCrop(392), transforms.ToTensor()])


def loose_mask(mask_path):
    """Loose mask of one test image, as Dinomaly's and INP-Former's data loaders build it (mask_path None: normal image)."""
    if mask_path is None:
        return torch.zeros(256, 256, dtype=torch.bool)
    m = np.array(Image.open(mask_path))
    if m.ndim == 3:
        m = m[..., 0]
    g = _LOOSE_TF(Image.fromarray(((m != 0) * 255).astype(np.uint8)))
    return F.interpolate(g[None], size=256, mode="nearest")[0, 0] > 0


def loose_masks(dataset, test):
    if "loose_masks" in test:   # precomputed (offline evaluation without the dataset)
        return test["loose_masks"].bool()
    paths = test.get("mask_paths")
    if paths is None:   # older caches: look the masks up by image path
        mask_of = {it["path"]: it.get("mask") for it in list_dataset(dataset)[1]}
        paths = [mask_of[p] for p in test["paths"]]
    return torch.stack([loose_mask(p) for p in paths])


@torch.no_grad()
def crop_pixel(tok, device=DEVICE, chunk=64):
    """(n, G, G) patch scores -> (n, 256, 256) maps of the crop region."""
    out = []
    for i in range(0, tok.shape[0], chunk):
        p = token_to_pixel(tok[i:i + chunk].to(device).float())[:, None, 16:240, 16:240]
        out.append(F.interpolate(p, size=(256, 256), mode="bilinear", align_corners=False)[:, 0].cpu())
    return torch.cat(out)


class Evaluator:
    """Prepares labels, masks and AUPRO weights of one test set once, then evaluates any number of patch-score maps."""

    def __init__(self, dataset, feature="F-DINO-32", protocols=PROTOCOLS, device=DEVICE):
        test = torch.load(FEAT_ROOT / dataset / feature / "test.pt", mmap=True)
        self.dev, self.protocols = device, protocols
        self.labels = test["labels"].numpy()
        self.cats = np.array(test["categories"])
        self.CATS = sorted(set(self.cats))
        self.idx = {c: np.nonzero(self.cats == c)[0] for c in self.CATS}
        gt = {}
        if "full image" in protocols:
            gt["full image"] = test["masks"].bool()
        if "crop, strict" in protocols:
            gt["crop, strict"] = strict_masks(test["masks"])
        if "crop, loose" in protocols:
            gt["crop, loose"] = loose_masks(dataset, test)
        self.gt = gt
        self.w = {g: {c: torch.from_numpy(pro_weights(m[self.idx[c]].numpy())[0]) for c in self.CATS} for g, m in gt.items()}

    @torch.no_grad()
    def table(self, pix, img, protocol):
        """Metrics of pixel maps pix (n, 256, 256) and image scores img (n,) under one protocol: categories + 'mean'."""
        rows = {}
        for c in self.CATS:
            i = self.idx[c]
            g, m = self.gt[protocol][i].to(self.dev), pix[i].to(self.dev)
            r = [*binary_metrics(img[i], self.labels[i], "cpu"), *binary_metrics(m, g, self.dev),
                 aupro_cached(m, g, self.w[protocol][c].to(self.dev))]
            rows[c] = dict(zip(METRICS, 100 * np.array(r)))
        df = pd.DataFrame(rows).T
        df["mAD"] = df[METRICS].mean(1)
        df.loc["mean"] = df.mean()
        return df

    @torch.no_grad()
    def __call__(self, tok, return_maps=False):
        """tok (n, G, G) patch scores. Returns {protocol: DataFrame (categories + 'mean') x (7 metrics + mAD)} and, optionally,
        the crop maps and their image scores."""
        maps = {}
        if "full image" in self.protocols:
            maps["full image"] = torch.cat([token_to_pixel(tok[i:i + 64].to(self.dev).float()).cpu() for i in range(0, tok.shape[0], 64)])
        crop = crop_pixel(tok, self.dev) if any(p.startswith("crop") for p in self.protocols) else None
        out, scores = {}, {}
        for p in self.protocols:
            pix = maps["full image"] if p == "full image" else crop
            key = "full" if p == "full image" else "crop"
            if key not in scores:
                scores[key] = top1_score(pix)
            out[p] = self.table(pix, scores[key], p)
        if return_maps:
            return out, crop, scores.get("crop")
        return out


def top1_score(pix):
    """Image score: maximum of the map plus the mean of its top 1%."""
    f = pix.flatten(1)
    return f.max(1).values + f.topk(math.ceil(0.01 * f.shape[1]), dim=1).values.mean(1)


def summary(res):
    """One row per protocol with the category means."""
    return pd.DataFrame({p: df.loc["mean"] for p, df in res.items()}).T


def main():
    from afr.score import afr_map
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mvtec", "visa", "btad"])
    ap.add_argument("--pass", dest="pass_name", help="folder under <AFR_WORK>/passes (default: the dataset)")
    ap.add_argument("--feature", default=None, help="feature id of the pass (default: read from pass.json)")
    ap.add_argument("--save-maps", action="store_true")
    args = ap.parse_args()
    import json
    name = args.pass_name or args.dataset
    pdir = PASS_ROOT / name
    feature = args.feature or json.load(open(pdir / "pass.json"))["feature"]
    tok = afr_map(np.load(pdir / "test_d.npy", mmap_mode="r"))
    ev = Evaluator(args.dataset, feature)
    res, crop, score = ev(tok, return_maps=True)
    out = RESULTS_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    s = summary(res)
    s.to_csv(out / "metrics.csv", float_format="%.4f")
    pd.concat({p: df for p, df in res.items()}, names=["protocol", "category"]).to_csv(out / "per_category.csv", float_format="%.4f")
    if args.save_maps:
        np.savez(out / "crop_maps.npz", map=crop.numpy(), score=score.numpy().astype(np.float32))
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 200, "display.max_columns", 20):
        print(s)


if __name__ == "__main__":
    main()
