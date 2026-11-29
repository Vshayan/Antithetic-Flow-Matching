"""Exact anomaly-detection metrics , computed on GPU by sorting.

All functions return fractions in [0, 1]; reports multiply by 100.
Tie handling follows scikit-learn: one curve point per distinct score value.
AUPRO follows the MVTec AD definition: per-region overlap averaged over all ground-truth connected
components (8-connectivity) of the category, false-positive rate over all normal pixels of the category,
area up to FPR 0.3 divided by 0.3, linear interpolation at the limit.
"""
import numpy as np
import torch
from scipy import ndimage

METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "AUPRO"]


def _as_tensor(x, device, dtype=None):
    if not torch.is_tensor(x):
        x = torch.from_numpy(np.asarray(x))
    return x.to(device=device, dtype=dtype) if dtype else x.to(device)


def _cum_counts(scores, labels, weights=None):
    """Sort descending; cumulative positive (or weight) counts and total counts at each distinct threshold."""
    order = torch.argsort(scores, descending=True)
    s = scores[order]
    y = labels[order].double()
    last = torch.nonzero(s[1:] != s[:-1]).squeeze(1)
    idx = torch.cat([last, torch.tensor([s.numel() - 1], device=s.device)])
    tps = torch.cumsum(y, 0)[idx]
    fps = (idx + 1).double() - tps
    wsum = torch.cumsum(weights[order].double(), 0)[idx] if weights is not None else None
    return tps, fps, wsum


def _trapz(x, y):
    return float(torch.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def binary_metrics(scores, labels, device="cuda"):
    """AUROC, AP (step-wise, as sklearn average_precision_score) and F1max."""
    scores = _as_tensor(scores, device, torch.float32).flatten()
    labels = _as_tensor(labels, device).flatten().bool()
    P = labels.sum().double()
    N = labels.numel() - P
    tps, fps, _ = _cum_counts(scores, labels)
    zero = torch.zeros(1, device=scores.device, dtype=torch.float64)
    tpr = torch.cat([zero, tps / P])
    fpr = torch.cat([zero, fps / N])
    auroc = _trapz(fpr, tpr)
    prec = tps / (tps + fps)
    rec = tps / P
    ap = float(torch.sum((rec - torch.cat([zero, rec[:-1]])) * prec))
    f1 = (2 * prec * rec / (prec + rec).clamp_min(1e-12)).max().item()
    return auroc, ap, f1


def pro_weights(masks):
    """Per-pixel weight 1 / (component size * number of components); masks (N, H, W) uint8/bool numpy."""
    masks = np.asarray(masks).astype(bool)
    w = np.zeros(masks.shape, dtype=np.float64)
    n_regions = 0
    structure = np.ones((3, 3), dtype=int)
    for i in range(masks.shape[0]):
        if not masks[i].any():
            continue
        lab, n = ndimage.label(masks[i], structure=structure)
        sizes = np.bincount(lab.ravel())
        w[i] = np.where(lab > 0, 1.0 / sizes[lab], 0.0)
        n_regions += n
    return w / max(n_regions, 1), n_regions


def aupro(maps, masks, limit=0.3, device="cuda", weights=None):
    maps = _as_tensor(maps, device, torch.float32).flatten()
    m_np = masks.cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)
    if weights is None:
        weights, n_regions = pro_weights(m_np)
        if n_regions == 0:
            return float("nan")
    w = _as_tensor(weights, device, torch.float64).flatten()
    labels = _as_tensor(m_np, device).flatten().bool()
    _, fps, pro = _cum_counts(maps, labels, w)
    zero = torch.zeros(1, device=maps.device, dtype=torch.float64)
    fpr = torch.cat([zero, fps / (~labels).sum().double()])
    pro = torch.cat([zero, pro])
    k = int(torch.searchsorted(fpr, torch.tensor([limit], device=fpr.device, dtype=fpr.dtype), right=True))
    area = _trapz(fpr[:k], pro[:k])
    if k < fpr.numel() and fpr[k - 1] < limit:
        x0, x1, y0, y1 = fpr[k - 1], fpr[k], pro[k - 1], pro[k]
        y_lim = y0 + (y1 - y0) * (limit - x0) / (x1 - x0)
        area += float((limit - x0) * (y0 + y_lim) / 2)
    return area / limit


