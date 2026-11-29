"""Token map -> pixel map -> image score ."""
import math

import torch
import torch.nn.functional as F


def gaussian_kernel1d(sigma, truncate=4.0, device="cpu"):
    r = int(truncate * sigma + 0.5)
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x, sigma=4.0):
    """x: (N, H, W). Separable blur, reflect padding (as scipy.ndimage.gaussian_filter, truncate 4)."""
    k = gaussian_kernel1d(sigma, device=x.device)
    r = (k.numel() - 1) // 2
    x = x[:, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x[:, 0]


@torch.no_grad()
def token_to_pixel(token_maps, size=256, sigma=4.0, chunk=256):
    """(N, G, G) -> (N, size, size): bilinear upsampling then Gaussian blur."""
    out = []
    for i in range(0, token_maps.shape[0], chunk):
        t = token_maps[i:i + chunk].float()
        p = F.interpolate(t[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
        out.append(gaussian_blur(p, sigma) if sigma > 0 else p)
    return torch.cat(out)


def image_score(pixel_maps, rule="max_plus_top1"):
    """'max_plus_top1': max of the map plus the mean of its top 1% pixels (Default); 'max': maximum only."""
    flat = pixel_maps.flatten(1)
    mx = flat.max(1).values
    if rule == "max":
        return mx
    k = max(1, int(math.ceil(0.01 * flat.shape[1])))
    return mx + flat.topk(k, dim=1).values.mean(1)
