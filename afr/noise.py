"""Deterministic noise and a batched network wrapper.

image_noise: the noise of image number i (its position in the split) for seed k comes from its own generator, so every run, model and
estimator sees exactly the same noise. AFR's antithetic pair is (+e, -e) with e = image_noise(ids, 0). Seeds 1 to 3 give the further
draws of the ablations (two independent draws use seeds 0 and 1, four pairs use +-seeds 0 to 3).
"""
import torch

NOISE_BASE = 1_000_003


def image_noise(ids, seed, shape, device):
    out = torch.empty((len(ids),) + tuple(shape), device=device)
    for j, i in enumerate(ids):
        g = torch.Generator(device=device).manual_seed(NOISE_BASE * (seed + 1) + int(i))
        out[j] = torch.randn(shape, generator=g, device=device)
    return out


class Net:
    """Wraps a trained model: x_hat from (x_t, t) in bfloat16, in batches of max_batch."""

    def __init__(self, model, pred="x", clip=0.05, max_batch=80):
        self.model, self.pred, self.clip, self.max_batch = model.eval(), pred, clip, max_batch

    @torch.no_grad()
    def __call__(self, x_t, t):
        outs = []
        for i in range(0, x_t.shape[0], self.max_batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs.append(self.model(x_t[i:i + self.max_batch], t[i:i + self.max_batch]).float())
        out = torch.cat(outs)
        if self.pred == "x":
            return out
        return x_t + (1 - t.view(-1, 1, 1, 1)) * out   # v-prediction: x_hat = x_t + (1 - t) v
