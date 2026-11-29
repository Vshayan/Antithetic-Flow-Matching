from afr.models.dit import ADiT
from afr.models.unet import AUNet


def build_model(cfg, in_ch, grid):
    """dit: DiT (the flow model of AFR). unet / fmunet: U-Nets of the denoiser ablation."""
    m = cfg["model"]
    if m["arch"] == "dit":
        return ADiT(in_ch, grid, m.get("size", "B"), m.get("dropout", 0.0), m.get("grad_checkpoint", False), m.get("token_mixing", True))
    if m["arch"] == "unet":
        return AUNet(in_ch, grid, base=m.get("base", 192), mult=tuple(m.get("mult", (1, 2, 4))), num_res=m.get("num_res", 2),
                     attn_levels=tuple(m.get("attn_levels", (1, 2))), dropout=m.get("dropout", 0.0),
                     pos_embed=m.get("pos_embed", False), resample=m.get("resample", True))
    if m["arch"] == "fmunet":
        from afr.models.fm_unet import FMUNet
        return FMUNet(in_ch, grid, channel_mult=tuple(m.get("channel_mult", (1, 1, 2, 2, 4))))
    raise ValueError(m["arch"])
