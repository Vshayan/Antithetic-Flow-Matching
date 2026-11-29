"""The U-Net of the official Flow Mismatching code (github.com/ShengzheC/Flow-Mismatching, commit 2519636, MIT licence, copied in
third_party/flow_mismatching), used as is with input and output channels set to the feature channel count and no class label.
The deepest level is dropped (channel_mult (1, 1, 2, 2, 4)) so that a 16 x 16 grid reaches 1 x 1. Used only by ablation (e)."""
import sys
from pathlib import Path

import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "flow_mismatching"))
from flow_mismatching.unet import UNetModel  # noqa: E402


class FMUNet(nn.Module):
    def __init__(self, in_ch=768, grid=16, channel_mult=(1, 1, 2, 2, 4)):
        super().__init__()
        self.grid = grid
        self.net = UNetModel(in_channels=in_ch, out_channels=in_ch, channel_mult=tuple(channel_mult))

    def forward(self, x, t):
        return self.net(x, t)
