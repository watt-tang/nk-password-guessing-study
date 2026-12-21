"""Exact M12 gate architecture and feature order from the auxiliary package."""
import torch
from torch import nn

FEATURES = [
    "position/32",
    "segment_offset/32",
    "log_max_llm_probability",
    "log_max_rf_probability",
    "llm_entropy_normalized",
    "rf_entropy_normalized",
    "total_variation_distance",
    "top1_agreement",
]

class Gate(nn.Module):
    def __init__(self, hidden, activation):
        super().__init__()
        if hidden is None:
            self.net = nn.Linear(8, 1)
        else:
            layers = []
            width = 8
            for out_width in hidden:
                layers.append(nn.Linear(width, out_width))
                layers.append({"tanh": nn.Tanh, "gelu": nn.GELU, "relu": nn.ReLU}[activation]())
                width = out_width
            layers.append(nn.Linear(width, 1))
            self.net = nn.Sequential(*layers)

    def forward(self, x):
        return torch.sigmoid(self.net(x).squeeze(-1))
