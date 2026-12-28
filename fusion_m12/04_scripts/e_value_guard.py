"""Shared, leak-free gate feature construction for training and sampling."""

from __future__ import annotations

import math
import torch

from fusion_paths import configure_rfguess_imports

configure_rfguess_imports()
import rfguess as R


def gate_feature_tensor(p_llm, p_rf, prefixes, device):
    """Build the 8 gate features. `prefixes` must be the already-generated prefixes
    (pw[:i]); never pass a complete password when predicting an earlier position."""
    p_llm = p_llm.to(device=device, dtype=torch.float32).clamp_min(1e-12)
    p_rf = p_rf.to(device=device, dtype=torch.float32).clamp_min(1e-12)
    position = torch.tensor(
        [len(prefix) / 32.0 for prefix in prefixes],
        dtype=torch.float32,
        device=device,
    )
    segment_offset = torch.tensor(
        [R.prefix_seg_offset(prefix, len(prefix)) / 32.0 for prefix in prefixes],
        dtype=torch.float32,
        device=device,
    )
    log_max_llm = torch.log(p_llm.max(dim=-1).values)
    log_max_rf = torch.log(p_rf.max(dim=-1).values)
    entropy_llm = -(p_llm * torch.log(p_llm)).sum(dim=-1) / math.log(96)
    entropy_rf = -(p_rf * torch.log(p_rf)).sum(dim=-1) / math.log(96)
    tv = 0.5 * (p_llm - p_rf).abs().sum(dim=-1)
    agreement = (
        p_llm.argmax(dim=-1) == p_rf.argmax(dim=-1)
    ).to(torch.float32)
    return torch.stack(
        [
            position,
            segment_offset,
            log_max_llm,
            log_max_rf,
            entropy_llm,
            entropy_rf,
            tv,
            agreement,
        ],
        dim=-1,
    )


def load_mlp_gate(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    from gate_model import Gate

    model = Gate(payload["config"]["hidden"], payload["config"]["activation"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    model.to(device)
    return {
        "model": model,
        "mean": torch.tensor(payload["feature_mean"], device=device, dtype=torch.float32),
        "std": torch.tensor(payload["feature_std"], device=device, dtype=torch.float32),
        "config": payload["config"],
    }


def apply_gate(features, gate=None, weights=None, bias=None):
    if gate is not None:
        normalized = (features - gate["mean"]) / gate["std"]
        return gate["model"](normalized)
    return torch.sigmoid(features @ weights + bias)
