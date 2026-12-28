"""Monte Carlo rank estimation for the leak-free prefix-gated fusion model."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_compat
from fusion_paths import (
    rf_model_path,
    test_path,
    ADAPTERS,
    PASS_ROOT,
    RF_ROOT,
    RUNS,
    TEST_ROOT,
    UPSTREAM,
    configure_rfguess_imports,
    portable_path,
)
from evaluate_7b_top3 import load_model


configure_rfguess_imports()
import rfguess as R


TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")
BUDGETS = (1_000_000, 10_000_000, 100_000_000)
SCENARIOS = {
    ("rockyou", "rockyou"): 1,
    ("rockyou", "000webhost"): 2,
    ("rockyou", "taobao"): 3,
    ("rockyou", "libero"): 4,
    ("000webhost", "rockyou"): 5,
    ("000webhost", "000webhost"): 6,
    ("000webhost", "toabao"): 7,
}


def load_stream(path: Path):
    samples, stored = [], []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            samples.append(row["password"])
            stored.append(row.get("log_probability"))
    return samples


def load_stream_logs(path: Path):
    samples, stored = [], []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            samples.append(row["password"])
            if "log_probability" in row:
                stored.append(float(row["log_probability"]))
            else:
                stored.append(math.log(float(row["probability"])))
    return samples, np.asarray(stored, dtype=np.float64)


@torch.no_grad()
def score_fused_logps(
    model,
    tokenizer,
    clf,
    gate_weights,
    gate_bias,
    passwords,
    batch_size=64,
    gate_model=None,
):
    search_compat.install(UPSTREAM)
    from src.utils.tokenize import process_test_trawling

    prompt = process_test_trawling(tokenizer, 1)["input_ids_no_response"].to(model.device)
    prompt_length = len(prompt)
    canonical = [tokenizer.eos_token_id] + [
        tokenizer(chr(label + 31), add_special_tokens=False)["input_ids"][-1]
        for label in range(1, 96)
    ]
    canonical_t = torch.tensor(canonical, dtype=torch.long, device=model.device)
    weights = torch.tensor(gate_weights, dtype=torch.float32, device=model.device)
    bias = torch.tensor(gate_bias, dtype=torch.float32, device=model.device)
    groups = defaultdict(list)
    for password in passwords:
        groups[len(password)].append(password)
    fused_logps, llm_logps, rf_logps = [], [], []
    started = time.time()
    completed = 0
    for length in sorted(groups):
        group = groups[length]
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            b = len(chunk)
            response_ids = torch.tensor(
                [
                    [tokenizer(c, add_special_tokens=False)["input_ids"][-1] for c in pw]
                    for pw in chunk
                ],
                dtype=torch.long,
                device=model.device,
            )
            input_ids = torch.cat(
                [prompt.reshape(1, -1).expand(b, -1), response_ids], dim=1
            )
            logits = model(input_ids=input_ids, use_cache=False).logits
            canonical_logits = logits[
                :, prompt_length - 1 : prompt_length + length, :
            ].index_select(2, canonical_t).float()
            p_llm = torch.softmax(canonical_logits, dim=-1)
            rf_features = np.asarray(
                [
                    [R.prefix_features(pw, position) for position in range(length + 1)]
                    for pw in chunk
                ],
                dtype=np.int8,
            )
            flat_rf = rf_features.reshape(-1, R.FEATURE_DIM)
            p_rf = torch.from_numpy(R.smooth_proba(clf, flat_rf, delta=1e-3)).to(
                device=model.device, dtype=torch.float32
            ).reshape(b, length + 1, 96)
            positions = torch.arange(length + 1, device=model.device, dtype=torch.float32)
            pos_feature = (positions / 32.0).reshape(1, -1).expand(b, -1)
            segment_offsets = torch.tensor(
                [
                    [R.prefix_seg_offset(pw, position) / 32.0 for position in range(length + 1)]
                    for pw in chunk
                ],
                dtype=torch.float32,
                device=model.device,
            )
            p_llm_safe = p_llm.clamp_min(1e-12)
            p_rf_safe = p_rf.clamp_min(1e-12)
            log_max_llm = p_llm_safe.max(dim=-1).values.log()
            log_max_rf = p_rf_safe.max(dim=-1).values.log()
            entropy_llm = -(p_llm_safe * p_llm_safe.log()).sum(dim=-1) / math.log(96)
            entropy_rf = -(p_rf_safe * p_rf_safe.log()).sum(dim=-1) / math.log(96)
            tv = 0.5 * (p_llm_safe - p_rf_safe).abs().sum(dim=-1)
            agreement = (p_llm_safe.argmax(-1) == p_rf_safe.argmax(-1)).float()
            features = torch.stack(
                [
                    pos_feature,
                    segment_offsets,
                    log_max_llm,
                    log_max_rf,
                    entropy_llm,
                    entropy_rf,
                    tv,
                    agreement,
                ],
                dim=-1,
            )
            if gate_model is None:
                gate = torch.sigmoid(features @ weights + bias)
            else:
                normalized = (features - gate_model["mean"]) / gate_model["std"]
                gate = gate_model["model"](normalized)
            mixed = (gate[..., None] * p_llm_safe + (1 - gate[..., None]) * p_rf_safe)
            target_labels = torch.tensor(
                [
                    [R.label_of(character) for character in pw] + [R.END_LABEL]
                    for pw in chunk
                ],
                dtype=torch.long,
                device=model.device,
            )
            gather_idx = target_labels[..., None]
            mixed_target = mixed.gather(-1, gather_idx).squeeze(-1).clamp_min(1e-30)
            llm_target = p_llm_safe.gather(-1, gather_idx).squeeze(-1).clamp_min(1e-30)
            rf_target = p_rf_safe.gather(-1, gather_idx).squeeze(-1).clamp_min(1e-30)
            fused_logps.extend(mixed_target.log().sum(dim=1).double().cpu().tolist())
            llm_logps.extend(llm_target.log().sum(dim=1).double().cpu().tolist())
            rf_logps.extend(rf_target.log().sum(dim=1).double().cpu().tolist())
            completed += b
            if completed % 4096 < b:
                print(
                    f"scored={completed}/{len(passwords)} elapsed={time.time()-started:.1f}s",
                    flush=True,
                )
    return (
        np.asarray(fused_logps, dtype=np.float64),
        np.asarray(llm_logps, dtype=np.float64),
        np.asarray(rf_logps, dtype=np.float64),
    )
