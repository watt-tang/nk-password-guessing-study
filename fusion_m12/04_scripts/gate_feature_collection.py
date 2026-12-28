"""Train a prefix-level gate that organically mixes PassLLM and RFGuess distributions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_paths import (
    rf_model_path,
    test_path,
    ADAPTERS,
    DEV_ROOT,
    RF_ROOT,
    RUNS,
    UPSTREAM,
    configure_rfguess_imports,
)
from evaluate_7b_top3 import load_model
import search_compat


configure_rfguess_imports()
import rfguess as R


def feature_rows(p_llm: np.ndarray, p_rf: np.ndarray, position: int, length: int, password: str):
    eps = 1e-12
    pl = np.clip(p_llm.astype(np.float64), eps, 1.0)
    pr = np.clip(p_rf.astype(np.float64), eps, 1.0)
    entropy_l = float(-(pl * np.log(pl)).sum() / np.log(96))
    entropy_r = float(-(pr * np.log(pr)).sum() / np.log(96))
    l1 = float(0.5 * np.abs(pl - pr).sum())
    agree = float(np.argmax(pl) == np.argmax(pr))
    return np.asarray(
        [
            position / 32.0,
            R.prefix_seg_offset(password, position) / 32.0,
            float(np.log(pl.max())),
            float(np.log(pr.max())),
            entropy_l,
            entropy_r,
            l1,
            agree,
        ],
        dtype=np.float32,
    )


@torch.no_grad()
def collect_rows_grouped(model, tokenizer, clf, passwords, batch_size=64):
    search_compat.install(UPSTREAM)
    from src.utils.tokenize import process_test_trawling
    prompt = process_test_trawling(tokenizer, 1)["input_ids_no_response"]
    prompt = prompt.to(model.device)
    prompt_length = len(prompt)
    canonical_ids = [tokenizer.eos_token_id] + [
        tokenizer(chr(label + 31), add_special_tokens=False)["input_ids"][-1]
        for label in range(1, 96)
    ]
    canonical_ids_t = torch.tensor(canonical_ids, dtype=torch.long)
    device = model.device
    groups = {}
    for password in passwords:
        groups.setdefault(len(password), []).append(password)
    features, targets, target_llm, target_rf, password_ids = [], [], [], [], []
    password_offset = 0
    completed = 0
    started = time.time()
    for length in sorted(groups):
        group = groups[length]
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            response = torch.tensor(
                [
                    [tokenizer(c, add_special_tokens=False)["input_ids"][-1] for c in password]
                    for password in chunk
                ],
                dtype=torch.long,
                device=device,
            )
            input_ids = torch.cat(
                [prompt.reshape(1, -1).expand(len(chunk), -1), response], dim=1
            )
            logits = model(input_ids=input_ids, use_cache=False).logits[
                :, prompt_length - 1 : prompt_length + length, :
            ]
            canonical_logits = logits.index_select(
                2, canonical_ids_t.to(device)
            ).float()
            p_llm_batch = torch.softmax(canonical_logits, dim=-1).cpu().numpy()
            for row, password in enumerate(chunk):
                rf_features = np.asarray(
                    [R.prefix_features(password, i) for i in range(length + 1)],
                    dtype=np.int8,
                )
                p_rf = R.smooth_proba(clf, rf_features, delta=1e-3)
                labels = [R.label_of(c) for c in password] + [R.END_LABEL]
                for position, label in enumerate(labels):
                    p_llm = p_llm_batch[row, position]
                    p_rf_row = p_rf[position]
                    features.append(feature_rows(p_llm, p_rf_row, position, length, password))
                    targets.append(label)
                    target_llm.append(float(p_llm[label]))
                    target_rf.append(float(p_rf_row[label]))
                    password_ids.append(password_offset)
                password_offset += 1
            completed += len(chunk)
            if completed % 2048 < len(chunk) or completed == len(passwords):
                print(
                    f"collected={completed}/{len(passwords)} elapsed={time.time()-started:.1f}s",
                    flush=True,
                )
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(targets, dtype=np.int64),
        np.asarray(target_llm, dtype=np.float32),
        np.asarray(target_rf, dtype=np.float32),
        np.asarray(password_ids, dtype=np.int64),
    )
