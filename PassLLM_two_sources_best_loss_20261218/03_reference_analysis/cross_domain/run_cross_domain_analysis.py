"""Frozen-model cross-domain distribution and calibration analysis."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

EVAL_ROOT = Path(r"D:\杨思远\polyguess_eval")
PASS_ROOT = Path(
    r"D:\杨思远\PassLLM_7B_QLoRA_16GB_20261210\PassLLM_7B_QLoRA_16GB"
)
sys.path.insert(0, str(EVAL_ROOT))

from evaluate_7b_top3 import UPSTREAM, load_model


OUT = Path(r"D:\杨思远\cross_domain_analysis")
TEST_ROOT = PASS_ROOT / "data/test"
FORMAL = EVAL_ROOT / "runs/mistral_final_corrected_guess_rates.json"
SOURCES = ("rockyou", "000webhost", "taobao", "libero")
BINS = np.linspace(0.0, 1.0, 21)


def char_class(char):
    if "0" <= char <= "9":
        return 0
    if "a" <= char <= "z":
        return 1
    if "A" <= char <= "Z":
        return 2
    return 3


def distribution_features(passwords):
    rows = []
    for password in passwords:
        classes = np.array([char_class(char) for char in password])
        length = len(password)
        fractions = [np.mean(classes == value) for value in range(4)]
        transitions = (
            np.mean(classes[1:] != classes[:-1]) if length > 1 else 0.0
        )
        diversity = len(set(password)) / length
        rows.append(
            [
                length,
                *fractions,
                transitions,
                diversity,
                float(classes[0] == 0),
                float(classes[-1] == 0),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def wilson(hits, count, z=1.959963984540054):
    rate = hits / count
    denominator = 1 + z * z / count
    center = (rate + z * z / (2 * count)) / denominator
    half = (
        z
        * math_sqrt(rate * (1 - rate) / count + z * z / (4 * count * count))
        / denominator
    )
    return center - half, center + half


def math_sqrt(value):
    return float(np.sqrt(value))


@torch.no_grad()
def calibration_histograms(model, tokenizer, prompt_ids, vocab, passwords, batch_size=128):
    device = model.device
    char_keys = [key for key in vocab if key != tokenizer.eos_token]
    model_ids = [vocab[key] for key in char_keys] + [tokenizer.eos_token_id]
    position = {token_id: index for index, token_id in enumerate(model_ids)}
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    prompt_length = prompt.shape[0]
    grouped = {}
    for password in passwords:
        grouped.setdefault(len(password), []).append(password)
    confidence_sum = np.zeros(len(BINS) - 1)
    correct_sum = np.zeros(len(BINS) - 1)
    count_sum = np.zeros(len(BINS) - 1)
    brier_sum = 0.0
    token_count = 0
    correct_count = 0
    started = time.time()
    for length in sorted(grouped):
        group = grouped[length]
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            response = torch.tensor(
                [[vocab[char] for char in password] for password in chunk],
                dtype=torch.long,
                device=device,
            )
            eos = torch.full(
                (len(chunk), 1), tokenizer.eos_token_id, dtype=torch.long, device=device
            )
            response = torch.cat([response, eos], dim=1)
            input_ids = torch.cat(
                [prompt.reshape(1, -1).expand(len(chunk), -1), response], dim=1
            )
            logits = model(input_ids=input_ids, use_cache=False).logits
            selected = logits[
                :, prompt_length - 1 : prompt_length + length, model_ids
            ].float()
            probabilities = torch.softmax(selected, dim=-1)
            targets = torch.tensor(
                [[position[value] for value in row] for row in response.tolist()],
                dtype=torch.long,
                device=device,
            )
            confidence, prediction = probabilities.max(dim=-1)
            correct = prediction.eq(targets)
            confidence_np = confidence.cpu().numpy().reshape(-1)
            correct_np = correct.cpu().numpy().reshape(-1).astype(np.float64)
            indices = np.clip(
                np.digitize(confidence_np, BINS, right=False) - 1,
                0,
                len(BINS) - 2,
            )
            confidence_sum += np.bincount(
                indices, weights=confidence_np, minlength=len(BINS) - 1
            )
            correct_sum += np.bincount(
                indices, weights=correct_np, minlength=len(BINS) - 1
            )
            count_sum += np.bincount(indices, minlength=len(BINS) - 1)
            brier_sum += float(np.sum((confidence_np - correct_np) ** 2))
            token_count += len(confidence_np)
            correct_count += int(correct_np.sum())
    accuracy_by_bin = np.divide(
        correct_sum,
        count_sum,
        out=np.zeros_like(correct_sum),
        where=count_sum > 0,
    )
    confidence_by_bin = np.divide(
        confidence_sum,
        count_sum,
        out=np.zeros_like(confidence_sum),
        where=count_sum > 0,
    )
    ece = float(
        np.sum(
            np.abs(accuracy_by_bin - confidence_by_bin)
            * count_sum
            / max(1, token_count)
        )
    )
    return {
        "token_count": token_count,
        "top1_accuracy": correct_count / token_count,
        "ece": ece,
        "brier": brier_sum / token_count,
        "bin_counts": count_sum.tolist(),
        "bin_confidences": confidence_by_bin.tolist(),
        "bin_accuracies": accuracy_by_bin.tolist(),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(UPSTREAM))
    from src.utils.tokenize import get_alpha_vocab, process_test_trawling

    model, tokenizer = load_model(
        {
            "step": "2930-frozen",
            "loss": None,
            "path": PASS_ROOT / "runs/rockyou_mb8/final",
        }
    )
    vocab = get_alpha_vocab(tokenizer)
    prompt_ids = process_test_trawling(tokenizer, 1)["input_ids_no_response"]
    formal = json.loads(FORMAL.read_text(encoding="utf-8"))
    formal_sources = formal["checkpoints"][0]["sources"]
    data = {}
    features = {}
    for source in SOURCES:
        passwords = (TEST_ROOT / f"{source}.txt").read_text(
            encoding="ascii"
        ).splitlines()
        features[source] = distribution_features(passwords)
        print(f"{source}: computing token calibration", flush=True)
        calibration = calibration_histograms(
            model, tokenizer, prompt_ids, vocab, passwords
        )
        hits = formal_sources[source]["hits_10m"]
        count = 100_000
        low, high = wilson(hits, count)
        data[source] = {
            "records": count,
            "mean_length": float(features[source][:, 0].mean()),
            "accuracy_10m": hits / count,
            "ci95_low": low,
            "ci95_high": high,
            "calibration": calibration,
        }
        print(
            f"{source}: ECE={calibration['ece']:.4f} "
            f"top1={calibration['top1_accuracy']:.4f}",
            flush=True,
        )

    feature_names = [
        "length",
        "digit_fraction",
        "lower_fraction",
        "upper_fraction",
        "special_fraction",
        "class_transition_rate",
        "character_diversity",
        "starts_digit",
        "ends_digit",
    ]
    pooled = np.concatenate([features[source] for source in SOURCES], axis=0)
    mean = pooled.mean(axis=0)
    scale = pooled.std(axis=0)
    scale[scale == 0] = 1
    standardized = {
        source: (features[source].mean(axis=0) - mean) / scale
        for source in SOURCES
    }
    distances = np.zeros((len(SOURCES), len(SOURCES)))
    for i, left in enumerate(SOURCES):
        for j, right in enumerate(SOURCES):
            distances[i, j] = np.sqrt(
                np.mean((standardized[left] - standardized[right]) ** 2)
            )
    max_source = max(SOURCES, key=lambda source: data[source]["accuracy_10m"])
    min_source = min(SOURCES, key=lambda source: data[source]["accuracy_10m"])
    gap = data[max_source]["accuracy_10m"] - data[min_source]["accuracy_10m"]
    rng = np.random.default_rng(20261215)
    draws = np.stack(
        [
            rng.binomial(100_000, data[source]["accuracy_10m"], size=200_000)
            / 100_000
            for source in SOURCES
        ],
        axis=1,
    )
    bootstrap_gap = draws.max(axis=1) - draws.min(axis=1)
    report = {
        "model": "Mistral-7B RockYou QLoRA step 2930 frozen",
        "sources": data,
        "feature_names": feature_names,
        "standardized_feature_means": {
            source: standardized[source].tolist() for source in SOURCES
        },
        "rms_standardized_mean_difference": {
            "sources": list(SOURCES),
            "matrix": distances.tolist(),
        },
        "generalization_gap_10m": {
            "highest": max_source,
            "lowest": min_source,
            "gap": gap,
            "independent_binomial_bootstrap_ci95": [
                float(np.quantile(bootstrap_gap, 0.025)),
                float(np.quantile(bootstrap_gap, 0.975)),
            ],
        },
        "notes": {
            "calibration_unit": "next character or EOS under the 95-character restricted distribution",
            "confidence": "maximum predicted probability",
            "correctness": "whether top-1 prediction equals the observed character or EOS",
            "coverage_ci": "Wilson 95% interval for each source independently",
        },
    }
    (OUT / "cross_domain_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT / 'cross_domain_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
