"""Estimate eight-scenario ranks from 100k direct gated-fusion samples."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_paths import (
    rf_model_path,
    test_path,
    ADAPTERS,
    RF_ROOT,
    RUNS,
    TEST_ROOT,
    configure_rfguess_imports,
    portable_path,
)
from evaluate_gated_fusion_mc import score_fused_logps
from e_value_guard import load_mlp_gate
from evaluate_7b_top3 import load_model

configure_rfguess_imports()
import rfguess as R


TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")
BUDGETS = (1_000_000, 10_000_000, 100_000_000)
SCENARIO = {
    ("rockyou", "rockyou"): 1,
    ("rockyou", "000webhost"): 2,
    ("rockyou", "taobao"): 3,
    ("rockyou", "libero"): 4,
    ("000webhost", "rockyou"): 5,
    ("000webhost", "000webhost"): 6,
    ("000webhost", "taobao"): 7,
    ("000webhost", "libero"): 8,
}


def load_sample_logprobs(path: Path, expected_count: int = 100_000) -> np.ndarray:
    values = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            values.append(float(json.loads(line)["log_probability"]))
    if len(values) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} direct fusion samples, found {len(values)}"
        )
    return np.asarray(values, dtype=np.float64)


def estimate_from_target_samples(sample_logp, target_logp):
    """Standard MC rank estimator: G(t)=1/M sum I[P(x)>t]/P(x)."""
    sorted_logp = np.sort(sample_logp)[::-1]
    log_inverse = -sorted_logp
    shift = float(log_inverse.max())
    weights = np.exp(log_inverse - shift)
    cumulative = np.cumsum(weights)
    cutoff = np.searchsorted(-sorted_logp, -target_logp, side="left")
    log_guess = np.full(len(target_logp), -np.inf)
    nonzero = cutoff > 0
    log_guess[nonzero] = (
        np.log(cumulative[cutoff[nonzero] - 1]) + shift - math.log(len(sorted_logp))
    )
    diagnostics = {
        "samples": len(sorted_logp),
        "log_inverse_max": shift,
        "effective_sample_size": float(
            weights.sum() ** 2 / np.square(weights).sum()
        ),
        "max_weight_fraction": float(weights.max() / weights.sum()),
    }
    return log_guess, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("rockyou", "000webhost"), required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gate-model", type=Path, required=True)
    parser.add_argument("--sample-stream", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-sample-count", type=int, default=100_000)
    args = parser.parse_args()
    gate = json.loads((RUNS / f"gated_fusion_{args.source}.json").read_text(encoding="utf-8"))
    if "length/32" in gate["gate_features"]:
        raise RuntimeError("Refuse leaky gate")
    stream = args.sample_stream or RUNS / f"gated_fusion_{args.source}_actual100k.jsonl.gz"
    sample_logp = load_sample_logprobs(stream, args.expected_sample_count)
    model, tokenizer = load_model(
        {"step": "gated-direct-mc", "loss": None, "path": ADAPTERS[args.source]}
    )
    clf, meta_clf = R.load_model(rf_model_path(args.source))
    gate_model = load_mlp_gate(args.gate_model, model.device) if args.gate_model else None
    rows = []
    for test_source in TEST_SOURCES:
        tests = (test_path(test_source)).read_text(
            encoding="ascii"
        ).splitlines()
        target_logp, _, _ = score_fused_logps(
            model,
            tokenizer,
            clf,
            gate["weights"],
            gate["bias"],
            tests,
            args.batch_size,
            gate_model=gate_model,
        )
        log_guess, diagnostics = estimate_from_target_samples(sample_logp, target_logp)
        budgets = {}
        for budget in BUDGETS:
            hits = int((log_guess <= math.log(budget)).sum())
            budgets[str(budget)] = {
                "hits": hits,
                "test_total": len(tests),
                "accuracy": hits / len(tests),
            }
        rows.append(
            {
                "train_source": args.source,
                "test_source": test_source,
                "scenario": SCENARIO[(args.source, test_source)],
                "budgets": budgets,
                "diagnostics": diagnostics,
            }
        )
        print(args.source, test_source, budgets, diagnostics, flush=True)
    report = {
        "method": "Monte Carlo rank estimation from direct samples of leak-free gated fusion distribution",
        "train_source": args.source,
        "sample_stream": portable_path(stream),
        "sample_count": len(sample_logp),
        "scenarios": rows,
        "gate": portable_path(RUNS / f"gated_fusion_{args.source}.json"),
        "rf_meta": meta_clf,
        "gate_model": portable_path(args.gate_model) if args.gate_model else None,
    }
    output = args.output or RUNS / f"gated_fusion_{args.source}_direct_mc8.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
