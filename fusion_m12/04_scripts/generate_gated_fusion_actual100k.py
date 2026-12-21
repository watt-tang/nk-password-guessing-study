"""Jointly sample an actual candidate stream from the gated PassLLM/RF mixture."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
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
    portable_path,
)
from evaluate_7b_top3 import load_model
from e_value_guard import apply_gate, gate_feature_tensor, load_mlp_gate
import search_compat


configure_rfguess_imports()
import rfguess as R


def sample_batch_fused(
    model,
    tokenizer,
    clf,
    gate_weights,
    gate_bias,
    prompt_ids,
    canonical_ids,
    batch_size,
    generator,
    gate_model=None,
):
    device = model.device
    canonical_tensor = torch.tensor(canonical_ids, dtype=torch.long, device=device)
    prompt = prompt_ids.reshape(1, -1).to(device).expand(batch_size, -1)
    outputs = model(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        use_cache=True,
    )
    cache = outputs.past_key_values
    logits = outputs.logits[:, -1, :].index_select(1, canonical_tensor)
    p_llm = torch.softmax(logits.float(), dim=-1)
    prefixes = ["" for _ in range(batch_size)]
    cumulative = torch.zeros(batch_size, dtype=torch.float64, device=device)
    active = torch.arange(batch_size, device=device)
    emitted: list[tuple[str, float]] = []
    weights = torch.tensor(gate_weights, dtype=torch.float32, device=device)
    bias = torch.tensor(gate_bias, dtype=torch.float32, device=device)
    step = 0
    while len(active) and step <= 32:
        rf_rows = np.asarray(
            [R.prefix_features(prefix, len(prefix)) for prefix in prefixes],
            dtype=np.int8,
        )
        p_rf_np = R.smooth_proba(clf, rf_rows, delta=1e-3)
        p_rf = torch.from_numpy(p_rf_np).to(device=device, dtype=torch.float32)
        features = gate_feature_tensor(p_llm, p_rf, prefixes, weights.device)
        gate = apply_gate(
            features,
            gate=gate_model,
            weights=None if gate_model is not None else weights,
            bias=None if gate_model is not None else bias,
        )
        mixed = (gate[:, None] * p_llm + (1 - gate[:, None]) * p_rf).clamp_min(1e-30)
        choices = torch.multinomial(mixed, 1, generator=generator).squeeze(-1)
        chosen_logp = torch.log(mixed.gather(1, choices[:, None]).squeeze(-1))
        cumulative += chosen_logp.double()
        is_eos = choices == 0
        valid_finish = is_eos & (step >= 1)
        if valid_finish.any():
            for row in torch.where(valid_finish)[0].tolist():
                emitted.append((prefixes[row], float(cumulative[row].item())))
        keep = (~is_eos) & (step < 32)
        if not keep.any():
            break
        keep_indices = torch.where(keep)[0]
        choice_keep = choices[keep_indices]
        prefix_keep = [
            prefixes[row] + chr(int(choice) + 31)
            for row, choice in zip(keep_indices.tolist(), choice_keep.tolist())
        ]
        cumulative = cumulative[keep_indices]
        cache.batch_select_indices(keep_indices)
        next_tokens = canonical_tensor[choice_keep].reshape(-1, 1)
        next_mask = torch.ones(
            (len(prefix_keep), prompt.shape[1] + step + 1),
            dtype=torch.long,
            device=device,
        )
        outputs = model(
            input_ids=next_tokens,
            attention_mask=next_mask,
            past_key_values=cache,
            use_cache=True,
        )
        cache = outputs.past_key_values
        logits = outputs.logits[:, -1, :].index_select(1, canonical_tensor)
        p_llm = torch.softmax(logits.float(), dim=-1)
        prefixes = prefix_keep
        active = keep_indices
        step += 1
    return emitted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("rockyou", "000webhost"), required=True)
    parser.add_argument("--output-prefix", required=True, type=Path)
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=50001)
    parser.add_argument("--gate-model", type=Path, required=True)
    args = parser.parse_args()
    if args.output_prefix.exists() or args.output_prefix.with_suffix(".json").exists():
        raise RuntimeError("Output already exists")
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    gate_path = RUNS / f"gated_fusion_{args.source}.json"
    gate_report = json.loads(gate_path.read_text(encoding="utf-8"))
    if "length/32" in gate_report["gate_features"]:
        raise RuntimeError("Refusing to sample from leaky gate report")
    gate_weights = gate_report["weights"]
    gate_bias = gate_report["bias"]
    if len(gate_weights) != 8:
        raise RuntimeError("Expected corrected 8-feature gate")
    gate_model = None
    if args.gate_model:
        gate_model = load_mlp_gate(args.gate_model, torch.device("cuda"))
    search_compat.install(UPSTREAM)
    from src.utils.tokenize import process_test_trawling

    model, tokenizer = load_model(
        {"step": "gated-fusion", "loss": None, "path": ADAPTERS[args.source]}
    )
    clf, meta = R.load_model(rf_model_path(args.source))
    prompt_ids = process_test_trawling(tokenizer, 1)["input_ids_no_response"]
    canonical_ids = [tokenizer.eos_token_id] + [
        tokenizer(chr(label + 31), add_special_tokens=False)["input_ids"][-1]
        for label in range(1, 96)
    ]
    generator = torch.Generator(device=model.device).manual_seed(args.seed)
    generated: list[tuple[str, float]] = []
    started = time.time()
    while len(generated) < args.sample_size:
        count = min(args.batch_size, args.sample_size - len(generated))
        emitted = sample_batch_fused(
            model,
            tokenizer,
            clf,
            gate_weights,
            gate_bias,
            prompt_ids,
            canonical_ids,
            count,
            generator,
            gate_model=gate_model,
        )
        generated.extend(emitted)
        elapsed = time.time() - started
        print(
            f"generated={len(generated)}/{args.sample_size} "
            f"speed={len(generated)/elapsed:.1f}/s",
            flush=True,
        )
    rows = generated[: args.sample_size]
    rows.sort(key=lambda row: (-row[1], row[0]))
    stream_path = args.output_prefix.with_suffix(".jsonl.gz")
    with gzip.open(stream_path, "wt", encoding="utf-8", newline="\n") as handle:
        for attempt, (password, log_probability) in enumerate(rows, 1):
            handle.write(
                json.dumps(
                    {
                        "attempt": attempt,
                        "password": password,
                        "log_probability": log_probability,
                        "probability": math.exp(log_probability),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    digest = hashlib.sha256(stream_path.read_bytes()).hexdigest()
    # The packaged M12 development set is outside the official course split.
    # Do not read it in the final-submission entry; sampling itself is unchanged.
    checkpoints = {}
    elapsed = time.time() - started
    report = {
        "method": "organic prefix-gated joint sampling from PassLLM and RFGuess",
        "evaluation_scope": "not_run; official test is scored only by direct_mc",
        "source": args.source,
        "gate": portable_path(gate_path),
        "sample_size": args.sample_size,
        "sample_seed": args.seed,
        "stream_path": portable_path(stream_path),
        "stream_sha256": digest,
        "evaluation_records": 0,
        "checkpoints": checkpoints,
        "unique_strings": len(set(password for password, _ in rows)),
        "duplicate_rate": 1 - len(set(password for password, _ in rows)) / len(rows),
        "generation_seconds": elapsed,
        "candidates_per_second": len(rows) / elapsed,
        "rf_meta": meta,
        "gate_model": portable_path(args.gate_model) if args.gate_model else None,
    }
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
