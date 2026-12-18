"""Score one shared PolyGuess candidate sequence against four test sets."""

from __future__ import annotations

import bisect
import json
import math
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ROOT = Path(r"D:\杨思远\PolyGuess_基础模型与LoRA_20261210\PolyGuess\models")
UPSTREAM = Path(
    r"D:\杨思远\PassLLM_7B_QLoRA_16GB_20261210\PassLLM_7B_QLoRA_16GB\upstream"
)
TEST_ROOT = Path(
    r"D:\杨思远\PassLLM_7B_QLoRA_16GB_20261210\PassLLM_7B_QLoRA_16GB\data\test"
)
CANDIDATES = Path(
    r"D:\杨思远\polyguess_eval\runs\polyguess_top1m_correct.tsv"
)
OUTPUT = Path(r"D:\杨思远\polyguess_eval\runs\polyguess_metrics_correct.json")
SOURCES = ("rockyou", "000webhost", "taobao", "libero")
DIRECT_LIMIT = 1_000_000
EXTRAPOLATED_LIMIT = 100_000_000


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT / "base", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT / "base",
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(
        model, MODEL_ROOT / "lora", local_files_only=True
    ).merge_and_unload()
    model.eval()
    return model, tokenizer


def load_candidates():
    passwords = []
    probabilities = []
    first_attempt = {}
    with CANDIDATES.open(encoding="utf-8") as handle:
        for attempt, line in enumerate(handle, 1):
            password, probability = line.rstrip("\n").rsplit("\t", 1)
            passwords.append(password)
            probabilities.append(float(probability))
            first_attempt.setdefault(password, attempt)
    return passwords, probabilities, first_attempt


@torch.no_grad()
def password_probabilities(model, tokenizer, prompt_ids, vocab, passwords, batch_size=512):
    device = model.device
    eos_id = tokenizer.eos_token_id
    char_keys = [key for key in vocab if key != tokenizer.eos_token]
    model_ids = [vocab[key] for key in char_keys] + [eos_id]
    id_to_position = {token_id: index for index, token_id in enumerate(model_ids)}
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    prompt_length = prompt.shape[0]
    groups = {}
    for password in passwords:
        groups.setdefault(len(password), []).append(password)

    result = {}
    started = time.time()
    completed = 0
    for length in sorted(groups):
        group = groups[length]
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            response = torch.tensor(
                [[vocab[char] for char in password] for password in chunk],
                dtype=torch.long,
                device=device,
            )
            eos = torch.full((len(chunk), 1), eos_id, dtype=torch.long, device=device)
            response = torch.cat([response, eos], dim=1)
            input_ids = torch.cat(
                [prompt.reshape(1, -1).expand(len(chunk), -1), response], dim=1
            )
            hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            response_hidden = hidden[
                :, prompt_length - 1 : prompt_length + length, :
            ]
            vocabulary_weights = model.lm_head.weight[model_ids]
            vocabulary_logits = response_hidden @ vocabulary_weights.T
            log_probabilities = torch.log_softmax(vocabulary_logits, dim=-1)
            target_ids = response[:, :-1]
            target_positions = torch.tensor(
                [[id_to_position[value] for value in row] for row in target_ids.tolist()],
                dtype=torch.long,
                device=device,
            )
            eos_position = torch.full(
                (len(chunk), 1), len(model_ids) - 1, dtype=torch.long, device=device
            )
            target_positions = torch.cat([target_positions, eos_position], dim=1)
            token_log_probabilities = log_probabilities.gather(
                dim=2, index=target_positions.unsqueeze(-1)
            ).squeeze(-1)
            probabilities = token_log_probabilities.sum(dim=1).exp().cpu().tolist()
            result.update(zip(chunk, probabilities))
            completed += len(chunk)
            if completed % 20_000 < len(chunk):
                elapsed = time.time() - started
                print(
                    f"[scored={completed}/{len(passwords)} elapsed={elapsed:.1f}s]",
                    flush=True,
                )
    return result


def monte_carlo_guess_numbers(sample_probabilities, target_probabilities):
    count = len(sample_probabilities)
    deltas = [1 / sample_probabilities[0] / count]
    for index in range(1, count):
        deltas.append(deltas[-1] + 1 / sample_probabilities[index] / count)
    negative = [-value for value in sample_probabilities]
    guesses = []
    for probability in target_probabilities:
        index = bisect.bisect_left(negative, -probability)
        guesses.append(0 if index == 0 else deltas[index - 1])
    return guesses


def main() -> None:
    import sys

    sys.path.insert(0, str(UPSTREAM))
    from src.utils.tokenize import get_alpha_vocab, process_test_trawling

    model, tokenizer = load_model()
    vocab = get_alpha_vocab(tokenizer)
    prompt_ids = process_test_trawling(tokenizer, 1)["input_ids_no_response"].tolist()
    candidates, sample_probabilities, first_attempt = load_candidates()
    metadata_path = CANDIDATES.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    report = {
        "model": "PolyGuess Qwen2.5-0.5B + LoRA (Naz scenario adapter)",
        "protocol": {
            "prompt_id": 1,
            "candidate_limit": DIRECT_LIMIT,
            "direct_trial_count": len(candidates),
            "estimated_trial_count": EXTRAPOLATED_LIMIT,
            "duplicates_count_as_attempts": True,
            "test_records_per_source": 100_000,
        },
        "candidate_generation": metadata,
        "sources": {},
    }

    candidate_set = set(candidates)
    for source in SOURCES:
        tests = (TEST_ROOT / f"{source}.txt").read_text(encoding="ascii").splitlines()
        direct_hits = [password for password in tests if password in candidate_set]
        print(f"{source}: scoring {len(tests)} test passwords", flush=True)
        probabilities = password_probabilities(
            model, tokenizer, prompt_ids, vocab, tests
        )
        target_probabilities = [probabilities[password] for password in tests]
        guess_numbers = monte_carlo_guess_numbers(
            sample_probabilities, target_probabilities
        )
        hit_1m_estimate = sum(value <= DIRECT_LIMIT for value in guess_numbers)
        hit_100m_estimate = sum(value <= EXTRAPOLATED_LIMIT for value in guess_numbers)
        direct_count = len(direct_hits)
        report["sources"][source] = {
            "direct_1m_hits": direct_count,
            "direct_1m_accuracy": direct_count / len(tests),
            "direct_1m_earliest_attempt": min(
                (first_attempt[password] for password in direct_hits), default=None
            ),
            "direct_1m_latest_attempt": max(
                (first_attempt[password] for password in direct_hits), default=None
            ),
            "monte_carlo_1m_hits": hit_1m_estimate,
            "monte_carlo_1m_accuracy": hit_1m_estimate / len(tests),
            "monte_carlo_100m_hits": hit_100m_estimate,
            "monte_carlo_100m_accuracy": hit_100m_estimate / len(tests),
        }
        detail_path = CANDIDATES.parent / f"polyguess_{source}_scores.tsv"
        with detail_path.open("w", encoding="utf-8", newline="\n") as handle:
            for password, probability, guess_number in zip(
                tests, target_probabilities, guess_numbers
            ):
                handle.write(f"{password}\t{probability:.12e}\t{guess_number:.6f}\n")
        print(json.dumps(report["sources"][source], ensure_ascii=False), flush=True)

    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
