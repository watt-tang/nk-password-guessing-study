"""Evaluate the three lowest-loss Mistral QLoRA checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))

import search_compat
from evaluate_polyguess import monte_carlo_guess_numbers


PASS_ROOT = Path(
    r"D:\杨思远\PassLLM_7B_QLoRA_16GB_20261210\PassLLM_7B_QLoRA_16GB"
)
BASE = PASS_ROOT / "models/Mistral-7B-v0.1"
UPSTREAM = PASS_ROOT / "upstream"
TEST_ROOT = PASS_ROOT / "data/test"
INDEX = PASS_ROOT / "runs/rockyou_mb8/best_loss/index.json"
DEFAULT_OUTPUT = Path(
    r"D:\杨思远\polyguess_eval\runs\mistral_top3_guess_rates.json"
)


def decode_checkpoint(item):
    archive = Path(item["archive"])
    if not (archive / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(archive)
    return {
        "step": int(item["step"]),
        "loss": float(item["loss"]),
        "path": archive,
    }


def load_model(checkpoint):
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(
        model, checkpoint["path"], local_files_only=True
    )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def password_probabilities(model, tokenizer, prompt_ids, vocab, passwords, batch_size=128):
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
            full_logits = model(input_ids=input_ids, use_cache=False).logits
            logits = full_logits[
                :, prompt_length - 1 : prompt_length + length, model_ids
            ].float()
            log_probabilities = torch.log_softmax(logits, dim=-1)
            target_ids = torch.cat(
                [response[:, :-1], torch.full_like(eos, eos_id)], dim=1
            )
            positions = torch.tensor(
                [[id_to_position[value] for value in row] for row in target_ids.tolist()],
                dtype=torch.long,
                device=device,
            )
            token_log_probabilities = log_probabilities.gather(
                dim=2, index=positions.unsqueeze(-1)
            ).squeeze(-1)
            probabilities = token_log_probabilities.sum(dim=1).exp().cpu().tolist()
            result.update(zip(chunk, probabilities))
            completed += len(chunk)
            if completed % 10_000 < len(chunk):
                print(
                    f"scored={completed}/{len(passwords)} "
                    f"elapsed={time.time()-started:.1f}s",
                    flush=True,
                )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--sample-batch-size", type=int, default=512)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--sources", nargs="+", default=["rockyou", "000webhost", "taobao", "libero"])
    parser.add_argument("--checkpoint-steps", nargs="+", type=int)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--adapter-label", default="final")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    search = search_compat.install(UPSTREAM)
    from src.utils.tokenize import get_alpha_vocab, process_test_trawling

    if args.adapter_path:
        checkpoint = {
            "step": args.adapter_label,
            "loss": None,
            "path": args.adapter_path.resolve(),
        }
        checkpoints = [checkpoint]
    else:
        index = json.loads(INDEX.read_text(encoding="utf-8"))
        checkpoints = [decode_checkpoint(item) for item in index["items"]]
        if args.checkpoint_steps:
            wanted = set(args.checkpoint_steps)
            checkpoints = [item for item in checkpoints if item["step"] in wanted]
        checkpoints.sort(key=lambda item: item["loss"])
    report = {
        "model": "Mistral-7B-v0.1 NF4 QLoRA",
        "method": "PassLLM Monte Carlo rank estimation",
        "sample_size": args.sample_size,
        "max_length": 30,
        "trial_counts": [1_000_000, 10_000_000, 100_000_000],
        "checkpoints": [],
    }

    for checkpoint in checkpoints:
        print(
            f"Loading checkpoint step={checkpoint['step']} loss={checkpoint['loss']}",
            flush=True,
        )
        model, tokenizer = load_model(checkpoint)
        vocab = get_alpha_vocab(tokenizer)
        prompt_ids = process_test_trawling(tokenizer, 1)["input_ids_no_response"]
        vocabulary = torch.tensor(list(vocab.values()), device=model.device)
        samples = []
        started = time.time()
        while len(samples) < args.sample_size:
            samples.extend(
                search._random_sample(
                    model,
                    prompt_ids,
                    batch_size=args.sample_batch_size,
                    max_new_tokens=30,
                    vocab=vocabulary,
                )
            )
            print(
                f"step={checkpoint['step']} samples={len(samples)} "
                f"elapsed={time.time()-started:.1f}s",
                flush=True,
            )
        sample_probabilities = sorted(
            (
                float(log_probability.exp().item())
                for _, log_probability in samples[: args.sample_size]
            ),
            reverse=True,
        )
        if any(value <= 0 for value in sample_probabilities):
            raise RuntimeError("Sample probability underflow")

        record = {
            "step": checkpoint["step"],
            "checkpoint_loss": checkpoint["loss"],
            "checkpoint_path": str(checkpoint["path"]),
            "sources": {},
        }
        for source in args.sources:
            tests = (TEST_ROOT / f"{source}.txt").read_text(
                encoding="ascii"
            ).splitlines()
            print(f"step={checkpoint['step']} source={source} scoring", flush=True)
            probabilities = password_probabilities(
                model,
                tokenizer,
                prompt_ids.tolist(),
                vocab,
                tests,
                batch_size=args.score_batch_size,
            )
            targets = [probabilities[password] for password in tests]
            guesses = monte_carlo_guess_numbers(sample_probabilities, targets)
            values = {}
            for label, limit in [
                ("1m", 1_000_000),
                ("10m", 10_000_000),
                ("100m", 100_000_000),
            ]:
                hits = sum(value <= limit for value in guesses)
                values[f"hits_{label}"] = hits
                values[f"accuracy_{label}"] = hits / len(tests)
            record["sources"][source] = values
            print(
                f"step={checkpoint['step']} source={source} "
                + json.dumps(values, ensure_ascii=False),
                flush=True,
            )
        report["checkpoints"].append(record)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
