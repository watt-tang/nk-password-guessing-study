"""Small PassLLM training helpers; reuse the original upstream tokenization.

The historical core.py was not packaged. This replacement does not claim to
reproduce its unknown byte-for-byte training tensors. It deliberately delegates
the prompt/vocabulary to the same upstream tokenizer used by evaluation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_records(path):
    with Path(path).open("r", encoding="ascii", newline="") as stream:
        for line in stream:
            if not line.endswith("\n") or line.endswith("\r\n"):
                raise ValueError("Official training file must have LF line endings")
            password = line[:-1]
            if not (1 <= len(password) <= 32 and all(32 <= ord(c) <= 126 for c in password)):
                raise ValueError("Invalid official training record")
            yield password


def _upstream_tokenize():
    upstream = Path(os.environ.get("PASSLLM_UPSTREAM", REPO / "external_assets" / "passllm_upstream"))
    if not (upstream / "src" / "utils" / "tokenize.py").is_file():
        raise RuntimeError("PASSLLM_UPSTREAM must point to the original PassLLM upstream code")
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from src.utils.tokenize import get_alpha_vocab, process_test_trawling
    return get_alpha_vocab, process_test_trawling


def character_vocab(tokenizer):
    get_alpha_vocab, _ = _upstream_tokenize()
    vocab = get_alpha_vocab(tokenizer)
    for char in map(chr, range(32, 127)):
        if char not in vocab:
            raise ValueError("Upstream character vocabulary is incomplete")
    return vocab


def encode_password(password, tokenizer, vocab):
    _, process_test_trawling = _upstream_tokenize()
    prompt = process_test_trawling(tokenizer, 1)["input_ids_no_response"]
    prompt_ids = prompt.tolist() if hasattr(prompt, "tolist") else list(prompt)
    response = [vocab[c] for c in password] + [tokenizer.eos_token_id]
    input_ids = prompt_ids + response
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + response}


def pad_batch(features, pad_token):
    length = max(len(row["input_ids"]) for row in features)
    result = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in features:
        n = length - len(row["input_ids"])
        result["input_ids"].append(row["input_ids"] + [pad_token] * n)
        result["attention_mask"].append(row["attention_mask"] + [0] * n)
        result["labels"].append(row["labels"] + [-100] * n)
    return result


def checked_resume(output, value):
    output = Path(output)
    if value == "never":
        return None
    if value == "auto":
        checkpoints = [p for p in output.glob("checkpoint-*") if p.is_dir()]
        return str(max(checkpoints, key=lambda p: int(p.name.split("-")[-1]))) if checkpoints else None
    selected = Path(value).resolve()
    if not selected.is_relative_to(output.resolve()) or not selected.is_dir():
        raise ValueError("Resume checkpoint must be inside output directory")
    return str(selected)
