"""Persist the official open-vocabulary Markov-PCFG model for FusionEqual4.

This reuses the member-C implementation without changing its default
benchmark entry point or its archived results.  Model files and metadata go
to the git-ignored ``artifacts/`` directory of this experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.models.markov_pcfg.open_vocab import (  # noqa: E402
    build_stats,
    build_structure_vocabulary,
    build_terminal_vocabulary,
    describe_open_model,
    write_open_candidate_model,
)
from src.models.markov_pcfg.real_model import read_records  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("rockyou", "000webhost"), required=True)
    parser.add_argument("--terminal-beam-width", type=int, default=5000)
    parser.add_argument("--structure-width", type=int, default=100_000)
    args = parser.parse_args()

    training_path = ROOT / "data" / "processed" / "train" / f"{args.source}_train.txt"
    validation_path = (
        ROOT / "results" / "markov_pcfg" / f"open_vocab_validation_{args.source}.json"
    )
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    selected = validation["selected"]

    output_dir = HERE / "artifacts" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{args.source}_open_vocab.mpc"
    metadata_path = output_dir / f"{args.source}_open_vocab.json"

    started = time.perf_counter()
    records = read_records(training_path)
    if len(records) != 1_000_000:
        raise SystemExit("expected 1,000,000 training records")
    stats = build_stats(records)
    structure_logs, grammar = build_structure_vocabulary(
        stats, args.structure_width, selected["structure_grammar_mass"]
    )
    terminal_logs = build_terminal_vocabulary(
        stats,
        selected["order"],
        selected["terminal_markov_mass"],
        selected["forward_weight"],
        args.terminal_beam_width,
    )
    write_open_candidate_model(model_path, terminal_logs, structure_logs)
    metadata = {
        "scope": "FusionEqual4 base model: official open-vocabulary Markov-PCFG",
        "training_source": args.source,
        "training_sha256": sha256(training_path),
        "selected_parameters": selected,
        "terminal_beam_width": args.terminal_beam_width,
        "structure_width": args.structure_width,
        "model": describe_open_model(
            stats,
            terminal_logs,
            structure_logs,
            selected,
            args.terminal_beam_width,
            args.structure_width,
        ),
        "model_file": model_path.name,
        "model_sha256": sha256(model_path),
        "model_bytes": model_path.stat().st_size,
        "build_seconds": time.perf_counter() - started,
        "implementation_sha256": sha256(Path(__file__)),
        "python": sys.version,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "source": args.source,
        "model_bytes": metadata["model_bytes"],
        "build_seconds": round(metadata["build_seconds"], 1),
        "model_sha256": metadata["model_sha256"],
    }), flush=True)


if __name__ == "__main__":
    main()
