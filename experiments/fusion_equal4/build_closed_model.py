"""Persist the member-C closed-vocabulary Markov-PCFG baseline as a stream.

This is an additional diversity component for FusionEqual4.  It reuses the
exact implementation and selected parameters of the archived closed-vocabulary
benchmark, but writes the model to this experiment's artifacts directory.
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

from src.models.markov_pcfg.real_model import (  # noqa: E402
    build_component_logs,
    build_ngram_counts,
    build_stats,
    fuse_component_logs,
    read_records,
    write_candidate_model,
)


def _selected(source: str) -> tuple[int, float]:
    archived = json.loads(
        (ROOT / "results" / "markov_pcfg" / "real_benchmark.json").read_text(encoding="utf-8")
    )
    validation = archived["training"][source]["validation"]
    return int(validation["selected_order"]), float(validation["selected_markov_weight"])


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("rockyou", "000webhost"), required=True)
    args = parser.parse_args()
    source = args.source
    training = ROOT / "data" / "processed" / "train" / f"{source}_train.txt"
    order, weight = _selected(source)
    started = time.perf_counter()
    records = read_records(training)
    stats = build_stats(records)
    ngram_counts, ngram_totals = build_ngram_counts(stats["segment_counts"])
    components = build_component_logs(stats, order, ngram_counts, ngram_totals, beam_width=0)
    terminal_logs = fuse_component_logs(components, weight)
    output_dir = HERE / "artifacts" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{source}_closed_vocab.mpc"
    write_candidate_model(model_path, stats, terminal_logs)
    metadata = {
        "scope": "FusionEqual4 diversity stream: archived member-C closed-vocabulary baseline",
        "training_source": source,
        "training_sha256": sha256(training),
        "selected_order": order,
        "selected_markov_weight": weight,
        "model_file": model_path.name,
        "model_sha256": sha256(model_path),
        "model_bytes": model_path.stat().st_size,
        "build_seconds": time.perf_counter() - started,
        "implementation_sha256": sha256(Path(__file__)),
        "python": sys.version,
    }
    (output_dir / f"{source}_closed_vocab.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"source": source, "seconds": round(metadata["build_seconds"], 1),
                      "model_bytes": metadata["model_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
