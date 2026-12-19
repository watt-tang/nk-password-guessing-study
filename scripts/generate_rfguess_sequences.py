"""Generate exact, deduplicated RFGuess physical sequences.

The frozen RFGuess implementation supplies feature construction, class labels
and probabilities. This entry point only adds an incremental priority-queue
traversal, persistence and validation around that implementation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.rfg_ucem.adapters import load_rfguess_backend
from models.rfg_ucem.rfguess_sequence import generate_sequence, sha256_file


def resolve(value: str, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def run_source(config: dict, source: str, root: Path, args: argparse.Namespace) -> dict:
    source_config = dict(config["sources"][source])
    defaults = config.get("defaults", {})
    merged = {**defaults, **source_config}
    merged["source"] = source
    if args.max_guesses is not None:
        merged["max_guesses"] = args.max_guesses
    if args.batch_size is not None:
        merged["batch_size"] = args.batch_size
    if args.processes is not None:
        merged["processes"] = args.processes
    if args.branch is not None:
        merged["branch"] = args.branch
    if args.max_len is not None:
        merged["max_len"] = args.max_len
    model_path = resolve(merged["model_path"], root)
    output_path = resolve(merged["output_path"], root)
    checkpoint_path = resolve(merged["checkpoint_path"], root)
    metadata_path = resolve(merged.get("metadata_path", str(output_path.with_suffix(".metadata.json"))), root)
    merged["model_path"] = str(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    print(f"loading frozen RFGuess backend for {source}: {model_path}", flush=True)
    module, classifier, _meta = load_rfguess_backend(model_path, merged["code_dir"])
    return generate_sequence(module=module, classifier=classifier, model_sha256=sha256_file(model_path), config=merged, output_path=output_path, checkpoint_path=checkpoint_path, metadata_path=metadata_path, resume=not args.no_resume, force=args.force)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate real deduplicated RFGuess sequences")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rfguess_sequence/config.json")
    parser.add_argument("--source", choices=("rockyou", "000webhost", "all"), default="all")
    parser.add_argument("--max-guesses", type=int, help="override configured budget; use 10000 or 100000 for smoke")
    parser.add_argument("--batch-size", type=int, help="number of priority-queue prefixes expanded per frozen predict_proba call")
    parser.add_argument("--processes", type=int, help="RF predict_proba n_jobs; priority queue remains one exact coordinator")
    parser.add_argument("--branch", type=int)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--force", action="store_true", help="deliberately discard an existing output/checkpoint")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    sources = ("rockyou", "000webhost") if args.source == "all" else (args.source,)
    results = {}
    for source in sources:
        results[source] = run_source(config, source, ROOT, args)
        print(json.dumps(results[source], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
