"""Command-line entry point; no test data is read during training/generation."""
from pathlib import Path
import argparse
import json
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if len(sys.argv) > 1 and sys.argv[1] == "upstream-trainer":
    sys.path.insert(0, str(HERE / "vendor/pcfg_cracker"))
    sys.argv = [str(HERE / "vendor/pcfg_cracker/trainer.py"), *sys.argv[2:]]
    runpy.run_path(sys.argv[0], run_name="__main__")
else:
    import model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "generate"))
    parser.add_argument("--source", choices=("rockyou", "000webhost"), required=True)
    parser.add_argument("--method", choices=model.METHODS, default=model.METHODS[2])
    parser.add_argument("--limit", type=int, default=100_000_000)
    parser.add_argument("--runtime")
    args = parser.parse_args()
    if args.action == "train":
        result = model.train_position(args.source)
        print(json.dumps({key: result[key] for key in ("training_source", "training_records", "training_seconds", "peak_memory_bytes", "exact_baseline_structure_and_numeric_probabilities_match")}), flush=True)
    else:
        if not 1 <= args.limit <= 100_000_000 or not args.runtime:
            parser.error("generate requires --runtime and a limit in 1..100M")
        model.generate(args.source, args.method, args.limit, args.runtime)
