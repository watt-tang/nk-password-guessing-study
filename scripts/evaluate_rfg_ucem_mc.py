"""Fast MC directionality evaluation for materialized RFG-UCEM sequences."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.rfg_ucem.mc import evaluate_mc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/rfg_ucem")
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261106, 20261107, 20261108])
    parser.add_argument("--include-ablations", action="store_true")
    args = parser.parse_args()
    try:
        result = evaluate_mc(data_dir=args.data_dir, output_dir=args.output_dir, sample_size=args.sample_size, seeds=tuple(args.seeds), include_ablations=args.include_ablations)
    except FileNotFoundError as exc:
        print(json.dumps({"method": "MC_estimate", "status": "waiting_for_materialized_sequences", "missing": str(exc).splitlines()[1:]}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
