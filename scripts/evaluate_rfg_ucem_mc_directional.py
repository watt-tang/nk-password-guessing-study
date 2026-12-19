"""RFGuess-proposal + expert-lookup RFG-UCEM MC evaluator."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.rfg_ucem.mc_fusion import evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description="MC importance-reweighted RFG-UCEM directionality evaluation")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rfg_ucem/config.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/rfg_ucem")
    parser.add_argument("--sample-size", type=int, default=10_000_000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261106, 20261107, 20261108])
    parser.add_argument("--proxy-limit", type=int, default=5000)
    parser.add_argument("--test-limit", type=int, help="smoke-only target subset; omit for all 100,000 test records")
    parser.add_argument("--progress-interval", type=float, default=30.0, help="seconds between elapsed-time heartbeat messages (stderr)")
    parser.add_argument("--no-progress", action="store_true", help="suppress terminal stage/heartbeat messages")
    args = parser.parse_args()
    if args.progress_interval <= 0:
        parser.error("--progress-interval must be positive")
    try:
        result = evaluate(args.config, data_dir=args.data_dir, output_dir=args.output_dir, sample_size=args.sample_size, seeds=tuple(args.seeds), proxy_limit=args.proxy_limit, test_limit=args.test_limit, progress_interval=args.progress_interval, show_progress=not args.no_progress)
    except FileNotFoundError as exc:
        payload = {"method": "MC_estimate", "status": "missing_asset", "missing": str(exc)}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
