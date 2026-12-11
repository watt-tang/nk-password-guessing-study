"""运行固定的抽象概率实验并输出汇总指标。"""

import argparse
import json
from pathlib import Path

from .fixture import run_fixture


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the fixed binary-symbol probability fixture.")
    parser.add_argument("--output", type=Path, help="Write the aggregate JSON metrics to this file.")
    args = parser.parse_args()
    result = json.dumps(run_fixture(), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(result, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
