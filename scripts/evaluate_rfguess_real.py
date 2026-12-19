"""Direct-enumeration evaluator for generated RFGuess physical sequences."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ("rockyou", "000webhost", "taobao", "libero")
SOURCES = ("rockyou", "000webhost")
BUDGETS = (1_000_000, 10_000_000, 100_000_000)


def load_tests(data_dir: Path) -> dict[str, set[str]]:
    return {name: set((data_dir / "test" / f"{name}_test.txt").read_text(encoding="utf-8").splitlines()) for name in TESTS}


def evaluate_source(path: Path, tests: dict[str, set[str]], max_budget: int, budgets: tuple[int, ...]) -> tuple[list[dict], dict]:
    started = time.perf_counter()
    hit_sets = {name: set() for name in TESTS}
    checkpoints: dict[int, dict[str, int]] = {}
    lines = 0
    with path.open("r", encoding="utf-8", errors="strict") as stream:
        for line in stream:
            lines += 1
            candidate = line.rstrip("\r\n")
            for test_name, target in tests.items():
                if candidate in target:
                    hit_sets[test_name].add(candidate)
            if lines in budgets:
                checkpoints[lines] = {name: len(values) for name, values in hit_sets.items()}
            if lines >= max_budget:
                break
    elapsed = time.perf_counter() - started
    rows: list[dict] = []
    for budget in budgets:
        observed = min(lines, budget)
        hits = checkpoints.get(observed, {name: len(values) for name, values in hit_sets.items()})
        status = "done" if lines >= budget else "truncated_sequence"
        for test_name in TESTS:
            rows.append({"method": "real_enumeration", "test_source": test_name, "budget": budget, "observed_prefix": observed, "hits": hits[test_name], "test_total": len(tests[test_name]), "success_rate_pct": 100.0 * hits[test_name] / len(tests[test_name]), "status": status})
    return rows, {"path": str(path), "lines_read": lines, "actual_checks": lines, "elapsed_seconds": elapsed, "truncated": lines < max_budget}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--sequence-root", type=Path, default=ROOT / "results/rfg_ucem")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/rfg_ucem")
    args = parser.parse_args()
    tests = load_tests(args.data_dir)
    all_rows: list[dict] = []
    runtime = {"method": "real_enumeration", "budgets": list(BUDGETS), "sources": {}}
    for source_index, source in enumerate(SOURCES):
        sequence = args.sequence_root / source / "rfguess_sequence.txt"
        if not sequence.is_file():
            raise FileNotFoundError(sequence)
        rows, source_runtime = evaluate_source(sequence, tests, max(BUDGETS), BUDGETS)
        for row in rows:
            row.update({"model": "RFGuess", "train_source": source, "scenario": source_index * 4 + TESTS.index(row["test_source"]) + 1})
        all_rows.extend(rows)
        runtime["sources"][source] = source_runtime
    all_rows.sort(key=lambda row: (row["scenario"], row["budget"]))
    write_csv(args.output_dir / "metrics_rfguess_real.csv", all_rows)
    comparison: list[dict] = []
    for budget in BUDGETS:
        values = [row["success_rate_pct"] for row in all_rows if row["budget"] == budget]
        same = [row["success_rate_pct"] for row in all_rows if row["budget"] == budget and row["scenario"] in (1, 6)]
        cross = [row["success_rate_pct"] for row in all_rows if row["budget"] == budget and row["scenario"] in (2, 3, 4, 5, 7, 8)]
        comparison.extend([
            {"method": "real_enumeration", "model": "RFGuess", "metric": "eight_scenario_mean", "budget": budget, "success_rate_pct": sum(values) / len(values)},
            {"method": "real_enumeration", "model": "RFGuess", "metric": "same_site_mean", "budget": budget, "success_rate_pct": sum(same) / len(same)},
            {"method": "real_enumeration", "model": "RFGuess", "metric": "cross_site_mean", "budget": budget, "success_rate_pct": sum(cross) / len(cross)},
        ])
    write_csv(args.output_dir / "comparison_rfguess_real.csv", comparison)
    runtime["output_note"] = "Directly enumerated generated unique physical sequence; no Monte-Carlo estimate."
    (args.output_dir / "runtime_rfguess_real.json").write_text(json.dumps(runtime, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ten = [row for row in comparison if row["metric"] == "eight_scenario_mean" and row["budget"] == 10_000_000][0]
    (args.output_dir / "analysis_rfguess_real.md").write_text(f"""# RFGuess 真实物理序列评测\n\n- method: `real_enumeration`\n- 评测方式：逐行读取 RFGuess 真实去重物理序列，直接在四个测试集上计分。\n- 10M 八场景平均：**{ten['success_rate_pct']:.6f}%**\n- 若任一序列不足 100M，相关单元会标记 `truncated_sequence`，不会补行或改写为 Monte-Carlo 结果。\n\n本报告与 `metrics_rfguess_real.csv` 不包含 Monte-Carlo 估计。\n""", encoding="utf-8")
    print(json.dumps({"metrics": str(args.output_dir / "metrics_rfguess_real.csv"), "runtime": runtime, "ten_m_eight_scenario_mean_pct": ten["success_rate_pct"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
