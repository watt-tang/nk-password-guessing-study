"""Match actual generated streams against the four official tests: eight scenarios."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from fusion_paths import rf_model_path, test_path, RUNS, TEST_ROOT

BUDGETS = (1_000, 10_000, 100_000)
TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")
SCENARIOS = {
    ("rockyou", "rockyou"): 1,
    ("rockyou", "000webhost"): 2,
    ("rockyou", "taobao"): 3,
    ("rockyou", "libero"): 4,
    ("000webhost", "rockyou"): 5,
    ("000webhost", "000webhost"): 6,
    ("000webhost", "taobao"): 7,
    ("000webhost", "libero"): 8,
}


def load_stream(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    if len(rows) != 100_000:
        raise RuntimeError(f"Expected 100,000 rows: {path}")
    return [row["password"] for row in rows]


def actual_curve(stream: list[str], tests: set[str]) -> dict:
    matched = set()
    result = {}
    for attempt, password in enumerate(stream, 1):
        if password in tests:
            matched.add(password)
        if attempt in BUDGETS:
            hits = len(matched)
            result[str(attempt)] = {
                "hits": hits,
                "test_total": len(tests),
                "accuracy": hits / len(tests),
            }
    return result


def summarise(rows: list[dict]) -> dict:
    output = {}
    for budget in BUDGETS:
        values = [row["curves"][str(budget)]["accuracy"] for row in rows]
        same_indices = [i for i, row in enumerate(rows) if row["scenario"] in (1, 6)]
        cross_indices = [i for i, row in enumerate(rows) if row["scenario"] not in (1, 6)]
        output[str(budget)] = {
            "eight_scenario_mean": sum(values) / 8,
            "same_site_mean_1_6": sum(values[i] for i in same_indices) / 2,
            "cross_site_mean_other_6": sum(values[i] for i in cross_indices) / 6,
            "total_hits": sum(row["curves"][str(budget)]["hits"] for row in rows),
        }
    return output


def evaluate_model_family(stream_paths: dict[str, Path]) -> dict:
    streams = {source: load_stream(path) for source, path in stream_paths.items()}
    tests = {
        source: set(
            (test_path(source)).read_text(encoding="ascii").splitlines()
        )
        for source in TEST_SOURCES
    }
    rows = []
    for train_source in ("rockyou", "000webhost"):
        for test_source in TEST_SOURCES:
            rows.append(
                {
                    "train_source": train_source,
                    "test_source": test_source,
                    "scenario": SCENARIOS[(train_source, test_source)],
                    "stream": str(stream_paths[train_source]),
                    "curves": actual_curve(streams[train_source], tests[test_source]),
                }
            )
    rows.sort(key=lambda row: row["scenario"])
    return {"scenarios": rows, "aggregate": summarise(rows)}


def main():
    families = {
        "gated_fusion": {
            "rockyou": RUNS / "gated_fusion_rockyou_actual100k.jsonl.gz",
            "000webhost": RUNS / "gated_fusion_000webhost_actual100k.jsonl.gz",
        },
        "passllm_plain": {
            "rockyou": RUNS / "rockyou_plain_actual100k.jsonl.gz",
            "000webhost": RUNS / "000webhost_plain_actual100k.jsonl.gz",
        },
        "rfguess": {
            "rockyou": RUNS / "rfguess_rockyou_actual100k.jsonl.gz",
            "000webhost": RUNS / "rfguess_000webhost_actual100k.jsonl.gz",
        },
    }
    report = {
        "method": "actual generated streams matched to official tests",
        "completed_budget": 100_000,
        "budgets_reported": list(BUDGETS),
        "families": {
            name: evaluate_model_family(paths) for name, paths in families.items()
        },
    }
    for family in report["families"].values():
        for row in family["scenarios"]:
            for budget, values in row["curves"].items():
                expected = values["hits"] / values["test_total"]
                if abs(expected - values["accuracy"]) > 1e-15:
                    raise RuntimeError("hits/accuracy verification failed")
    output = RUNS / "gated_fusion_eight_scenarios_actual100k.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
