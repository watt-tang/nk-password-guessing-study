from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable


TESTS = ("rockyou", "000webhost", "taobao", "libero")
TRAIN_SOURCES = ("rockyou", "000webhost")
BUDGETS = (1_000_000, 10_000_000, 100_000_000)


def load_password_set(path: str | Path) -> set[str]:
    with Path(path).open("r", encoding="utf-8", errors="strict") as stream:
        return {line.rstrip("\r\n") for line in stream}


def evaluate_sequence(sequence: Iterable[str], test_sets: dict[str, set[str]], budgets=BUDGETS) -> list[dict]:
    hits = {name: 0 for name in test_sets}
    seen_hits = {name: set() for name in test_sets}
    rows: list[dict] = []
    checkpoints = set(budgets)
    for index, candidate in enumerate(sequence, 1):
        for test_name, target in test_sets.items():
            if candidate in target and candidate not in seen_hits[test_name]:
                seen_hits[test_name].add(candidate)
                hits[test_name] += 1
        if index in checkpoints:
            for test_name in test_sets:
                rows.append({"budget": index, "test_source": test_name, "hits": hits[test_name], "test_total": len(test_sets[test_name]), "success_rate_pct": 100.0 * hits[test_name] / len(test_sets[test_name])})
        if index >= max(budgets):
            break
    # A finite sequence may be shorter than a requested budget; record the observed prefix explicitly.
    for budget in budgets:
        if not any(row["budget"] == budget for row in rows):
            for test_name in test_sets:
                rows.append({"budget": budget, "test_source": test_name, "hits": hits[test_name], "test_total": len(test_sets[test_name]), "success_rate_pct": 100.0 * hits[test_name] / len(test_sets[test_name])})
    return rows


def scenario_rows(model: str, train_source: str, sequence: Iterable[str], data_dir: str | Path) -> list[dict]:
    test_sets = {name: load_password_set(Path(data_dir) / "test" / f"{name}_test.txt") for name in TESTS}
    rows = evaluate_sequence(sequence, test_sets)
    scenario_base = TRAIN_SOURCES.index(train_source) * 4
    for row in rows:
        row.update(model=model, train_source=train_source, scenario=scenario_base + TESTS.index(row["test_source"]) + 1)
    return rows


def read_sequence(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return [line.rstrip("\r\n") for line in stream]
