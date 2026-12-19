from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from pathlib import Path

from .calibration import Calibration
from .fusion import score_candidate
from .types import ExpertStream, FusionParameters


@dataclass
class MergeResult:
    sequence: list[str]
    mode: str
    elapsed_seconds: float
    candidates_checked: int
    duplicates_skipped: int
    by_stream: dict[str, int]
    exhausted: bool


def full_pool_merge(
    streams: dict[str, ExpertStream],
    calibrations: dict[str, Calibration],
    params: FusionParameters,
    budget: int,
    *,
    deduplicate: bool = True,
) -> MergeResult:
    started = time.perf_counter()
    pool: dict[str, tuple[float, int, str]] = {}
    for name, stream in streams.items():
        for item in stream.records:
            if item.candidate not in pool:
                pool[item.candidate] = (score_candidate(item.candidate, streams, calibrations, params), item.first_rank, name)
    ranked = sorted(pool.items(), key=lambda row: (-row[1][0], row[1][1], row[0]))
    sequence = [candidate for candidate, _meta in ranked[:budget]]
    if not deduplicate:
        raw: list[str] = []
        for name in streams:
            raw.extend(item.candidate for item in streams[name].records)
        sequence = sorted(raw, key=lambda candidate: (-score_candidate(candidate, streams, calibrations, params), candidate))[:budget]
    by_stream = {name: sum(1 for candidate in sequence if candidate in stream.rank) for name, stream in streams.items()}
    return MergeResult(sequence, "full_pool", time.perf_counter() - started, len(pool), max(0, len(ranked) - len(sequence)), by_stream, len(sequence) < budget)


def streaming_merge(
    streams: dict[str, ExpertStream],
    calibrations: dict[str, Calibration],
    params: FusionParameters,
    budget: int,
    *,
    deduplicate: bool = True,
) -> MergeResult:
    started = time.perf_counter()
    names = list(streams)
    positions = {name: 0 for name in names}
    novelty = {name: 1.0 for name in names}
    checked_token: dict[str, tuple[int, str, bool]] = {}
    seen: set[str] = set()
    sequence: list[str] = []
    checks = duplicates = 0
    by_stream = {name: 0 for name in names}
    while len(sequence) < budget:
        active = [name for name in names if positions[name] < len(streams[name].records)]
        if not active:
            break
        priorities: list[tuple[float, str, str]] = []
        for name in active:
            item = streams[name].records[positions[name]]
            token = (positions[name], item.candidate, item.candidate in seen)
            if checked_token.get(name) != token:
                y = 0 if item.candidate in seen else 1
                novelty[name] = (1.0 - params.ema_alpha) * novelty[name] + params.ema_alpha * y
                checked_token[name] = token
                checks += 1
            observed = {name}
            # The queue head is scored only from experts that have actually been observed.
            priority = score_candidate(item.candidate, streams, calibrations, params, observed=observed) * novelty[name]
            priorities.append((-priority, name, item.candidate))
        _neg_priority, chosen, candidate = min(priorities)
        positions[chosen] += 1
        checked_token.pop(chosen, None)
        if deduplicate and candidate in seen:
            duplicates += 1
            continue
        seen.add(candidate)
        sequence.append(candidate)
        by_stream[chosen] += 1
    return MergeResult(sequence, "streaming", time.perf_counter() - started, checks, duplicates, by_stream, len(sequence) < budget)


def write_sequence(path: str | Path, sequence: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for candidate in sequence:
            stream.write(candidate)
            stream.write("\n")
