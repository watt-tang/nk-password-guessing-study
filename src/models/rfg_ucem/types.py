from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator


@dataclass(frozen=True)
class Candidate:
    candidate: str
    raw_score_or_rank: float | int | None
    expert_name: str
    source: str
    first_rank: int


@dataclass
class ExpertStream:
    name: str
    source: str
    records: list[Candidate]
    rank: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.rank = {item.candidate: item.first_rank for item in self.records}

    def __iter__(self) -> Iterator[Candidate]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)


@dataclass(frozen=True)
class FusionParameters:
    w_rf: float = 0.8
    lambda_: float = 0.1
    beta: float = 0.7
    complement_weights: dict[str, float] = field(default_factory=dict)
    ema_alpha: float = 0.05
    proposal_weights: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        if not 0.5 <= self.w_rf <= 0.9:
            raise ValueError("w_rf must be in [0.5, 0.9]")
        if self.lambda_ < 0:
            raise ValueError("lambda must be non-negative")
        if not 0 <= self.beta <= 1:
            raise ValueError("beta must be in [0, 1]")
        if not 0 < self.ema_alpha <= 1:
            raise ValueError("ema_alpha must be in (0, 1]")
        if any(v < 0 for v in self.complement_weights.values()):
            raise ValueError("complement weights must be non-negative")
        if self.complement_weights and sum(self.complement_weights.values()) <= 0:
            raise ValueError("complement weights must have positive sum")


def stream_from_records(
    rows: Iterable[tuple[str, float | int | None]],
    expert_name: str,
    source: str,
    *,
    scores_are_ranks: bool = False,
) -> ExpertStream:
    """Normalize rows, preserving the first occurrence of each candidate."""
    materialized = list(rows)
    if any(value is not None for _, value in materialized):
        if scores_are_ranks:
            materialized.sort(key=lambda row: (float(row[1]), row[0]))
        else:
            materialized.sort(key=lambda row: (-float(row[1]), row[0]))
    seen: set[str] = set()
    records: list[Candidate] = []
    for candidate, raw in materialized:
        if candidate in seen:
            continue
        seen.add(candidate)
        records.append(Candidate(candidate, raw, expert_name, source, len(records) + 1))
    return ExpertStream(expert_name, source, records)
