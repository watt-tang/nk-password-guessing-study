from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .adapters import file_stream, load_rfguess_backend
from .calibration import Calibration
from .types import ExpertStream


@dataclass(frozen=True)
class ExpertLookupResult:
    expert_name: str
    rank: float | None
    score: float | None
    available: bool
    candidate_found: bool
    status: str


@dataclass(frozen=True)
class MissingExpertAdapter:
    """Explicit no-op adapter for an expert with no bound query backend.

    This is an adapter, not a score imputation: it never manufactures a rank
    or score.  Keeping the unavailable experts in the same lookup registry
    makes reports and fusion diagnostics distinguish ``missing_expert`` from
    a candidate that was simply absent from a loaded stream.
    """

    expert_name: str
    reason: str

    def query(self, candidate: str) -> ExpertLookupResult:
        return ExpertLookupResult(self.expert_name, None, None, False, False, "missing_expert")


class ExpertLookup:
    """Unified query facade with explicit missing/not-found states."""

    def __init__(self, source: str, *, rf_module: Any, rf_classifier: Any, rf_rank: dict[str, float] | None = None, streams: dict[str, ExpertStream] | None = None, missing: dict[str, str] | None = None, calibrations: dict[str, Calibration] | None = None):
        self.source = source
        self.rf_module = rf_module
        self.rf_classifier = rf_classifier
        self.rf_rank = rf_rank or {}
        self.streams = streams or {}
        self.missing = missing or {}
        self.calibrations = calibrations or {}
        self.missing_adapters = {
            name: MissingExpertAdapter(name, reason)
            for name, reason in self.missing.items()
        }
        self._cache: dict[tuple[str, str], ExpertLookupResult] = {}

    def set_rf_rank(self, candidate: str, rank: float) -> None:
        self.rf_rank[candidate] = rank

    def query(self, expert_name: str, candidate: str) -> ExpertLookupResult:
        key = (expert_name, candidate)
        if key in self._cache:
            return self._cache[key]
        if expert_name == "RFGuess":
            rank = self.rf_rank.get(candidate)
            score = float(self.rf_module.password_logprob(self.rf_classifier, candidate))
            result = ExpertLookupResult(expert_name, rank, score, True, True, "model_query")
        elif expert_name in self.missing_adapters:
            result = self.missing_adapters[expert_name].query(candidate)
        elif expert_name in self.streams:
            stream = self.streams[expert_name]
            rank = stream.rank.get(candidate)
            if rank is None:
                result = ExpertLookupResult(expert_name, None, None, True, False, "not_in_candidate_prefix")
            else:
                result = ExpertLookupResult(expert_name, float(rank), self.calibrations.get(expert_name).q(rank) if expert_name in self.calibrations else None, True, True, "candidate_stream_query")
        else:
            result = ExpertLookupResult(expert_name, None, None, False, False, "missing_expert")
        self._cache[key] = result
        return result

    def query_all(self, candidate: str, expert_names: list[str] | None = None) -> dict[str, ExpertLookupResult]:
        """Query every requested expert, including explicit missing adapters."""
        names = expert_names or ["RFGuess", *self.streams, *self.missing_adapters]
        return {name: self.query(name, candidate) for name in dict.fromkeys(names)}

    def availability_report(self) -> dict[str, dict[str, object]]:
        """Return machine-readable adapter availability without candidate data."""
        report: dict[str, dict[str, object]] = {}
        for name in self.streams:
            report[name] = {"available": True, "mode": "candidate_stream_query"}
        for name, adapter in self.missing_adapters.items():
            report[name] = {"available": False, "mode": "missing_expert", "reason": adapter.reason}
        report.setdefault("RFGuess", {"available": True, "mode": "model_query"})
        return report

    def query_stream_candidate(self, expert_name: str, candidate: str, rank: float | None = None, score: float | None = None) -> ExpertLookupResult:
        """Fast path for sampled candidates; avoids recomputing RF logprob."""
        if expert_name == "RFGuess" and rank is not None and score is not None:
            result = ExpertLookupResult(expert_name, rank, score, True, True, "proposal_sample")
            self._cache[(expert_name, candidate)] = result
            return result
        return self.query(expert_name, candidate)


def load_candidate_streams(source: str, expert_specs: list[dict], root: Path, limit_default: int) -> tuple[dict[str, ExpertStream], dict[str, str]]:
    streams: dict[str, ExpertStream] = {}
    missing: dict[str, str] = {}
    for spec in expert_specs:
        name = spec["name"]
        if name == "RFGuess":
            continue
        if not spec.get("enabled", True):
            missing[name] = spec.get("missing_reason", "disabled/missing")
            continue
        if spec.get("kind") != "file":
            missing[name] = "no candidate-file lookup adapter for this spec"
            continue
        path_value = spec.get("path")
        if not path_value:
            missing[name] = "candidate path is empty"
            continue
        path = Path(path_value)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            missing[name] = f"candidate file missing: {path}"
            continue
        limit = int(spec.get("mc_candidate_limit", limit_default))
        streams[name] = file_stream(path, name, source, scores_are_ranks=bool(spec.get("scores_are_ranks", False)), file_format=spec.get("format", "lines"), limit=limit)
    return streams, missing
