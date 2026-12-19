from __future__ import annotations

import csv
import importlib.util
import tempfile
import json
import shlex
import subprocess
import itertools
from pathlib import Path
from typing import Iterable, Iterator

from .types import ExpertStream, stream_from_records


def _row_from_json(value: object) -> tuple[str, float | int | None] | None:
    if isinstance(value, str):
        return value, None
    if not isinstance(value, dict):
        return None
    candidate = value.get("candidate", value.get("password", value.get("guess", value.get("x"))))
    if not isinstance(candidate, str):
        return None
    raw = value.get("rank", value.get("score", value.get("raw_score")))
    return candidate, raw if isinstance(raw, (int, float)) else None


def iter_candidate_file(path: Path, *, file_format: str = "auto") -> Iterator[tuple[str, float | int | None]]:
    """Read plain text, CSV/TSV, or JSONL without exposing rows in reports."""
    with path.open("r", encoding="utf-8", errors="strict", newline="") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if file_format == "jsonl" or (file_format == "auto" and line.lstrip().startswith("{")):
                row = _row_from_json(json.loads(line))
                if row:
                    yield row
                continue
            if file_format == "lines":
                yield line, None
                continue
            if file_format in ("tsv", "auto") and "\t" in line:
                parts = line.split("\t")
            elif file_format in ("csv", "auto") and "," in line:
                parts = next(csv.reader([line]))
            else:
                yield line, None
                continue
            candidate = parts[0]
            raw: float | int | None = None
            if len(parts) > 1:
                try:
                    raw = float(parts[1])
                except ValueError:
                    raw = None
            yield candidate, raw


def file_stream(path: str | Path, expert_name: str, source: str, *, scores_are_ranks: bool = False, file_format: str = "lines", limit: int | None = None) -> ExpertStream:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    iterator = iter_candidate_file(path, file_format=file_format)
    rows = list(itertools.islice(iterator, limit)) if limit is not None else list(iterator)
    has_scores = any(raw is not None for _, raw in rows)
    return stream_from_records(rows, expert_name, source, scores_are_ranks=scores_are_ranks if has_scores else False)


def command_stream(command: str | list[str], expert_name: str, source: str) -> ExpertStream:
    argv = shlex.split(command) if isinstance(command, str) else command
    completed = subprocess.run(argv, check=True, capture_output=True, text=True, encoding="utf-8")
    rows: list[tuple[str, float | int | None]] = []
    for line in completed.stdout.splitlines():
        if not line:
            continue
        if line.lstrip().startswith("{"):
            row = _row_from_json(json.loads(line))
            if row:
                rows.append(row)
        else:
            rows.append((line, None))
    return stream_from_records(rows, expert_name, source)


def rfguess_stream(
    model_path: str | Path,
    expert_name: str,
    source: str,
    *,
    rfguess_code_dir: str | Path,
    budget: int,
    branch: int = 8,
    max_len: int = 32,
) -> ExpertStream:
    """Call the existing RFGuess implementation; no RFGuess logic is copied here."""
    module, clf, _meta = load_rfguess_backend(model_path, rfguess_code_dir)
    rows = ((candidate, None) for candidate in module.generate_topk(clf, budget, branch=branch, max_len=max_len))
    return stream_from_records(rows, expert_name, source)


def load_rfguess_backend(
    model_path: str | Path,
    rfguess_code_dir: str | Path,
):
    """Load the existing RFGuess module and frozen classifier for adapters.

    The only source transformation is a compatibility guard around the
    existing end-marker queue item; model features, probabilities, labels and
    training artifacts remain those of the branch implementation.
    """
    source_text: str | None = None
    code_dir_text = str(rfguess_code_dir)
    if code_dir_text.startswith("git:"):
        # git:<revision>:<path> reads the existing branch implementation without
        # copying it into this repository.
        _prefix, revision, relative = code_dir_text.split(":", 2)
        completed = subprocess.run(["git", "show", f"{revision}:{relative}/rfguess.py"], check=True, capture_output=True, text=True, encoding="utf-8")
        source_text = completed.stdout
        module_path = Path(tempfile.gettempdir()) / "rfg_ucem_external_rfguess.py"
    else:
        code_dir = Path(rfguess_code_dir)
        module_path = code_dir / "rfguess.py"
        if not module_path.is_file():
            raise FileNotFoundError(f"RFGuess adapter requires existing rfguess.py: {module_path}")
        source_text = module_path.read_text(encoding="utf-8")
    # Compatibility shim for the existing generator's end-marker queue item:
    # it must be collected, not expanded as a password prefix. This changes
    # no model/training/prediction probabilities; it only makes the frozen
    # generator's intended top-k traversal executable.
    guard = 'lp = -neglp\n        if s.endswith("\\x00END"):\n            continue\n        feats ='
    source_text = source_text.replace('lp = -neglp\n        feats =', guard, 1)
    module_path.write_text(source_text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("rfg_ucem_external_rfguess", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clf, meta = module.load_model(Path(model_path))
    return module, clf, meta
