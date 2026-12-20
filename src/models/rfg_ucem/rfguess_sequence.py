from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import pickle
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


PRINTABLE_MIN = 0x20
PRINTABLE_MAX = 0x7E
MAX_LENGTH = 32


def legal_password(value: str) -> bool:
    return 1 <= len(value) <= MAX_LENGTH and all(PRINTABLE_MIN <= ord(char) <= PRINTABLE_MAX for char in value)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_hash(candidate: str) -> bytes:
    return hashlib.sha256(candidate.encode("utf-8")).digest()


class RFGuessEnumerator:
    """Stateful exact best-first traversal around the existing RFGuess backend.

    `prefix_features` and `smooth_proba` are called from the existing branch
    module. This class only makes its existing top-k traversal resumable and
    incremental; it does not define another model or probability function.
    """

    def __init__(self, module: Any, classifier: Any, *, branch: int = 8, max_len: int = 32, delta: float = 1e-3, batch_size: int = 1, processes: int = 1, state: dict | None = None):
        if branch <= 0 or max_len <= 0 or batch_size <= 0 or processes <= 0:
            raise ValueError("branch, max_len, batch_size and processes must be positive")
        self.module = module
        self.classifier = classifier
        self.branch = branch
        self.max_len = max_len
        self.delta = delta
        self.batch_size = batch_size
        self.processes = processes
        if hasattr(self.classifier, "n_jobs"):
            # Parallelizes only the frozen forest's prediction call. It does
            # not alter the priority queue order or the candidate distribution.
            # predict_proba below runs on a threading backend so the large
            # forest is shared instead of copied into worker processes.
            self.classifier.n_jobs = processes
        self.counter = 0
        self.heap: list[tuple[float, int, str, bool]] = []
        if state:
            self.counter = int(state["counter"])
            self.heap = [tuple(item) for item in state["heap"]]
            heapq.heapify(self.heap)
        else:
            heapq.heappush(self.heap, (0.0, self.counter, "", False))
            self.counter += 1

    def snapshot(self) -> dict:
        return {"counter": self.counter, "heap": [list(item) for item in self.heap]}

    def _push(self, priority: float, prefix: str, is_end: bool) -> None:
        heapq.heappush(self.heap, (priority, self.counter, prefix, is_end))
        self.counter += 1

    def _expand_batch(self, parents: list[tuple[float, int, str, bool]]) -> None:
        import numpy as np

        prefixes = [item[2] for item in parents]
        features = np.asarray([self.module.prefix_features(prefix, len(prefix)) for prefix in prefixes], dtype=np.int8)
        if self.processes > 1:
            # sklearn's default joblib backend is loky (processes). For a
            # 9-16GB forest every predict_proba call would then pay process
            # dispatch / memmap overhead and may duplicate the model. Threads
            # share one in-process forest and still parallelize over trees.
            try:
                from joblib import parallel_backend

                with parallel_backend("threading"):
                    probabilities = self.module.smooth_proba(self.classifier, features, self.delta)
            except ImportError:  # test doubles without joblib
                probabilities = self.module.smooth_proba(self.classifier, features, self.delta)
        else:
            probabilities = self.module.smooth_proba(self.classifier, features, self.delta)
        for (negative_log_probability, _tie, prefix, _is_end), probs in zip(parents, probabilities):
            log_probability = -negative_log_probability
            if 1 <= len(prefix) <= self.max_len:
                end_probability = float(probs[self.module.END_LABEL])
                if end_probability > 0.0:
                    self._push(-(log_probability + math.log(end_probability)), prefix, True)
            if len(prefix) >= self.max_len:
                continue
            order = np.argsort(-probs[1:])[: self.branch] + 1
            for label in order:
                probability = float(probs[int(label)])
                if probability > 0.0:
                    child = prefix + self.module.char_of(int(label))
                    self._push(-(log_probability + math.log(probability)), child, False)

    def __iter__(self) -> Iterator[str]:
        while self.heap:
            parents: list[tuple[float, int, str, bool]] = []
            while self.heap and len(parents) < self.batch_size:
                item = self.heap[0]
                if item[3]:
                    if parents:
                        break
                    heapq.heappop(self.heap)
                    yield item[2]
                    break
                parents.append(heapq.heappop(self.heap))
            if parents:
                self._expand_batch(parents)


@dataclass
class GenerationCounters:
    output_count: int = 0
    checked_candidates: int = 0
    duplicate_skips: int = 0
    invalid_skips: int = 0


def _memory_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def _atomic_pickle(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    last_error: OSError | None = None
    for _attempt in range(12):
        try:
            temporary.replace(path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.5)
    temporary.unlink(missing_ok=True)
    if last_error:
        raise last_error


def _write_metadata(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _config_signature(config: dict) -> dict:
    return {key: config.get(key) for key in ("model_path", "branch", "max_len", "delta", "batch_size", "processes", "seed")}


def _load_checkpoint(path: Path, signature: dict) -> dict:
    with path.open("rb") as stream:
        checkpoint = pickle.load(stream)
    if checkpoint.get("signature") != signature:
        raise ValueError(f"checkpoint parameters do not match current configuration: {path}")
    return checkpoint


def validate_sequence_file(path: Path, expected_count: int | None = None) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"sequence is missing or empty: {path}")
    seen: set[bytes] = set()
    digest = hashlib.sha256()
    rows = 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n") or b"\r" in line:
                raise ValueError(f"sequence must use UTF-8 with LF-only lines: {path}:{rows + 1}")
            try:
                candidate = line[:-1].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"invalid UTF-8 at line {rows + 1}: {path}") from exc
            if not legal_password(candidate):
                raise ValueError(f"illegal candidate at line {rows + 1}: {path}")
            key = candidate_hash(candidate)
            if key in seen:
                raise ValueError(f"duplicate candidate at line {rows + 1}: {path}")
            seen.add(key)
            digest.update(line)
            rows += 1
    if expected_count is not None and rows != expected_count:
        raise ValueError(f"sequence has {rows} rows, expected {expected_count}: {path}")
    return {"path": str(path), "rows": rows, "sha256": digest.hexdigest(), "unique_hashes": len(seen)}


def generate_sequence(
    *,
    module: Any,
    classifier: Any,
    model_sha256: str,
    config: dict,
    output_path: Path,
    checkpoint_path: Path,
    metadata_path: Path,
    resume: bool = True,
    force: bool = False,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    signature = _config_signature(config)
    state = None
    counters = GenerationCounters()
    seen_hashes: set[bytes] = set()
    started = time.perf_counter()
    peak_memory = _memory_mb()
    if force:
        output_path.unlink(missing_ok=True)
        checkpoint_path.unlink(missing_ok=True)
    elif checkpoint_path.is_file() and resume:
        checkpoint = _load_checkpoint(checkpoint_path, signature)
        state = checkpoint["enumerator"]
        raw_counters = checkpoint["counters"]
        counters = GenerationCounters(**raw_counters)
        seen_hashes = set(checkpoint["seen_hashes"])
        if not output_path.is_file():
            raise FileNotFoundError(f"checkpoint exists but output is missing: {output_path}")
    elif output_path.exists():
        raise FileExistsError(f"output exists; use --force only for a deliberate fresh run: {output_path}")

    enumerator = RFGuessEnumerator(module, classifier, branch=int(config["branch"]), max_len=int(config["max_len"]), delta=float(config["delta"]), batch_size=int(config["batch_size"]), processes=int(config["processes"]), state=state)
    mode = "a" if counters.output_count else "w"
    last_checkpoint = time.perf_counter()
    last_log = last_checkpoint
    status = "completed"
    truncated = False
    try:
        with output_path.open(mode, encoding="utf-8", newline="\n") as output:
            for candidate in enumerator:
                counters.checked_candidates += 1
                if not legal_password(candidate):
                    counters.invalid_skips += 1
                    continue
                key = candidate_hash(candidate)
                if key in seen_hashes:
                    counters.duplicate_skips += 1
                    continue
                seen_hashes.add(key)
                output.write(candidate + "\n")
                counters.output_count += 1
                if counters.output_count % int(config["flush_every"]) == 0:
                    output.flush()
                now = time.perf_counter()
                peak_memory = max(filter(None, (peak_memory, _memory_mb())), default=peak_memory)
                if now - last_checkpoint >= float(config["checkpoint_interval_seconds"]):
                    output.flush()
                    try:
                        _atomic_pickle(checkpoint_path, {"signature": signature, "model_sha256": model_sha256, "enumerator": enumerator.snapshot(), "counters": counters.__dict__, "seen_hashes": list(seen_hashes)})
                    except OSError as exc:
                        print(f"checkpoint write deferred: {exc}", flush=True)
                    last_checkpoint = now
                if now - last_log >= float(config["log_interval_seconds"]):
                    elapsed = max(now - started, 1e-9)
                    speed = counters.output_count / elapsed
                    remaining = max(0, int(config["max_guesses"]) - counters.output_count)
                    eta = remaining / speed if speed else float("inf")
                    duplicate_rate = 100.0 * counters.duplicate_skips / max(1, counters.checked_candidates)
                    print(f"[{config['source']}] generated={counters.output_count} checked={counters.checked_candidates} duplicates={counters.duplicate_skips} duplicate_rate={duplicate_rate:.3f}% speed={speed:.2f}/s eta_seconds={eta:.1f}", flush=True)
                    last_log = now
                if counters.output_count >= int(config["max_guesses"]):
                    break
            else:
                truncated = counters.output_count < int(config["max_guesses"])
                status = "model_exhausted" if truncated else "completed"
            output.flush()
    except BaseException:
        status = "interrupted"
        try:
            _atomic_pickle(checkpoint_path, {"signature": signature, "model_sha256": model_sha256, "enumerator": enumerator.snapshot(), "counters": counters.__dict__, "seen_hashes": list(seen_hashes)})
        except OSError as exc:
            print(f"checkpoint write failed during interruption: {exc}", flush=True)
        metadata = {"status": status, "source": config["source"], "output_path": str(output_path), "checkpoint_path": str(checkpoint_path), "model_path": config["model_path"], "model_sha256": model_sha256, "counters": counters.__dict__, "elapsed_seconds": time.perf_counter() - started, "peak_memory_mb": peak_memory, "truncated": False, "note": "checkpoint saved after interruption"}
        _write_metadata(metadata_path, metadata)
        raise

    validation = validate_sequence_file(output_path, expected_count=counters.output_count)
    checkpoint_path.unlink(missing_ok=True)
    metadata = {"status": status, "source": config["source"], "output_path": str(output_path), "checkpoint_path": str(checkpoint_path), "model_path": config["model_path"], "model_sha256": model_sha256, "budget": int(config["max_guesses"]), "actual_output_count": counters.output_count, "checked_candidates": counters.checked_candidates, "duplicate_skips": counters.duplicate_skips, "invalid_skips": counters.invalid_skips, "duplicate_rate_pct": 100.0 * counters.duplicate_skips / max(1, counters.checked_candidates), "elapsed_seconds": time.perf_counter() - started, "peak_memory_mb": peak_memory, "random_seed": config.get("seed"), "truncated": truncated, "validation": validation, "parallelism": "single exact priority-queue coordinator; frozen RF predict_proba uses classifier.n_jobs=processes on a threading backend (one shared model)", "note": "real physical RFGuess sequence; no Monte-Carlo substitution"}
    _write_metadata(metadata_path, metadata)
    return metadata
