"""Non-invasive terminal progress for long MC evaluation stages."""
from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime
from typing import TextIO


class ProgressReporter:
    """Print stage boundaries and elapsed-time heartbeats, never candidates.

    The frozen RFGuess ``sample_batch`` API exposes no in-call counter, so a
    heartbeat is intentionally not represented as a guessed percentage.
    """

    def __init__(self, interval_seconds: float = 30.0, stream: TextIO | None = None):
        if interval_seconds <= 0:
            raise ValueError("progress interval must be positive")
        self.interval_seconds = float(interval_seconds)
        self.stream = stream if stream is not None else sys.stderr
        self._lock = threading.Lock()

    def message(self, message: str) -> None:
        timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S%z")
        with self._lock:
            print(f"[{timestamp}] {message}", file=self.stream, flush=True)

    @contextmanager
    def stage(self, label: str):
        started = time.perf_counter()
        stopped = threading.Event()
        self.message(f"START {label}")

        def heartbeat() -> None:
            while not stopped.wait(self.interval_seconds):
                self.message(f"RUNNING {label} elapsed={time.perf_counter() - started:.1f}s")

        worker = threading.Thread(target=heartbeat, daemon=True, name="rfg-ucem-progress")
        worker.start()
        try:
            yield
        except BaseException:
            self.message(f"FAILED {label} elapsed={time.perf_counter() - started:.1f}s")
            raise
        else:
            self.message(f"DONE {label} elapsed={time.perf_counter() - started:.1f}s")
        finally:
            stopped.set()
            worker.join(timeout=1.0)


class NullProgressReporter:
    def message(self, message: str) -> None:
        pass

    def stage(self, label: str):
        return nullcontext()
