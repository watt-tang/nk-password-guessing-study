"""在固定符号样例上测量组件及概率融合的本地开销。"""

import platform
import tracemalloc
from collections.abc import Callable
from importlib.metadata import version
from statistics import median
from timeit import repeat

from .fixture import TRAIN
from .markov import BinaryMarkov
from .pcfg import BinaryPCFG
from .probability import EVENTS, MarkovAdapter, PCFGAdapter, distributions


REPEATS = 7
CALLS_PER_REPEAT = 200


def median_microseconds(operation: Callable[[], object]) -> float:
    operation()
    measurements = repeat(operation, number=CALLS_PER_REPEAT, repeat=REPEATS)
    return round(median(measurements) * 1e6 / CALLS_PER_REPEAT, 3)


def benchmark_source(counts: tuple[int, ...], selected: dict) -> dict:
    def train_markov() -> BinaryMarkov:
        return BinaryMarkov(counts, **selected["markov"])

    def train_pcfg() -> BinaryPCFG:
        return BinaryPCFG(counts, **selected["pcfg"])

    def fuse(markov: BinaryMarkov, pcfg: BinaryPCFG) -> dict:
        return distributions(MarkovAdapter.from_model(markov), PCFGAdapter.from_model(pcfg), selected["weight"])

    markov, pcfg = train_markov(), train_pcfg()
    timings = {
        "markov_fit": median_microseconds(train_markov),
        "pcfg_fit": median_microseconds(train_pcfg),
        "markov_log_scores_16_events": median_microseconds(
            lambda: tuple(map(markov.sequence_log_probability, EVENTS))
        ),
        "pcfg_probabilities_16_events": median_microseconds(lambda: tuple(map(pcfg.sequence_probability, EVENTS))),
        "adapt_and_fuse_16_events": median_microseconds(lambda: fuse(markov, pcfg)),
    }
    tracemalloc.start()
    try:
        fuse(train_markov(), train_pcfg())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {"markov_cached_contexts": markov.cached_contexts, "median_us": timings, "python_peak_bytes": peak}


def benchmark(study: dict) -> dict:
    return {
        "scope": "synthetic_binary_symbol_microbenchmark",
        "environment": {
            "python": platform.python_version(),
            "nltk": version("nltk"),
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
            "processor": platform.processor(),
        },
        "timing": {"repeats": REPEATS, "calls_per_repeat": CALLS_PER_REPEAT, "statistic": "median_us_per_call"},
        "sources": {
            source: benchmark_source(TRAIN[source], results["selected"])
            for source, results in study["sources"].items()
        },
    }
