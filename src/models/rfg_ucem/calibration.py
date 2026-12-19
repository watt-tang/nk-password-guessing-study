from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .types import ExpertStream


@dataclass(frozen=True)
class Calibration:
    expert_name: str
    source: str
    edges: tuple[int, ...]
    values: tuple[float, ...]
    method: str
    proxy_count: int
    matched_proxy_count: int

    def q(self, rank: int | None) -> float:
        if rank is None or not self.values:
            return 0.0
        index = 0
        for i, edge in enumerate(self.edges):
            if rank <= edge:
                index = i
                break
        else:
            index = len(self.values) - 1
        return self.values[min(index, len(self.values) - 1)]


def _pava_decreasing(values: list[float], weights: list[int]) -> list[float]:
    # Isotonic regression under the required non-increasing-with-rank constraint.
    blocks: list[list[float | int]] = []
    for value, weight in zip(values, weights):
        blocks.append([float(value), int(weight), 1])
        while len(blocks) >= 2 and blocks[-2][0] < blocks[-1][0]:
            left, right = blocks[-2], blocks[-1]
            total_weight = left[1] + right[1]
            merged = [(left[0] * left[1] + right[0] * right[1]) / total_weight, total_weight, left[2] + right[2]]
            blocks[-2:] = [merged]
    result: list[float] = []
    for value, _weight, count in blocks:
        result.extend([float(value)] * int(count))
    return result


def calibrate_rank_density(
    stream: ExpertStream,
    proxy: Iterable[str],
    *,
    bins: int = 32,
    min_bucket_size: int = 25,
    rank_universe_size: int | None = None,
    zipf_gamma: float = 0.8,
    zipf_kappa: float = 10.0,
) -> Calibration:
    proxy_list = list(proxy)
    if not stream.records:
        return Calibration(stream.name, stream.source, (), (), "empty", len(proxy_list), 0)
    # A model-query calibration stream can contain only the proxy observations
    # while its ranks are measured against a much larger MC proposal.  Keep
    # that rank universe explicit; otherwise every RFGuess rank beyond the
    # proxy length would collapse into the final calibration bucket.
    observed_max_rank = max((int(round(item.first_rank)) for item in stream.records), default=0)
    maximum = max(len(stream.records), int(rank_universe_size or 0), observed_max_rank)
    edges: list[int] = []
    for i in range(1, min(bins, maximum) + 1):
        # Log-spaced rank buckets retain resolution in the head and tail.
        edge = max(edges[-1] + 1 if edges else 1, round(math.exp(math.log(maximum) * i / min(bins, maximum))))
        edges.append(min(edge, maximum))
    edges = sorted(set(edges))
    proxy_counts = [0] * len(edges)
    hits = [0] * len(edges)
    matched = 0
    rank_map = stream.rank
    for candidate in proxy_list:
        rank = rank_map.get(candidate)
        if rank is None:
            continue
        matched += 1
        # Importance-weighted rank estimates can exceed the nominal proposal
        # length; those observations belong to the final tail bucket.
        index = next((i for i, edge in enumerate(edges) if rank <= edge), len(edges) - 1)
        proxy_counts[index] += 1
        hits[index] += 1
    denominators: list[int] = []
    for index, edge in enumerate(edges):
        previous = edges[index - 1] if index else 0
        bucket_size = max(1, edge - previous)
        denominators.append(bucket_size)
        if proxy_counts[index] < min_bucket_size:
            # This is explicitly a parameterized fallback, not an empirical bucket.
            midpoint = max(1.0, (previous + 1 + edge) / 2.0)
            # Scale the parameterized density to the observed head density
            # when one exists; otherwise use a bounded cold-start constant.
            head = (hits[0] / denominators[0]) if hits and hits[0] else 1.0 / max(1, denominators[0])
            hits[index] = max(0, int(denominators[index] * head * ((midpoint + zipf_kappa) / (1.0 + zipf_kappa)) ** (-zipf_gamma)))

    raw = [hits[i] / max(1, denominators[i]) for i in range(len(edges))]
    values = _pava_decreasing(raw, [max(1, c) for c in denominators])
    maximum_value = max(values, default=0.0)
    if maximum_value > 1.0:
        values = [min(1.0, value) for value in values]
    method = "empirical_bucket_monotone" if matched >= min_bucket_size else "zipf_mandelbrot_fallback_plus_monotone"
    return Calibration(stream.name, stream.source, tuple(edges), tuple(values), method, len(proxy_list), matched)
