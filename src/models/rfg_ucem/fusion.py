from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import Iterable

from .calibration import Calibration
from .types import ExpertStream, FusionParameters


def _q(calibrations: dict[str, Calibration], streams: dict[str, ExpertStream], name: str, candidate: str) -> float:
    calibration = calibrations.get(name)
    stream = streams[name]
    return calibration.q(stream.rank.get(candidate)) if calibration else 0.0


def score_candidate(
    candidate: str,
    streams: dict[str, ExpertStream],
    calibrations: dict[str, Calibration],
    params: FusionParameters,
    *,
    observed: set[str] | None = None,
) -> float:
    params.validate()
    rf_name = "RFGuess"
    visible = set(streams) if observed is None else set(observed)
    q_rf = _q(calibrations, streams, rf_name, candidate) if rf_name in visible else 0.0
    names = [name for name in streams if name != rf_name and name in visible]
    weights = {name: params.complement_weights.get(name, 0.0) for name in names}
    total = sum(weights.values())
    q_comp = 0.0 if not total else sum(weights[name] * _q(calibrations, streams, name, candidate) for name in names) / total
    if not names and q_rf:
        q_comp = 0.0
    consensus = (max(q_rf, 0.0) ** params.beta) * (max(q_comp, 0.0) ** (1.0 - params.beta))
    return params.w_rf * q_rf + (1.0 - params.w_rf) * q_comp + params.lambda_ * consensus


def grid_search(
    streams: dict[str, ExpertStream],
    calibrations: dict[str, Calibration],
    proxy: set[str],
    *,
    base: FusionParameters,
    w_rf_values: Iterable[float] = (0.6, 0.7, 0.8, 0.85),
    lambda_values: Iterable[float] = (0.0, 0.05, 0.1, 0.2),
    beta_values: Iterable[float] = (0.5, 0.7, 0.8),
    complement_weight_values: Iterable[float] = (0.25, 0.5, 1.0, 2.0),
    budget: int = 10000,
) -> FusionParameters:
    candidates = set().union(*(set(stream.rank) for stream in streams.values()))
    candidates = candidates & proxy if proxy else candidates
    best = base
    best_key = (-1, float("inf"))
    weight_sets = [base.complement_weights]
    if base.complement_weights:
        # Coordinate search over the light complement weights; score_candidate
        # normalizes them, so absolute scale is immaterial.
        weight_sets = []
        for name in base.complement_weights:
            for value in complement_weight_values:
                candidate_weights = dict(base.complement_weights)
                candidate_weights[name] = value
                weight_sets.append(candidate_weights)
    for weights, (w_rf, lambda_, beta) in product(weight_sets, product(w_rf_values, lambda_values, beta_values)):
        params = replace(base, w_rf=w_rf, lambda_=lambda_, beta=beta, complement_weights=weights)
        ranked = sorted(candidates, key=lambda x: (-score_candidate(x, streams, calibrations, params), x))[:budget]
        hits = sum(candidate in proxy for candidate in ranked)
        key = (hits, -(lambda_ + abs(w_rf - 0.8) + abs(beta - 0.7)))
        if key > best_key:
            best_key, best = key, params
    return best
