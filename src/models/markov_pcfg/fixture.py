"""固定二元事件的概率实验。训练、验证和评估频数均为手工构造。"""

from collections.abc import Mapping
from math import fsum, log

from .probability import EVENTS, GROUPS, Event, MarkovAdapter, PCFGAdapter, distributions, log_linear


# 每行的下标为四位二元事件按字典序排列的位置。
TRAIN = {
    "synthetic_a": (42, 15, 2, 5, 1, 5, 2, 30, 24, 2, 2, 4, 9, 4, 1, 27),
    "synthetic_b": (2, 25, 17, 1, 18, 2, 3, 6, 1, 13, 21, 1, 28, 1, 2, 11),
}
VALIDATION = {
    "synthetic_a": (8, 3, 0, 1, 0, 1, 0, 6, 5, 0, 0, 1, 2, 1, 0, 5),
    "synthetic_b": (0, 5, 3, 0, 4, 0, 1, 1, 0, 2, 5, 0, 6, 0, 1, 2),
}
EVALUATION = {
    "heldout_a": (10, 2, 1, 1, 0, 2, 1, 7, 6, 0, 1, 0, 3, 2, 0, 5),
    "heldout_b": (1, 6, 5, 0, 3, 0, 1, 2, 0, 4, 5, 1, 5, 0, 0, 3),
    "heldout_uniform": (2,) * len(EVENTS),
    "heldout_shift": (1, 2, 4, 1, 2, 6, 4, 0, 1, 2, 3, 1, 2, 7, 4, 0),
}
WEIGHTS = tuple(step / 10 for step in range(11))


def fit_local_baselines(counts: tuple[int, ...]) -> tuple[MarkovAdapter, PCFGAdapter]:
    observations = dict(zip(EVENTS, counts, strict=True))
    total = sum(counts)
    initial = [1, 1]
    transitions = [[[1, 1], [1, 1]] for _ in range(3)]
    for event, count in observations.items():
        initial[event[0]] += count
        for table, previous, current in zip(transitions, event[:-1], event[1:], strict=True):
            table[previous][current] += count

    marginal = {}
    for event in EVENTS:
        probability = initial[event[0]] / sum(initial)
        for table, previous, current in zip(transitions, event[:-1], event[1:], strict=True):
            probability *= table[previous][current] / sum(table[previous])
        marginal[event] = probability

    prior, terminals = {}, {}
    for structure, group in GROUPS.items():
        group_count = sum(observations[event] for event in group)
        prior[structure] = (group_count + 1) / (total + len(GROUPS))
        middle = [[1, 1], [1, 1]]
        for event in group:
            middle[0][event[1]] += observations[event]
            middle[1][event[2]] += observations[event]
        for event in group:
            terminals[event] = (middle[0][event[1]] / sum(middle[0])) * (
                middle[1][event[2]] / sum(middle[1])
            )
    return MarkovAdapter(marginal), PCFGAdapter(prior, terminals)


def mean_log_loss(probabilities: Mapping[Event, float], counts: tuple[int, ...]) -> float:
    return fsum(
        count * (-log(probabilities[event]) if probabilities[event] else float("inf"))
        for event, count in zip(EVENTS, counts, strict=True)
        if count
    ) / sum(counts)


def choose_weight(
    markov: MarkovAdapter, pcfg: PCFGAdapter, validation: tuple[int, ...]
) -> tuple[float, list[float]]:
    losses = [mean_log_loss(log_linear(pcfg, markov, weight), validation) for weight in WEIGHTS]
    best = min(range(len(WEIGHTS)), key=lambda index: (losses[index], abs(index - 5), index))
    return WEIGHTS[best], losses


def run_fixture() -> dict:
    sources = {}
    for source, counts in TRAIN.items():
        markov, pcfg = fit_local_baselines(counts)
        weight, losses = choose_weight(markov, pcfg, VALIDATION[source])
        models = distributions(markov, pcfg, weight)
        sources[source] = {
            "selected_weight": weight,
            "validation_loss_by_weight": dict(zip(map(str, WEIGHTS), map(round_loss, losses), strict=True)),
            "evaluation_log_loss": {
                name: {
                    model: round_loss(mean_log_loss(probabilities, evaluation))
                    for model, probabilities in models.items()
                }
                for name, evaluation in EVALUATION.items()
            },
        }
    return {"scope": "synthetic_binary_symbol_fixture", "metric": "mean_log_loss_nats", "sources": sources}


def round_loss(value: float) -> float:
    return round(value, 9)
