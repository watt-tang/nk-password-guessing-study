"""联合概率内核。事件仅为固定的四位二元符号组合。"""

from collections.abc import Mapping
from itertools import product
from math import exp, fsum, isclose, isfinite, log
from typing import Protocol


type Event = tuple[int, int, int, int]
type Structure = tuple[int, int]

EVENTS = tuple(product(range(2), repeat=4))
STRUCTURES = tuple(product(range(2), repeat=2))
GROUPS = {
    structure: tuple(event for event in EVENTS if (event[0], event[-1]) == structure)
    for structure in STRUCTURES
}


class MarkovModel(Protocol):
    def sequence_probability(self, event: Event) -> float: ...


class PCFGModel(Protocol):
    def structure_probability(self, structure: Structure) -> float: ...

    def terminal_probability(self, event: Event) -> float: ...


def validate_distribution[K](probabilities: Mapping[K, float], support: tuple[K, ...]) -> None:
    if probabilities.keys() != set(support):
        raise ValueError("概率表必须正好覆盖指定事件空间")
    if any(not isfinite(value) or value < 0 for value in probabilities.values()):
        raise ValueError("概率必须是非负有限数值")
    if not isclose(fsum(probabilities.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("概率之和必须为 1")


class MarkovAdapter:
    """接收序列边缘概率 q(s)，提供结构内条件概率。"""

    def __init__(self, marginal: Mapping[Event, float]) -> None:
        validate_distribution(marginal, EVENTS)
        self.marginal = dict(marginal)
        self.conditional: dict[Event, float] = {}
        for structure, group in GROUPS.items():
            group_mass = fsum(marginal[event] for event in group)
            if group_mass == 0:
                raise ValueError(f"Markov 在结构 {structure} 上的概率为零，无法条件化")
            self.conditional.update({event: marginal[event] / group_mass for event in group})

    @classmethod
    def from_model(cls, model: MarkovModel) -> "MarkovAdapter":
        return cls({event: model.sequence_probability(event) for event in EVENTS})


class PCFGAdapter:
    """接收结构先验及终结符条件概率，保留独立 PCFG 的概率定义。"""

    def __init__(
        self, prior: Mapping[Structure, float], terminals: Mapping[Event, float]
    ) -> None:
        validate_distribution(prior, STRUCTURES)
        if terminals.keys() != set(EVENTS):
            raise ValueError("终结符概率表必须正好覆盖固定事件空间")
        for group in GROUPS.values():
            validate_distribution({event: terminals[event] for event in group}, group)
        self.prior = dict(prior)
        self.terminals = dict(terminals)

    @classmethod
    def from_model(cls, model: PCFGModel) -> "PCFGAdapter":
        return cls(
            {structure: model.structure_probability(structure) for structure in STRUCTURES},
            {event: model.terminal_probability(event) for event in EVENTS},
        )


def multiply(
    prior: Mapping[Structure, float], conditional: Mapping[Event, float]
) -> dict[Event, float]:
    """对已验证的结构先验及条件表计算联合概率。"""
    return {
        event: prior[structure] * conditional[event]
        for structure, group in GROUPS.items()
        for event in group
    }


def log_linear(
    pcfg: PCFGAdapter, markov: MarkovAdapter, weight: float
) -> dict[Event, float]:
    """在固定事件空间内将对数线性分数归一化为概率。"""
    if not 0 <= weight <= 1:
        raise ValueError("融合权重必须在 [0, 1] 内")

    log_masses = {}
    for structure, group in GROUPS.items():
        prior = pcfg.prior[structure]
        for event in group:
            conditional = markov.conditional[event]
            if weight == 0:
                log_masses[event] = log(conditional) if conditional else float("-inf")
            elif weight == 1:
                log_masses[event] = log(prior) if prior else float("-inf")
            elif prior and conditional:
                log_masses[event] = weight * log(prior) + (1 - weight) * log(conditional)
            else:
                log_masses[event] = float("-inf")

    largest = max(log_masses.values())
    masses = {event: exp(value - largest) for event, value in log_masses.items()}
    total = fsum(masses.values())
    return {event: mass / total for event, mass in masses.items()}


def distributions(
    markov: MarkovAdapter, pcfg: PCFGAdapter, weight: float
) -> dict[str, dict[Event, float]]:
    uniform_prior = dict.fromkeys(STRUCTURES, 1 / len(STRUCTURES))
    uniform_terminals = {event: 1 / len(group) for group in GROUPS.values() for event in group}
    return {
        "local_markov": dict(markov.marginal),
        "local_pcfg": multiply(pcfg.prior, pcfg.terminals),
        "product": multiply(pcfg.prior, markov.conditional),
        "log_linear": log_linear(pcfg, markov, weight),
        "without_pcfg": multiply(uniform_prior, markov.conditional),
        "without_markov": multiply(pcfg.prior, uniform_terminals),
    }
