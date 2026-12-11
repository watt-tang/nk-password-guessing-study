"""固定符号语法的结构先验与终结符模型。"""

from .probability import EVENTS, GROUPS, STRUCTURES, Event, Structure
from .smoothing import lidstone, validate_counts, validate_smoothing


class BinaryPCFG:
    def __init__(self, counts: tuple[int, ...], gamma: float = 1.0, pooling: float = 0.0) -> None:
        validate_counts(counts)
        validate_smoothing(gamma, pooling)
        observations = dict(zip(EVENTS, counts, strict=True))
        structure_counts = [sum(observations[event] for event in GROUPS[z]) for z in STRUCTURES]
        self._prior = dict(zip(STRUCTURES, lidstone(structure_counts, gamma), strict=True))

        pooled = [lidstone(self._slot_counts(observations, EVENTS, slot), gamma) for slot in (1, 2)]
        self._terminals: dict[Event, float] = {}
        for structure, observed in zip(STRUCTURES, structure_counts, strict=True):
            group = GROUPS[structure]
            weight = observed / (observed + pooling) if pooling else 1.0
            slots = []
            for slot, global_row in zip((1, 2), pooled, strict=True):
                local_row = lidstone(self._slot_counts(observations, group, slot), gamma)
                slots.append(tuple(
                    weight * local + (1 - weight) * background
                    for local, background in zip(local_row, global_row, strict=True)
                ))
            first, second = slots
            self._terminals.update({event: first[event[1]] * second[event[2]] for event in group})

    @staticmethod
    def _slot_counts(observations: dict[Event, int], group: tuple[Event, ...], slot: int) -> list[int]:
        result = [0, 0]
        for event in group:
            result[event[slot]] += observations[event]
        return result

    @staticmethod
    def extract_structure(event: Event) -> Structure:
        if event not in EVENTS:
            raise ValueError("序列必须是四位二元事件")
        return event[0], event[-1]

    def structure_probability(self, structure: Structure) -> float:
        return self._prior[structure]

    def terminal_probability(self, event: Event) -> float:
        return self._terminals[event]

    def sequence_probability(self, event: Event) -> float:
        return self.structure_probability(self.extract_structure(event)) * self.terminal_probability(event)
