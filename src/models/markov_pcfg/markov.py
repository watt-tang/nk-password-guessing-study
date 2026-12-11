"""面向固定四位二元事件的位置相关 N-gram。"""

from itertools import product
from math import fsum, log, prod

from .probability import EVENTS, Event
from .smoothing import lidstone, validate_counts, validate_smoothing


class BinaryMarkov:
    def __init__(
        self, counts: tuple[int, ...], order: int = 2, gamma: float = 1.0, backoff: float = 0.0
    ) -> None:
        validate_counts(counts)
        validate_smoothing(gamma, backoff)
        if type(order) is not int or not 1 <= order <= 4:
            raise ValueError("N-gram 阶数必须是 1 至 4 的整数")
        self.order = order

        self._probabilities = {}
        for position in range(4):
            for length in range(min(position, order - 1) + 1):
                rows = {context: [0, 0] for context in product(range(2), repeat=length)}
                for event, count in zip(EVENTS, counts, strict=True):
                    rows[event[position - length : position]][event[position]] += count

                for context, row in rows.items():
                    observed = sum(row)
                    if not context:
                        probabilities = lidstone(row, gamma)
                    else:
                        shorter = self._probabilities[position, context[1:]]
                        probabilities = shorter
                        if observed:
                            weight = observed / (observed + backoff)
                            probabilities = tuple(
                                weight * local + (1 - weight) * prior
                                for local, prior in zip(lidstone(row, gamma), shorter, strict=True)
                            )
                    self._probabilities[position, context] = probabilities
        self._log_probabilities = {
            key: tuple(log(value) for value in probabilities)
            for key, probabilities in self._probabilities.items()
        }

    @property
    def cached_contexts(self) -> int:
        return len(self._probabilities)

    def conditional_probability(self, prefix: tuple[int, ...], symbol: int) -> float:
        if len(prefix) >= 4 or any(type(bit) is not int or bit not in (0, 1) for bit in (*prefix, symbol)):
            raise ValueError("条件查询需要不到四位的二元前缀和一个二元符号")
        position = len(prefix)
        return self._probabilities[position, prefix[max(0, position - self.order + 1) :]][symbol]

    def sequence_probability(self, event: Event) -> float:
        if event not in EVENTS:
            raise ValueError("序列必须是四位二元事件")
        return prod(
            self._probabilities[index, event[max(0, index - self.order + 1) : index]][bit]
            for index, bit in enumerate(event)
        )

    def sequence_log_probability(self, event: Event) -> float:
        if event not in EVENTS:
            raise ValueError("序列必须是四位二元事件")
        return fsum(
            self._log_probabilities[index, event[max(0, index - self.order + 1) : index]][bit]
            for index, bit in enumerate(event)
        )
