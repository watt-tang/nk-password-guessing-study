"""在固定符号空间中使用 NLTK 的 Lidstone 概率估计。"""

from math import isfinite

from nltk.probability import FreqDist, LidstoneProbDist

from .probability import EVENTS


def validate_counts(counts: tuple[int, ...]) -> None:
    if len(counts) != len(EVENTS) or any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("样本必须是 16 个非负整数频数")


def validate_smoothing(gamma: float, strength: float) -> None:
    if not isfinite(gamma) or gamma <= 0:
        raise ValueError("Lidstone 平滑参数必须为正且有限")
    if not isfinite(strength) or strength < 0:
        raise ValueError("回退或收缩强度必须非负且有限")


def lidstone(counts: list[int], gamma: float) -> tuple[float, ...]:
    probabilities = LidstoneProbDist(FreqDist(dict(enumerate(counts))), gamma, bins=len(counts))
    return tuple(probabilities.prob(index) for index in range(len(counts)))
