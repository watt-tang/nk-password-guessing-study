"""Open-vocabulary Markov-PCFG model for the offline course benchmark.

The terminal distribution is a proper mixture of the empirical PCFG terminal
distribution and a character-level Markov distribution over the *entire*
class/length string space.  The structure distribution is a proper mixture of
the empirical structure distribution and a length-bounded Markov grammar over
run tokens.  Candidate lists are finite top-K projections of these normalized
distributions; omitted tail mass is not renormalized onto the retained list.
"""

from __future__ import annotations

import heapq
import math
import random
import struct
from collections import Counter, defaultdict
from pathlib import Path

from .real_model import ALPHABETS, CLASS_NAMES, build_stats, parse_password

MAX_PASSWORD_LENGTH = 32
ALL_KEYS = tuple(
    (class_id, length)
    for class_id in range(len(CLASS_NAMES))
    for length in range(1, MAX_PASSWORD_LENGTH + 1)
)


def _logaddexp(left: float, right: float) -> float:
    if left == -math.inf:
        return right
    if right == -math.inf:
        return left
    largest = max(left, right)
    return largest + math.log(math.exp(left - largest) + math.exp(right - largest))


def _logsumexp(values) -> float:
    values = tuple(values)
    if not values:
        return -math.inf
    largest = max(values)
    if largest == -math.inf:
        return largest
    return largest + math.log(math.fsum(math.exp(value - largest) for value in values))


def _mixture_log_probability(
    empirical_probability: float, model_log_probability: float, model_mass: float
) -> float:
    if not 0.0 <= model_mass <= 1.0:
        raise ValueError("mixture mass must be in [0, 1]")
    empirical_log = (
        math.log1p(-model_mass) + math.log(empirical_probability)
        if model_mass < 1.0 and empirical_probability > 0.0
        else -math.inf
    )
    model_log = (
        math.log(model_mass) + model_log_probability
        if model_mass > 0.0
        else -math.inf
    )
    return _logaddexp(empirical_log, model_log)


def split_records(
    records: list[str], seed: int, validation_fraction: float = 0.1
) -> tuple[list[str], list[str]]:
    """Keep duplicate occurrences together when creating an internal holdout."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    frequencies = Counter(records)
    unique_passwords = list(frequencies)
    random.Random(seed).shuffle(unique_passwords)
    validation_target = max(1, int(len(records) * validation_fraction))
    validation_passwords: set[str] = set()
    validation_count = 0
    for password in unique_passwords:
        if validation_count >= validation_target:
            break
        validation_passwords.add(password)
        validation_count += frequencies[password]
    fitting = [password for password in records if password not in validation_passwords]
    validation = [password for password in records if password in validation_passwords]
    return fitting, validation


class CharacterNgramModel:
    """Position- and run-length-conditioned character N-gram model.

    A key-specific transition distribution is interpolated with a class-level
    transition distribution.  The latter recursively backs off through
    shorter suffix contexts.  Every transition row is normalized, so the
    resulting fixed-length string distribution sums to one over the complete
    alphabet power set, including strings absent from training.
    """

    def __init__(
        self,
        segment_counts: dict,
        order: int,
        reverse: bool = False,
        gamma: float = 0.25,
        global_backoff: float = 8.0,
        key_backoff: float = 24.0,
    ) -> None:
        if not 1 <= order <= 7:
            raise ValueError("order must be between one and seven")
        if gamma <= 0 or global_backoff < 0 or key_backoff < 0:
            raise ValueError("smoothing parameters are outside their valid range")
        self.order = order
        self.reverse = reverse
        self.gamma = gamma
        self.global_backoff = global_backoff
        self.key_backoff = key_backoff
        self.global_counts: dict[tuple[int, int, str], Counter] = defaultdict(Counter)
        self.key_counts: dict[tuple[tuple[int, int], int, str], Counter] = defaultdict(Counter)
        self.global_totals: dict[tuple[int, int, str], int] = {}
        self.key_totals: dict[tuple[tuple[int, int], int, str], int] = {}
        self._global_cache: dict[tuple[int, int, str], tuple[float, ...]] = {}
        self._key_cache: dict[tuple[tuple[int, int], int, str], tuple[float, ...]] = {}

        for key, vocabulary in segment_counts.items():
            class_id, _length = key
            for segment, frequency in vocabulary.items():
                text = segment[::-1] if reverse else segment
                for position, char in enumerate(text):
                    maximum_context = min(order - 1, position)
                    for context_length in range(maximum_context + 1):
                        context = text[position - context_length : position]
                        self.global_counts[class_id, position, context][char] += frequency
                        self.key_counts[key, position, context][char] += frequency

        self.global_totals = {
            key: sum(row.values()) for key, row in self.global_counts.items()
        }
        self.key_totals = {
            key: sum(row.values()) for key, row in self.key_counts.items()
        }

    def _global_distribution(
        self, class_id: int, position: int, context: str
    ) -> tuple[float, ...]:
        cache_key = (class_id, position, context)
        cached = self._global_cache.get(cache_key)
        if cached is not None:
            return cached

        alphabet = ALPHABETS[class_id]
        row = self.global_counts.get(cache_key)
        total = self.global_totals.get(cache_key, 0)
        if total == 0:
            if context:
                result = self._global_distribution(class_id, position, context[1:])
            else:
                result = tuple(1.0 / len(alphabet) for _ in alphabet)
        else:
            local = tuple(
                (row.get(char, 0) + self.gamma)
                / (total + self.gamma * len(alphabet))
                for char in alphabet
            )
            if context:
                backoff = self._global_distribution(class_id, position, context[1:])
                weight = total / (total + self.global_backoff)
                result = tuple(
                    weight * value + (1.0 - weight) * prior
                    for value, prior in zip(local, backoff, strict=True)
                )
            else:
                result = local

        self._global_cache[cache_key] = result
        return result

    def distribution(
        self, key: tuple[int, int], position: int, prefix: str
    ) -> tuple[float, ...]:
        class_id, _length = key
        context = prefix[-(self.order - 1) :] if self.order > 1 else ""
        cache_key = (key, position, context)
        cached = self._key_cache.get(cache_key)
        if cached is not None:
            return cached

        background = self._global_distribution(class_id, position, context)
        row = self.key_counts.get(cache_key)
        total = self.key_totals.get(cache_key, 0)
        if total == 0:
            result = background
        else:
            alphabet = ALPHABETS[class_id]
            local = tuple(
                (row.get(char, 0) + self.gamma)
                / (total + self.gamma * len(alphabet))
                for char in alphabet
            )
            weight = total / (total + self.key_backoff)
            result = tuple(
                weight * value + (1.0 - weight) * prior
                for value, prior in zip(local, background, strict=True)
            )

        # Keep the per-key cache bounded: beam search visits many distinct
        # contexts, while the shared class-level cache is much smaller.
        if len(self._key_cache) >= 100_000:
            self._key_cache.clear()
        self._key_cache[cache_key] = result
        return result

    def log_probability(self, key: tuple[int, int], segment: str) -> float:
        text = segment[::-1] if self.reverse else segment
        total = 0.0
        prefix = ""
        alphabet = ALPHABETS[key[0]]
        indices = {char: index for index, char in enumerate(alphabet)}
        for position, char in enumerate(text):
            probability = self.distribution(key, position, prefix)[indices[char]]
            total += math.log(probability)
            prefix += char
        return total

    def top_candidates(self, key: tuple[int, int], width: int) -> list[str]:
        if width <= 0:
            return []
        class_id, length = key
        alphabet = ALPHABETS[class_id]
        beam: list[tuple[str, float]] = [("", 0.0)]
        for position in range(length):
            expanded = []
            for prefix, prefix_score in beam:
                probabilities = self.distribution(key, position, prefix)
                for char, probability in zip(alphabet, probabilities, strict=True):
                    expanded.append((prefix + char, prefix_score + math.log(probability)))
            expanded.sort(key=lambda item: (-item[1], item[0]))
            beam = expanded[:width]
        if self.reverse:
            return [candidate[::-1] for candidate, _score in beam]
        return [candidate for candidate, _score in beam]


class StructureGrammar:
    """A normalized, length-bounded Markov grammar over (class, run-length)."""

    def __init__(self, structure_counts: Counter, record_count: int, smoothing: float = 0.5):
        if smoothing <= 0:
            raise ValueError("grammar smoothing must be positive")
        self.structure_counts = structure_counts
        self.record_count = record_count
        self.smoothing = smoothing
        self.valid_next = {
            key: tuple(candidate for candidate in ALL_KEYS if candidate[0] != key[0])
            for key in ALL_KEYS
        }

        start_counts: Counter = Counter()
        transition_counts: dict[tuple[int, int], Counter] = defaultdict(Counter)
        end_counts: Counter = Counter()
        for structure, frequency in structure_counts.items():
            start_counts[structure[0]] += frequency
            end_counts[structure[-1]] += frequency
            for previous, following in zip(structure, structure[1:]):
                transition_counts[previous][following] += frequency

        start_denominator = record_count + smoothing * len(ALL_KEYS)
        self.log_start = {
            key: math.log((start_counts[key] + smoothing) / start_denominator)
            for key in ALL_KEYS
        }
        self.log_end: dict[tuple[int, int], float] = {}
        self.log_transition: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}
        for previous in ALL_KEYS:
            following_keys = self.valid_next[previous]
            denominator = (
                sum(transition_counts[previous].values())
                + end_counts[previous]
                + smoothing * (len(following_keys) + 1)
            )
            self.log_end[previous] = math.log(
                (end_counts[previous] + smoothing) / denominator
            )
            for following in following_keys:
                self.log_transition[previous, following] = math.log(
                    (transition_counts[previous][following] + smoothing) / denominator
                )

        # log_forward_mass[p][r] is the probability mass of all valid
        # completions after p with at most r characters remaining.
        self.log_forward_mass: dict[tuple[int, int], float] = {}
        # log_best_completion[p][r] is the probability of the single most
        # likely completion; it supplies an admissible best-first bound.
        self.log_best_completion: dict[tuple[int, int], float] = {}
        for remaining in range(MAX_PASSWORD_LENGTH + 1):
            for previous in ALL_KEYS:
                options = [self.log_end[previous]]
                best = self.log_end[previous]
                for following in self.valid_next[previous]:
                    if following[1] > remaining:
                        continue
                    transition = self.log_transition[previous, following]
                    suffix_mass = self.log_forward_mass[
                        following, remaining - following[1]
                    ]
                    options.append(transition + suffix_mass)
                    suffix_best = self.log_best_completion[
                        following, remaining - following[1]
                    ]
                    best = max(best, transition + suffix_best)
                self.log_forward_mass[previous, remaining] = _logsumexp(options)
                self.log_best_completion[previous, remaining] = best

        self.log_normalizer = _logsumexp(
            self.log_start[key]
            + self.log_forward_mass[key, MAX_PASSWORD_LENGTH - key[1]]
            for key in ALL_KEYS
        )

    def log_probability(self, structure: tuple[tuple[int, int], ...]) -> float:
        if not structure or sum(length for _class_id, length in structure) > MAX_PASSWORD_LENGTH:
            return -math.inf
        score = self.log_start[structure[0]]
        for previous, following in zip(structure, structure[1:]):
            if previous[0] == following[0]:
                return -math.inf
            score += self.log_transition[previous, following]
        return score + self.log_end[structure[-1]] - self.log_normalizer

    def top_structures(self, width: int) -> list[tuple[tuple[tuple[int, int], ...], float]]:
        """Return exact top structures under the grammar distribution.

        Partial-prefix heap keys are the probability of their best possible
        completion, computed by dynamic programming.  A completed structure
        is emitted only when no unexpanded prefix can produce a higher score.
        """
        if width <= 0:
            return []
        heap = []
        serial = 0
        for first in ALL_KEYS:
            remaining = MAX_PASSWORD_LENGTH - first[1]
            bound = (
                self.log_start[first]
                + self.log_best_completion[first, remaining]
                - self.log_normalizer
            )
            heapq.heappush(heap, (-bound, serial, 0, (first,), remaining, self.log_start[first]))
            serial += 1

        result = []
        while heap and len(result) < width:
            negative_bound, _serial, kind, structure, remaining, raw_prefix_log = heapq.heappop(heap)
            bound = -negative_bound
            if kind == 1:
                result.append((structure, bound))
                continue

            previous = structure[-1]
            completed_log = (
                raw_prefix_log + self.log_end[previous] - self.log_normalizer
            )
            heapq.heappush(
                heap,
                (-completed_log, serial, 1, structure, remaining, raw_prefix_log),
            )
            serial += 1

            for following in self.valid_next[previous]:
                if following[1] > remaining:
                    continue
                child_remaining = remaining - following[1]
                child_raw_log = raw_prefix_log + self.log_transition[previous, following]
                child_bound = (
                    child_raw_log
                    + self.log_best_completion[following, child_remaining]
                    - self.log_normalizer
                )
                child_structure = structure + (following,)
                heapq.heappush(
                    heap,
                    (
                        -child_bound,
                        serial,
                        0,
                        child_structure,
                        child_remaining,
                        child_raw_log,
                    ),
                )
                serial += 1
        return result


def build_terminal_vocabulary(
    stats: dict,
    order: int,
    rho: float,
    forward_weight: float,
    beam_width: int,
    gamma: float = 0.25,
    global_backoff: float = 8.0,
    key_backoff: float = 24.0,
) -> dict:
    """Build a finite top-K projection of normalized open-vocabulary terminals."""
    if not 0.0 < rho <= 1.0:
        raise ValueError("rho must be in (0, 1]")
    if not 0.0 <= forward_weight <= 1.0:
        raise ValueError("forward_weight must be in [0, 1]")

    segment_counts = stats["segment_counts"]
    forward = CharacterNgramModel(
        segment_counts, order, False, gamma, global_backoff, key_backoff
    )
    reverse = CharacterNgramModel(
        segment_counts, order, True, gamma, global_backoff, key_backoff
    )
    terminal_logs = {}
    model_keys = set(ALL_KEYS)

    for key in sorted(model_keys):
        observed = segment_counts.get(key, {})
        total = sum(observed.values())
        candidates = set(observed)
        if beam_width:
            candidates.update(forward.top_candidates(key, beam_width))
            candidates.update(reverse.top_candidates(key, beam_width))

        key_logs = {}
        log_forward_weight = math.log(forward_weight) if forward_weight > 0 else -math.inf
        log_reverse_weight = math.log1p(-forward_weight) if forward_weight < 1 else -math.inf
        for segment in candidates:
            log_forward = forward.log_probability(key, segment)
            log_reverse = reverse.log_probability(key, segment)
            log_markov = _logaddexp(
                log_forward_weight + log_forward,
                log_reverse_weight + log_reverse,
            )
            empirical = observed.get(segment, 0) / total if total else 0.0
            key_logs[segment] = _mixture_log_probability(empirical, log_markov, rho)
        terminal_logs[key] = key_logs

    return terminal_logs


def build_structure_vocabulary(
    stats: dict, grammar_width: int, eta: float, smoothing: float = 0.5
) -> tuple[dict, StructureGrammar]:
    if not 0.0 < eta <= 1.0:
        raise ValueError("eta must be in (0, 1]")
    grammar = StructureGrammar(stats["structure_counts"], stats["record_count"], smoothing)
    grammar_candidates = grammar.top_structures(grammar_width)
    structures = set(stats["structure_counts"])
    structures.update(structure for structure, _log_q in grammar_candidates)
    total = stats["record_count"]
    structure_logs = {}
    for structure in structures:
        empirical = stats["structure_counts"].get(structure, 0) / total
        structure_logs[structure] = _mixture_log_probability(
            empirical, grammar.log_probability(structure), eta
        )
    return structure_logs, grammar


def evaluate_open_records(
    records: list[str],
    stats: dict,
    terminal_logs: dict,
    structure_logs: dict,
    grammar: StructureGrammar,
    rho: float,
    eta: float,
    order: int,
    forward_weight: float,
    gamma: float = 0.25,
    global_backoff: float = 8.0,
    key_backoff: float = 24.0,
    forward_model: CharacterNgramModel | None = None,
    reverse_model: CharacterNgramModel | None = None,
) -> dict:
    """Evaluate full-support probabilities and finite-list candidate coverage."""
    forward = forward_model or CharacterNgramModel(
        stats["segment_counts"], order, False, gamma, global_backoff, key_backoff
    )
    reverse = reverse_model or CharacterNgramModel(
        stats["segment_counts"], order, True, gamma, global_backoff, key_backoff
    )
    structure_counts = stats["structure_counts"]
    terminal_counts = stats["segment_counts"]
    record_count = stats["record_count"]
    terminal_totals = {key: sum(vocabulary.values()) for key, vocabulary in terminal_counts.items()}
    structure_log_cache = dict(structure_logs)
    computed_terminal_cache: dict[tuple[tuple[int, int], str], float] = {}
    total = represented = 0
    negative_log_likelihood = 0.0
    for password in records:
        total += 1
        structure, segments = parse_password(password)
        log_structure = structure_log_cache.get(structure)
        if log_structure is None:
            empirical = structure_counts.get(structure, 0) / record_count
            log_structure = _mixture_log_probability(
                empirical, grammar.log_probability(structure), eta
            )
            structure_log_cache[structure] = log_structure
        score = log_structure
        is_represented = structure in structure_logs
        for key, segment in zip(structure, segments, strict=True):
            pair = (key, segment)
            segment_log = terminal_logs.get(key, {}).get(segment)
            if segment_log is None:
                segment_log = computed_terminal_cache.get(pair)
            if segment_log is None:
                forward_log = forward.log_probability(key, segment)
                reverse_log = reverse.log_probability(key, segment)
                log_markov = _logaddexp(
                    (math.log(forward_weight) + forward_log)
                    if forward_weight > 0 else -math.inf,
                    (math.log1p(-forward_weight) + reverse_log)
                    if forward_weight < 1 else -math.inf,
                )
                vocabulary = terminal_counts.get(key, {})
                key_total = terminal_totals.get(key, 0)
                empirical = vocabulary.get(segment, 0) / key_total if key_total else 0.0
                segment_log = _mixture_log_probability(empirical, log_markov, rho)
                computed_terminal_cache[pair] = segment_log
                is_represented = False
            score += segment_log
        negative_log_likelihood -= score
        represented += is_represented
    return {
        "records": total,
        "represented_records": represented,
        "candidate_coverage_pct": 100.0 * represented / total if total else 0.0,
        "mean_nll": negative_log_likelihood / total if total else None,
    }


def select_open_hyperparameters(
    records: list[str], seed: int, validation_fraction: float = 0.1
) -> dict:
    fitting, validation = split_records(records, seed, validation_fraction)
    stats = build_stats(fitting)
    # The official test sets are deduplicated and each distinct password has
    # equal weight.  Tune the ranking distribution against the same target;
    # retain a frequency-weighted NLL as a secondary diagnostic.
    validation_record_counts = Counter(validation)
    validation_counts = Counter({password: 1 for password in validation_record_counts})
    validation_segment_counts: Counter = Counter()
    validation_structure_counts: Counter = Counter()
    for password, frequency in validation_counts.items():
        structure, segments = parse_password(password)
        validation_structure_counts[structure] += frequency
        for key, segment in zip(structure, segments, strict=True):
            validation_segment_counts[key, segment] += frequency

    grammar = StructureGrammar(stats["structure_counts"], stats["record_count"])
    structure_log_q = {
        structure: grammar.log_probability(structure)
        for structure in validation_structure_counts
    }
    structure_empirical = {
        structure: stats["structure_counts"].get(structure, 0) / stats["record_count"]
        for structure in validation_structure_counts
    }
    terminal_empirical = {}
    for (key, segment), _frequency in validation_segment_counts.items():
        vocabulary = stats["segment_counts"].get(key, {})
        denominator = sum(vocabulary.values())
        terminal_empirical[key, segment] = (
            vocabulary.get(segment, 0) / denominator if denominator else 0.0
        )

    grid = []
    best = None
    # A compact but deliberately broad grid: higher orders are the useful
    # operating region for password fragments; extreme fusion endpoints are
    # retained only as pure-component diagnostics in the older model.
    for order in (4, 5, 6, 7):
        print(f"open-vocabulary validation: fitting {order}-gram models", flush=True)
        forward = CharacterNgramModel(stats["segment_counts"], order, False)
        reverse = CharacterNgramModel(stats["segment_counts"], order, True)
        terminal_log_q = {
            (key, segment): (
                forward.log_probability(key, segment),
                reverse.log_probability(key, segment),
            )
            for key, segment in validation_segment_counts
        }
        for forward_weight in (0.25, 0.5, 0.75):
            for rho in (0.60, 0.75, 0.90, 1.00):
                terminal_log_probability = {}
                for pair, (forward_log, reverse_log) in terminal_log_q.items():
                    log_q = _logaddexp(
                        math.log(forward_weight) + forward_log
                        if forward_weight > 0 else -math.inf,
                        math.log1p(-forward_weight) + reverse_log
                        if forward_weight < 1 else -math.inf,
                    )
                    terminal_log_probability[pair] = _mixture_log_probability(
                        terminal_empirical[pair], log_q, rho
                    )
                for eta in (0.02, 0.08, 0.20):
                    unique_loss = 0.0
                    frequency_loss = 0.0
                    for password, frequency in validation_counts.items():
                        structure, segments = parse_password(password)
                        log_structure = _mixture_log_probability(
                            structure_empirical[structure], structure_log_q[structure], eta
                        )
                        score = log_structure
                        for key, segment in zip(structure, segments, strict=True):
                            score += terminal_log_probability[key, segment]
                        unique_loss -= score
                        frequency_loss -= validation_record_counts[password] * score
                    mean_nll_unique = unique_loss / len(validation_counts)
                    mean_nll_frequency = frequency_loss / len(validation)
                    row = {
                        "order": order,
                        "forward_weight": forward_weight,
                        "terminal_markov_mass": rho,
                        "structure_grammar_mass": eta,
                        "validation_nll_unique": mean_nll_unique,
                        "validation_nll_frequency_weighted": mean_nll_frequency,
                    }
                    grid.append(row)
                    key = (mean_nll_unique, order, rho, eta, forward_weight)
                    if best is None or key < best[0]:
                        best = (key, row)
        print(
            f"open-vocabulary validation: completed order={order}, "
            f"best_unique_nll={best[1]['validation_nll_unique']:.6f}",
            flush=True,
        )
        del terminal_log_q, forward, reverse

    if best is None:
        raise RuntimeError("open-vocabulary validation grid produced no model")
    selected = best[1]
    return {
        "seed": seed,
        "validation_fraction": validation_fraction,
        "fitting_records": len(fitting),
        "validation_records": len(validation),
        "validation_unique_passwords": len(validation_counts),
        "selected": selected,
        "grid": grid,
    }


def write_open_candidate_model(
    path: Path,
    terminal_logs: dict,
    structure_logs: dict,
) -> None:
    """Write the existing MPC1 wire format for the unchanged C++ enumerator."""
    keys = sorted(terminal_logs)
    key_ids = {key: index for index, key in enumerate(keys)}
    structures = sorted(structure_logs)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sI", b"MPC1", len(keys)))
        for key in keys:
            class_id, length = key
            logs = terminal_logs[key]
            ranked = sorted(logs, key=lambda segment: (-logs[segment], segment))
            stream.write(struct.pack("<BBI", class_id, length, len(ranked)))
            for segment in ranked:
                stream.write(segment.encode("ascii"))
                stream.write(struct.pack("<d", logs[segment]))

        stream.write(struct.pack("<I", len(structures)))
        for structure in structures:
            stream.write(struct.pack("<dB", structure_logs[structure], len(structure)))
            for key in structure:
                stream.write(struct.pack("<H", key_ids[key]))


def describe_open_model(
    stats: dict,
    terminal_logs: dict,
    structure_logs: dict,
    parameters: dict,
    beam_width: int,
    grammar_width: int,
) -> dict:
    observed_segments = sum(len(vocabulary) for vocabulary in stats["segment_counts"].values())
    candidate_segments = sum(len(vocabulary) for vocabulary in terminal_logs.values())
    observed_structures = len(stats["structure_counts"])
    return {
        "training_records": stats["record_count"],
        "observed_structures": observed_structures,
        "candidate_structures": len(structure_logs),
        "grammar_generated_structures": len(set(structure_logs) - set(stats["structure_counts"])),
        "observed_unique_segments": observed_segments,
        "candidate_terminal_vocabulary": candidate_segments,
        "markov_generated_terminal_candidates": candidate_segments - observed_segments,
        "markov_order": parameters["order"],
        "forward_markov_weight": parameters["forward_weight"],
        "terminal_markov_mass": parameters["terminal_markov_mass"],
        "structure_grammar_mass": parameters["structure_grammar_mass"],
        "terminal_beam_width_per_direction_and_key": beam_width,
        "structure_grammar_top_k": grammar_width,
        "candidate_space_size_capped_at_2^63_minus_1": _candidate_space_size(
            terminal_logs, structure_logs
        ),
    }


def _candidate_space_size(terminal_logs: dict, structure_logs: dict) -> int:
    cap = (1 << 63) - 1
    total = 0
    for structure in structure_logs:
        size = 1
        for key in structure:
            size *= len(terminal_logs[key])
            if size >= cap:
                size = cap
                break
        total += size
        if total >= cap:
            return cap
    return total

