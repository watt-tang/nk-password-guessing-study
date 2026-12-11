"""Closed-vocabulary Markov-PCFG model for the course password benchmark.

Passwords are parsed into maximal runs of lowercase, uppercase, digit and
other printable-ASCII characters. The PCFG supplies the run-structure prior;
the terminal model is a normalized geometric interpolation between empirical
PCFG terminal frequencies and a character Markov model inside each run.
"""

from __future__ import annotations

import math
import random
import struct
from collections import Counter, defaultdict
from pathlib import Path


CLASS_NAMES = ("L", "U", "D", "S")
ALPHABETS = (
    "abcdefghijklmnopqrstuvwxyz",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "0123456789",
    " !\"#$%&'()*+,-./:;<=>?@[\\]^_" + chr(96) + "{|}~",
)
MAX_ORDER = 4
SMOOTHING = 0.5
BACKOFF_STRENGTH = 8.0
STRUCTURE_SMOOTHING = 0.5
MARKOV_BEAM_WIDTH = 0
LAMBDA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def character_class(char: str) -> int:
    code = ord(char)
    if 97 <= code <= 122:
        return 0
    if 65 <= code <= 90:
        return 1
    if 48 <= code <= 57:
        return 2
    if 32 <= code <= 126:
        return 3
    raise ValueError("password must contain printable ASCII only")


def parse_password(password: str):
    if not password or len(password) > 32:
        raise ValueError("password length must be between 1 and 32")
    if any(ord(char) < 32 or ord(char) > 126 for char in password):
        raise ValueError("password must contain printable ASCII only")

    segments: list[str] = []
    keys: list[tuple[int, int]] = []
    start = 0
    current = character_class(password[0])
    for index in range(1, len(password)):
        next_class = character_class(password[index])
        if next_class != current:
            segment = password[start:index]
            segments.append(segment)
            keys.append((current, len(segment)))
            start = index
            current = next_class
    segment = password[start:]
    segments.append(segment)
    keys.append((current, len(segment)))
    return tuple(keys), tuple(segments)


def read_records(path: Path) -> list[str]:
    records = []
    with path.open("r", encoding="ascii", newline="") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.endswith("\n"):
                raise ValueError(f"{path} line {line_number} has no final LF")
            password = line[:-1]
            parse_password(password)
            records.append(password)
    return records


def build_stats(records: list[str]) -> dict:
    structure_counts: Counter = Counter()
    segment_counts: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for password in records:
        keys, segments = parse_password(password)
        structure_counts[keys] += 1
        for key, segment in zip(keys, segments, strict=True):
            segment_counts[key][segment] += 1
    return {
        "record_count": len(records),
        "structure_counts": structure_counts,
        "segment_counts": dict(segment_counts),
    }


def build_ngram_counts(segment_counts: dict) -> tuple[list[dict], list[dict]]:
    counts = [defaultdict(Counter) for _ in range(MAX_ORDER)]
    totals = [defaultdict(int) for _ in range(MAX_ORDER)]
    for (class_id, _length), vocabulary in segment_counts.items():
        for segment, frequency in vocabulary.items():
            for position, char in enumerate(segment):
                for context_length in range(MAX_ORDER):
                    if position >= context_length:
                        context = segment[position - context_length : position]
                    else:
                        context = "\0" * (context_length - position) + segment[:position]
                    key = (class_id, context)
                    counts[context_length][key][char] += frequency
                    totals[context_length][key] += frequency
    return counts, totals


def _logsumexp(values) -> float:
    largest = max(values)
    return largest + math.log(math.fsum(math.exp(value - largest) for value in values))


def build_component_logs(
    stats: dict,
    order: int,
    ngram_counts,
    ngram_totals,
    beam_width: int = 0,
) -> dict:
    if not 1 <= order <= MAX_ORDER:
        raise ValueError("Markov order must be between 1 and 4")

    cache: dict[tuple[int, str, str], float] = {}

    def conditional_probability(class_id: int, context: str, char: str) -> float:
        cache_key = (class_id, context, char)
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        context_length = len(context)
        row_key = (class_id, context)
        row = ngram_counts[context_length].get(row_key, {})
        total = ngram_totals[context_length].get(row_key, 0)
        alphabet_size = len(ALPHABETS[class_id])
        local = (row.get(char, 0) + SMOOTHING) / (
            total + SMOOTHING * alphabet_size
        )

        if context_length == 0:
            probability = local
        else:
            weight = (
                total / (total + BACKOFF_STRENGTH)
                if BACKOFF_STRENGTH
                else 1.0
            )
            probability = weight * local + (1.0 - weight) * conditional_probability(
                class_id, context[1:], char
            )
        cache[cache_key] = probability
        return probability

    beam_logs = {}
    if beam_width:
        for class_id, alphabet in enumerate(ALPHABETS):
            class_lengths = [
                length
                for candidate_class, length in stats["segment_counts"]
                if candidate_class == class_id
            ]
            if not class_lengths:
                continue
            maximum_length = max(class_lengths)
            beam = [("", 0.0)]
            for length in range(1, maximum_length + 1):
                expanded = []
                for prefix, prefix_log_probability in beam:
                    if order == 1:
                        context = ""
                    elif len(prefix) >= order - 1:
                        context = prefix[-(order - 1) :]
                    else:
                        context = "\0" * (order - 1 - len(prefix)) + prefix
                    for char in alphabet:
                        score = prefix_log_probability + math.log(
                            conditional_probability(class_id, context, char)
                        )
                        expanded.append((prefix + char, score))
                expanded.sort(key=lambda item: (-item[1], item[0]))
                beam = expanded[:beam_width]
                key = (class_id, length)
                if key in stats["segment_counts"]:
                    beam_logs[key] = dict(beam)

    result = {}
    for key, vocabulary in stats["segment_counts"].items():
        class_id, _length = key
        total = sum(vocabulary.values())
        expanded_vocabulary = set(vocabulary)
        expanded_vocabulary.update(beam_logs.get(key, ()))
        vocab_size = len(expanded_vocabulary)
        pcfg_logs = {
            segment: math.log(
                (vocabulary.get(segment, 0) + SMOOTHING)
                / (total + SMOOTHING * vocab_size)
            )
            for segment in expanded_vocabulary
        }

        raw_markov_logs = dict(beam_logs.get(key, {}))
        for segment in expanded_vocabulary.difference(raw_markov_logs):
            log_probability = 0.0
            for position, char in enumerate(segment):
                context = (
                    segment[position - order + 1 : position]
                    if position >= order - 1
                        else "\0" * (order - 1 - position) + segment[:position]
                )
                log_probability += math.log(
                    conditional_probability(class_id, context, char)
                )
            raw_markov_logs[segment] = log_probability

        normalizer = _logsumexp(raw_markov_logs.values())
        markov_logs = {
            segment: value - normalizer
            for segment, value in raw_markov_logs.items()
        }
        result[key] = {"pcfg": pcfg_logs, "markov": markov_logs}
    return result


def fuse_component_logs(component_logs: dict, markov_weight: float) -> dict:
    if not 0.0 <= markov_weight <= 1.0:
        raise ValueError("Markov fusion weight must be in [0, 1]")
    fused = {}
    for key, components in component_logs.items():
        raw = {
            segment: (
                markov_weight * components["markov"][segment]
                + (1.0 - markov_weight) * components["pcfg"][segment]
            )
            for segment in components["pcfg"]
        }
        normalizer = _logsumexp(raw.values())
        fused[key] = {segment: value - normalizer for segment, value in raw.items()}
    return fused


def structure_log_probabilities(stats: dict) -> dict:
    counts = stats["structure_counts"]
    denominator = stats["record_count"] + STRUCTURE_SMOOTHING * len(counts)
    return {
        structure: math.log((count + STRUCTURE_SMOOTHING) / denominator)
        for structure, count in counts.items()
    }


def evaluate_records(records, stats: dict, terminal_logs: dict) -> dict:
    structure_logs = structure_log_probabilities(stats)
    total = 0
    covered = 0
    negative_log_likelihood = 0.0
    for password in records:
        total += 1
        keys, segments = parse_password(password)
        structure_log = structure_logs.get(keys)
        if structure_log is None:
            continue
        score = structure_log
        supported = True
        for key, segment in zip(keys, segments, strict=True):
            segment_log = terminal_logs.get(key, {}).get(segment)
            if segment_log is None:
                supported = False
                break
            score += segment_log
        if supported:
            covered += 1
            negative_log_likelihood -= score
    return {
        "records": total,
        "supported_records": covered,
        "coverage_pct": 100.0 * covered / total if total else 0.0,
        "mean_nll_supported": (
            negative_log_likelihood / covered if covered else None
        ),
    }


def select_hyperparameters(
    records: list[str],
    seed: int,
    beam_width: int = MARKOV_BEAM_WIDTH,
) -> dict:
    # Keep every occurrence of a password on the same side of the split.
    # This prevents an exact duplicate from leaking into both fit and validation.
    frequencies = Counter(records)
    unique_passwords = list(frequencies)
    random.Random(seed).shuffle(unique_passwords)
    validation_target = max(1, len(records) // 10)
    validation_passwords = set()
    validation_count = 0
    for password in unique_passwords:
        if validation_count >= validation_target:
            break
        validation_passwords.add(password)
        validation_count += frequencies[password]
    validation = [
        password for password in records if password in validation_passwords
    ]
    fitting = [
        password for password in records if password not in validation_passwords
    ]

    stats = build_stats(fitting)
    ngram_counts, ngram_totals = build_ngram_counts(stats["segment_counts"])
    grid = []
    best = None
    for order in range(1, MAX_ORDER + 1):
        components = build_component_logs(
            stats,
            order,
            ngram_counts,
            ngram_totals,
            beam_width=beam_width,
        )
        for markov_weight in LAMBDA_GRID:
            terminal_logs = fuse_component_logs(components, markov_weight)
            metrics = evaluate_records(validation, stats, terminal_logs)
            row = {
                "order": order,
                "markov_weight": markov_weight,
                **metrics,
            }
            grid.append(row)
            if metrics["mean_nll_supported"] is not None:
                key = (
                    metrics["mean_nll_supported"],
                    order,
                    abs(markov_weight - 0.5),
                    markov_weight,
                )
                if best is None or key < best[0]:
                    best = (key, row)
        del components

    if best is None:
        raise RuntimeError("no validation password was supported by the fitted model")
    selected = best[1]
    return {
        "seed": seed,
        "validation_fraction": 0.1,
        "validation_records": len(validation),
        "fitting_records": len(fitting),
        "validation_unique_passwords": len(validation_passwords),
        "selected_order": selected["order"],
        "selected_markov_weight": selected["markov_weight"],
        "markov_beam_width_per_class_length": beam_width,
        "selected_validation_nll": selected["mean_nll_supported"],
        "validation_coverage_pct": selected["coverage_pct"],
        "grid": grid,
    }


def candidate_space_size(
    stats: dict,
    terminal_logs: dict | None = None,
    cap: int = (1 << 63) - 1,
) -> int:
    total = 0
    vocab_sizes = (
        {key: len(vocabulary) for key, vocabulary in terminal_logs.items()}
        if terminal_logs is not None
        else {key: len(vocabulary) for key, vocabulary in stats["segment_counts"].items()}
    )
    for structure in stats["structure_counts"]:
        size = 1
        for key in structure:
            size *= vocab_sizes[key]
            if size >= cap:
                size = cap
                break
        total += size
        if total >= cap:
            return cap
    return total


def write_candidate_model(path: Path, stats: dict, terminal_logs: dict) -> None:
    keys = sorted(terminal_logs)
    key_ids = {key: index for index, key in enumerate(keys)}
    structure_logs = structure_log_probabilities(stats)

    with path.open("wb") as stream:
        stream.write(struct.pack("<4sI", b"MPC1", len(keys)))
        for key in keys:
            class_id, length = key
            log_probabilities = terminal_logs[key]
            ranked = sorted(
                log_probabilities,
                key=lambda segment: (-log_probabilities[segment], segment),
            )
            stream.write(struct.pack("<BBI", class_id, length, len(ranked)))
            for segment in ranked:
                stream.write(segment.encode("ascii"))
                stream.write(struct.pack("<d", log_probabilities[segment]))

        structures = sorted(stats["structure_counts"])
        stream.write(struct.pack("<I", len(structures)))
        for structure in structures:
            stream.write(
                struct.pack(
                    "<dB",
                    structure_logs[structure],
                    len(structure),
                )
            )
            for key in structure:
                stream.write(struct.pack("<H", key_ids[key]))


def describe_model(
    stats: dict,
    order: int,
    markov_weight: float,
    terminal_logs: dict | None = None,
    beam_width: int = MARKOV_BEAM_WIDTH,
) -> dict:
    observed_unique_segments = sum(
        len(vocabulary) for vocabulary in stats["segment_counts"].values()
    )
    candidate_terminal_vocabulary = (
        sum(len(vocabulary) for vocabulary in terminal_logs.values())
        if terminal_logs is not None
        else observed_unique_segments
    )
    return {
        "training_records": stats["record_count"],
        "observed_structures": len(stats["structure_counts"]),
        "segment_vocabularies": len(stats["segment_counts"]),
        "observed_unique_segments": observed_unique_segments,
        "candidate_terminal_vocabulary": candidate_terminal_vocabulary,
        "markov_generated_terminal_candidates": (
            candidate_terminal_vocabulary - observed_unique_segments
        ),
        "candidate_space_size_capped_at_2^63_minus_1": candidate_space_size(
            stats, terminal_logs
        ),
        "markov_order": order,
        "markov_beam_width_per_class_length": beam_width,
        "markov_terminal_fusion_weight": markov_weight,
        "pcfg_terminal_fusion_weight": 1.0 - markov_weight,
        "smoothing": SMOOTHING,
        "backoff_strength": BACKOFF_STRENGTH,
        "structure_smoothing": STRUCTURE_SMOOTHING,
    }
