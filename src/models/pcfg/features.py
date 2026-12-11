"""Explanatory, aggregate feature profiles. Never feeds back into generation."""
from collections import Counter, defaultdict
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model
import data_adapter
import evaluate_guesses as evaluation

REPORTS = model.REPO / "reports/member_B"
LENGTH_BINS = ((4, "1-4"), (8, "5-8"), (12, "9-12"), (16, "13-16"), (24, "17-24"), (32, "25-32"))
DEFINITIONS = {
    "length": "1-4, 5-8, 9-12, 13-16, 17-24, 25-32; ASCII characters",
    "composition": "disjoint lower/upper/mixed letters, digits, special-only, letters+digits, letters+special, digits+special, all-three; ordinary spaces are special",
    "character_structure": "maximal A(letter), D(digit), S(other printable ASCII) runs, with lengths; common across all methods/sources",
    "grammar_structure": "canonical pinned upstream parser structure; depends on the training source's learned multiword detector; explanatory B-specific view",
    "grammar_training_frequency": "frequency of the supported canonical structure in its own training source: unseen,1-4,5-49,50+; unsupported W/E structures get a separate category",
    "adjacent_character_repeat": "at least one pair of identical adjacent characters",
    "substring_repeat": "any immediately consecutive repeated unit of length >=2, at least two copies; overlaps with adjacent repeat are allowed",
    "numeric_fragment_training_frequency": "minimum global training count among D/Y fragments; no_numeric,unseen,1-4,5-49,50+; counts sum all positions, including whole",
    "numeric_context_support": "canonical D/Y fragments: no_numeric,whole_unchanged,local_observed,globally_seen_missing_local,globally_unseen; explanatory canonical path, not absolute marginal reachability",
    "rare_structure_grouping": "within each training source/test site, character_structure and grammar_structure categories with fewer than 100 targets are pooled as other_small_groups; based on denominators only, never hits",
    "denominator": "number of distinct targets in this test site and feature category, not 100000 except the all-target total",
    "use": "offline explanation only; never select generation parameters or target-specific rules from these results"
}


def frequency_bucket(count):
    return "unseen" if count == 0 else ("1-4" if count < 5 else ("5-49" if count < 50 else "50+"))


def common_features(word):
    n = len(word)
    length = next(label for upper, label in LENGTH_BINS if n <= upper)
    lower = any(97 <= c <= 122 for c in word)
    upper = any(65 <= c <= 90 for c in word)
    digits = any(48 <= c <= 57 for c in word)
    special = any(not (65 <= c <= 90 or 97 <= c <= 122 or 48 <= c <= 57) for c in word)
    letters = lower or upper
    if letters and not digits and not special:
        composition = "lower_only" if not upper else ("upper_only" if not lower else "mixed_case_letters")
    elif digits and not letters and not special:
        composition = "digits_only"
    elif special and not letters and not digits:
        composition = "special_only"
    else:
        composition = "_".join(label for flag, label in ((letters, "letters"), (digits, "digits"), (special, "special")) if flag)
    types = ["A" if 65 <= c <= 90 or 97 <= c <= 122 else ("D" if 48 <= c <= 57 else "S") for c in word]
    runs = []
    for kind in types:
        if runs and runs[-1][0] == kind:
            runs[-1][1] += 1
        else:
            runs.append([kind, 1])
    repeated = any(word[i:i + width] == word[i + width:i + 2 * width] for width in range(2, n // 2 + 1) for i in range(n - 2 * width + 1))
    return {"length": length, "composition": composition, "character_structure": "".join(f"{kind}{size}" for kind, size in runs), "adjacent_character_repeat": "yes" if any(a == b for a, b in zip(word, word[1:])) else "no", "substring_repeat": "yes" if repeated else "no"}


def compact_structure_groups(labels, group_info, denominators, minimum=100):
    remap, compact_ids, compact_info, compact_denominators = {}, {}, [], Counter()
    for old, (site, dimension, category) in enumerate(group_info):
        if dimension in ("character_structure", "grammar_structure") and denominators[old] < minimum:
            category = "other_small_groups"
        key = (site, dimension, category)
        if key not in compact_ids:
            compact_ids[key] = len(compact_info); compact_info.append(key)
        new = compact_ids[key]
        remap[old] = new
        compact_denominators[new] += denominators[old]
    for word, ids in labels.items():
        labels[word] = tuple(remap[group] for group in ids)
    return compact_info, compact_denominators


def numeric_context_support(sections, numeric, contexts):
    values = [(text, kind, model.position(i, len(sections))) for i, (text, kind) in enumerate(sections) if kind[0] in ("D", "Y")]
    if not values: return "no_numeric"
    if any(not numeric[kind].get(text, 0) for text, kind, pos in values): return "globally_unseen"
    applicable = [(text, kind, pos) for text, kind, pos in values if pos != "whole"]
    if not applicable: return "whole_unchanged"
    if any(not contexts.get(f"{kind}@{pos}", {}).get(text, 0) for text, kind, pos in applicable): return "globally_seen_missing_local"
    return "local_observed"


def labels_for_source(targets, source):
    private = json.loads((model.ARTIFACTS / "position" / source / "counts.json").read_text(encoding="utf-8"))
    detector = model.restore_multiword(private["multiword_words"])
    numeric = defaultdict(Counter)
    for key, counts in private["contexts"].items():
        numeric[key.partition("@")[0]].update(counts)
    structures = json.loads((REPORTS / "training_statistics" / f"{source}.json").read_text(encoding="utf-8"))["structures"]
    group_ids, group_info, denominators, labels = {}, [], Counter(), {}
    for word, site_index in targets["lookup"].items():
        features = common_features(word)
        sections = model.parse_sections(word.decode("ascii"), detector)
        supported, structure = model.base_structure_creation(sections)
        features["grammar_structure"] = structure if supported else "unsupported:" + structure
        features["grammar_training_frequency"] = frequency_bucket(structures.get(structure, 0)) if supported else "unsupported"
        counts = [numeric[kind].get(text, 0) for text, kind in sections if kind[0] in ("D", "Y")]
        features["numeric_fragment_training_frequency"] = frequency_bucket(min(counts)) if counts else "no_numeric"
        features["numeric_context_support"] = numeric_context_support(sections, numeric, private["contexts"])
        ids = []
        for dimension, category in features.items():
            key = (site_index, dimension, category)
            if key not in group_ids:
                group_ids[key] = len(group_info); group_info.append(key)
            group = group_ids[key]
            denominators[group] += 1
            ids.append(group)
        labels[word] = tuple(ids)
    # Pool very small structure categories for readable, bounded-size public
    # reports. This uses category sizes only and cannot affect a generator.
    group_info, denominators = compact_structure_groups(labels, group_info, denominators)
    for site in range(4):
        for dimension in ("length", "composition", "character_structure", "grammar_structure", "grammar_training_frequency", "adjacent_character_repeat", "substring_repeat", "numeric_fragment_training_frequency", "numeric_context_support"):
            assert sum(denominators[i] for i, info in enumerate(group_info) if info[:2] == (site, dimension)) == 100_000
    return labels, group_info, denominators


def profile_stream(source, method, labels, group_info, denominators, writer):
    state = json.loads((model.ARTIFACTS / "runs" / method / f"{source}.json").read_text(encoding="utf-8"))
    formal = json.loads((REPORTS / "runs" / method / source / "result.json").read_text(encoding="utf-8"))
    if state["state"] != "complete" or state["actual_guesses"] != 100_000_000:
        raise ValueError("Feature profiles require a complete formal stream")
    remaining, hits, digest, snapshots = dict(labels), Counter(), hashlib.sha256(), {}
    checkpoints = {point["guesses"]: point for point in formal["checkpoints"]}
    number = 0
    with Path(state["guess_file"]).open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            ids = remaining.pop(line[:-1], None)
            if ids is not None:
                hits.update(ids)
            if number in checkpoints:
                point = checkpoints[number]
                for site in range(4):
                    for dimension in ("length", "composition", "character_structure", "grammar_structure", "grammar_training_frequency", "adjacent_character_repeat", "substring_repeat", "numeric_fragment_training_frequency", "numeric_context_support"):
                        observed = sum(hits[i] for i, info in enumerate(group_info) if info[:2] == (site, dimension))
                        if observed != point["scenarios"][site]["hits"]:
                            raise ValueError("Grouped hits disagree with formal evaluation")
                snapshots[number] = dict(hits)
    if number != 100_000_000 or digest.hexdigest() != state["prefix_sha256"]:
        raise ValueError("Profile input byte/count audit differs")
    for budget, observed in snapshots.items():
        for group, (site, dimension, category) in enumerate(group_info):
            count, success = denominators[group], observed.get(group, 0)
            writer.writerow([method, source, evaluation.SITES[site], budget, dimension, category, count, success, success * 100 / count])
    return {"method": method, "source": source, "saved_bytes_sha256_equal": True, "all_12_site_checkpoint_totals_match": True, "groups": len(group_info)}


def wait_for_run(method, source):
    state_path = model.ARTIFACTS / "runs" / method / f"{source}.json"
    last_notice = 0.0
    while True:
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["state"] == "complete": return
            if state["state"] == "failed": raise ValueError(f"Formal run failed: {method}/{source}")
        if time.monotonic() - last_notice >= 30:
            print(f"Waiting for completed formal stream: {method}/{source}", flush=True)
            last_notice = time.monotonic()
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-runs", action="store_true", help="Prepare/profile completed streams while the final formal runs finish")
    args = parser.parse_args()
    output = REPORTS / "feature_profile.csv"
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    targets = data_adapter.load_targets()
    checks = []
    temporary = output.with_suffix(".csv.part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "training_source", "test_source", "budget", "dimension", "category", "targets", "hits", "success_rate_pct"])
        for source in ("rockyou", "000webhost"):
            print(f"Preparing explanatory labels for {source}", flush=True)
            labels, group_info, denominators = labels_for_source(targets, source)
            gc.collect()
            for method in model.METHODS:
                if args.wait_for_runs: wait_for_run(method, source)
                print(f"Profiling {method}/{source} from saved candidate bytes", flush=True)
                checks.append(profile_stream(source, method, labels, group_info, denominators, writer))
            del labels, group_info, denominators
            gc.collect()
    temporary.replace(output)
    model.save_json(REPORTS / "feature_definitions.json", DEFINITIONS)
    model.save_json(REPORTS / "feature_verification.json", {"data_fingerprint": targets["data_fingerprint"], "no_feedback_to_generators": True, "checks": checks, "elapsed_seconds": time.perf_counter() - start, "profile_process_peak_memory_bytes": model.peak_memory_bytes()})
    print("Feature profiles and independent formal-score reconstruction passed", flush=True)


if __name__ == "__main__":
    main()
