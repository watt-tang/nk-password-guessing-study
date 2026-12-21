"""LearnedAffix candidate stream reused from the Ding Ziang branch.

The algorithm is the ``LearnedAffix`` component of FusionEqual3: split each
training password at its longest ASCII-letter run (length at least three),
lower-case the root, and represent the surrounding prefix, case pattern and
suffix as a joint affix pattern.  Roots and patterns are ordered by training
frequency and their Cartesian product is enumerated in descending count
product order.

The implementation in this file is a direct port of the pure-Python portion
of ``experiments/fusion_equal3/historical/scripts/alternative_models.py`` at
commit 21552c9.  Only the no-vendor path is needed; model serialization uses
simple UTF-8 JSON files in the experiment artifacts directory.
"""
from __future__ import annotations

import argparse
import heapq
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path


ALPS = re.compile(rb"[A-Za-z]+")
VALID = re.compile(rb"[ -~]{1,32}\Z")
ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).resolve().parent / "artifacts" / "affix"


def split_affix(word: bytes):
    matches = list(ALPS.finditer(word))
    if not matches:
        return None
    run = max(matches, key=lambda match: len(match.group()))
    raw = run.group()
    if len(raw) < 3:
        return None
    root = raw.lower()
    if raw == root:
        case = "lower"
    elif raw == root.upper():
        case = "upper"
    elif raw == root.capitalize():
        case = "title"
    else:
        return None
    return root, (word[: run.start()], case, word[run.end() :])


def train(source: str) -> dict:
    training = ROOT / "data" / "processed" / "train" / f"{source}_train.txt"
    roots: Counter = Counter()
    patterns: Counter = Counter()
    rows = used = 0
    with training.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n") or not VALID.fullmatch(line[:-1]):
                raise ValueError("training record violates prepared format")
            word = line[:-1]
            rows += 1
            split = split_affix(word)
            if split is not None:
                root, pattern = split
                roots[root] += 1
                patterns[pattern] += 1
                used += 1
    ranked_roots = sorted(roots.items(), key=lambda item: (-item[1], item[0]))
    ranked_patterns = sorted(patterns.items(), key=lambda item: (-item[1], item[0]))
    ART.mkdir(parents=True, exist_ok=True)
    model = {
        "schema": 1,
        "method": "LearnedAffix",
        "source": source,
        "training_records": rows,
        "modeled_records": used,
        "roots": [[r.decode("ascii"), c] for r, c in ranked_roots],
        "patterns": [
            [p.decode("ascii"), case, s.decode("ascii"), c]
            for (p, case, s), c in ranked_patterns
        ],
    }
    target = ART / f"{source}_affix.json"
    temporary = target.with_suffix(".json.part")
    temporary.write_text(
        json.dumps(model, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return {"source": source, "roots": len(roots), "patterns": len(patterns),
            "modeled_records": used, "path": str(target)}


def load_model(source: str):
    data = json.loads((ART / f"{source}_affix.json").read_text(encoding="utf-8"))
    roots = [(r.encode("ascii"), c) for r, c in data["roots"]]
    patterns = [(p.encode("ascii"), case, s.encode("ascii"), c)
                for p, case, s, c in data["patterns"]]
    return roots, patterns


def product_indices(left, right):
    """Exact descending product enumeration, one heap entry per active row."""
    if not left or not right:
        return
    heap = [(-left[0] * right[0], 0, 0)]
    while heap:
        _negative, i, j = heapq.heappop(heap)
        yield i, j
        if j + 1 < len(right):
            heapq.heappush(heap, (-left[i] * right[j + 1], i, j + 1))
        if j == 0 and i + 1 < len(left):
            heapq.heappush(heap, (-left[i + 1] * right[0], i + 1, 0))


def affix_guesses(roots, patterns):
    for i, j in product_indices([r[1] for r in roots], [p[3] for p in patterns]):
        root = roots[i][0]
        prefix, case, suffix, _count = patterns[j]
        if len(prefix) + len(root) + len(suffix) > 32:
            continue
        if case == "upper":
            root = root.upper()
        elif case == "title":
            root = root.capitalize()
        yield prefix + root + suffix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "generate"))
    parser.add_argument("--source", choices=("rockyou", "000webhost"), required=True)
    parser.add_argument("--limit", type=int, default=1_000_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        print(json.dumps(train(args.source)), flush=True)
        return
    roots, patterns = load_model(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    started = time.perf_counter()
    with args.output.open("wb", buffering=1024 * 1024) as output:
        for word in affix_guesses(roots, patterns):
            output.write(word + b"\n")
            count += 1
            if count >= args.limit:
                break
    print(f"wrote {count} candidates in {time.perf_counter() - started:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
