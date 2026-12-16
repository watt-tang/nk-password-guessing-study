"""CPU-only, target-independent candidate generators for the course experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/pcfg_cracker"))
from lib_trainer.omen.alphabet_lookup import AlphabetLookup
from lib_guesser.omen.input_file_io import load_rules
from lib_guesser.omen.markov_cracker import MarkovCracker
from lib_guesser.omen.optimizer import Optimizer

SOURCES = ("rockyou", "000webhost")
METHODS = ("OMEN3", "OMEN4", "LearnedAffix", "FusionEqual3")
ALPHA = re.compile(rb"[A-Za-z]+")
VALID = re.compile(rb"[ -~]{1,32}\Z")
CONFIG = {
    "OMEN3": {"ngram": 3, "alphabet": "printable ASCII 32..126", "max_length": 32, "optimizer_length": 4, "smoothing": "upstream unchanged", "score": "IP+CP+LN; no EP"},
    "OMEN4": {"ngram": 4, "alphabet": "printable ASCII 32..126", "max_length": 32, "optimizer_length": 4, "smoothing": "upstream unchanged", "score": "IP+CP+LN; no EP"},
    "LearnedAffix": {"root": "longest ASCII letter run; leftmost tie; minimum 3", "case": ["lower", "upper", "title"], "rank": "root_count * joint_prefix_case_suffix_count", "ties": "root/pattern count descending then ASCII; heap row/column", "max_length": 32},
    "FusionEqual3": {"cycle": ["PCFG_Weir_pure_c1", "OMEN4", "LearnedAffix"], "weights": [1, 1, 1], "duplicates": "retained and counted", "exclude_training": False},
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def file_hashes(directory):
    return {p.relative_to(directory).as_posix(): sha256(p) for p in sorted(Path(directory).rglob("*")) if p.is_file()}


def verify_vendor():
    vendor = ROOT / "vendor/pcfg_cracker"
    manifest = json.loads((vendor / "upstream_manifest.json").read_text(encoding="utf-8"))
    if manifest["commit"] != "b04bbdadfe8928fd1287fa73ad1aa46a297ff83a" or manifest["pretrained_rules_extracted"]:
        raise ValueError("Unexpected vendor manifest")
    for name, expected in manifest["files"].items():
        if sha256(vendor / name) != expected:
            raise ValueError(f"Upstream source differs: {name}")
    return manifest["commit"]


def records(path):
    with Path(path).open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n") or not VALID.fullmatch(line[:-1]):
                raise ValueError("Training record violates the prepared-data format")
            yield line[:-1]


def split_affix(word):
    runs = list(ALPHA.finditer(word))
    if not runs:
        return None
    run = max(runs, key=lambda match: len(match.group()))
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
    return root, (word[:run.start()], case, word[run.end():])


def product_indices(left, right):
    """Exact descending product enumeration, one heap entry per active row.

    Both count vectors must be nonincreasing. Starting row i+1 only when
    (i,0) is popped is safe because no entry in row i+1 can exceed (i,0).
    """
    if not left or not right:
        return
    heap = [(-left[0] * right[0], 0, 0)]
    while heap:
        negative, i, j = heapq.heappop(heap)
        yield i, j
        if j + 1 < len(right):
            heapq.heappush(heap, (-left[i] * right[j + 1], i, j + 1))
        if j == 0 and i + 1 < len(left):
            heapq.heappush(heap, (-left[i + 1] * right[0], i + 1, 0))


def affix_guesses(roots, patterns):
    for i, j in product_indices([r[1] for r in roots], [p[3] for p in patterns]):
        root = roots[i][0]
        prefix, case, suffix, count = patterns[j]
        if len(prefix) + len(root) + len(suffix) > 32:
            continue
        if case == "upper":
            root = root.upper()
        elif case == "title":
            root = root.capitalize()
        yield prefix + root + suffix


def write_omen(model, directory, ngram):
    directory.mkdir(parents=True)
    (directory / "config.txt").write_text(f"[training_settings]\nngram = {ngram}\nencoding = utf-8\n", encoding="utf-8", newline="\n")
    (directory / "alphabet.txt").write_text("\n".join(model.alphabet) + "\n", encoding="utf-8", newline="\n")
    for key, name in (("ip", "IP.level"), ("ep", "EP.level")):
        with (directory / name).open("w", encoding="utf-8", newline="\n") as out:
            for start, data in model.grammar.items():
                out.write(f"{data[key + '_level']}\t{start}\n")
    with (directory / "CP.level").open("w", encoding="utf-8", newline="\n") as out:
        for start, data in model.grammar.items():
            for char, (level, count) in data["next_letter"].items():
                out.write(f"{level}\t{start}{char}\n")
    (directory / "LN.level").write_text("".join(f"{level}\n" for level, count in model.ln_lookup), encoding="ascii", newline="\n")


def train(method, source):
    if method == "FusionEqual3":
        raise ValueError("Fusion has no separately trained model")
    commit = verify_vendor()
    training_file = ROOT / "data/ready/train" / f"{source}.txt"
    manifest = json.loads((ROOT / "data/ready/manifest.json").read_text(encoding="utf-8"))
    training_hash = sha256(training_file)
    if training_hash != manifest["files"][f"train/{source}"]["sha256"]:
        raise ValueError("Training checksum mismatch")
    base = ROOT / "results/alternatives/models" / method / source
    metadata_file = base / "metadata.json"
    if metadata_file.exists():
        return verified_model(method, source)
    if base.exists() and any(base.iterdir()):
        raise FileExistsError(f"Model directory already exists: {base}")
    base.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = used = 0
    if method.startswith("OMEN"):
        ngram = CONFIG[method]["ngram"]
        model = AlphabetLookup("".join(map(chr, range(32, 127))), ngram, max_length=32)
        for word in records(training_file):
            rows += 1
            model.parse(word.decode("ascii"))
        used = model.ln_counter
        model.apply_smoothing()
        write_omen(model, base / "model", ngram)
        details = {"contexts": len(model.grammar), "short_records_without_transitions": rows - used, "length_table_entries": len(model.ln_lookup)}
    else:
        roots, patterns = Counter(), Counter()
        for word in records(training_file):
            rows += 1
            split = split_affix(word)
            if split is not None:
                root, pattern = split
                roots[root] += 1
                patterns[pattern] += 1
                used += 1
        ranked_roots = sorted(roots.items(), key=lambda item: (-item[1], item[0]))
        ranked_patterns = sorted(patterns.items(), key=lambda item: (-item[1], item[0]))
        model_dir = base / "model"
        model_dir.mkdir()
        save_json(model_dir / "affix.json", {"roots": [[r.decode("ascii"), c] for r, c in ranked_roots], "patterns": [[p.decode("ascii"), case, s.decode("ascii"), c] for (p, case, s), c in ranked_patterns]})
        details = {"roots": len(roots), "patterns": len(patterns), "not_modeled_records": rows - used}
    if rows != 1_000_000:
        raise ValueError(f"Expected exactly 1M training records, received {rows}")
    metadata = {"method": method, "source": source, "configuration": CONFIG[method], "upstream_commit": commit, "training_sha256": training_hash, "training_records": rows, "modeled_records": used, "details": details, "model_files": file_hashes(base / "model"), "training_seconds": time.perf_counter() - start, "implementation_sha256": sha256(__file__), "python": sys.version}
    save_json(metadata_file, metadata)
    return metadata


def verified_model(method, source):
    base = ROOT / "results/alternatives/models" / method / source
    meta = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    if meta["configuration"] != CONFIG[method] or meta["model_files"] != file_hashes(base / "model"):
        raise ValueError("Trained model bytes/configuration differ")
    manifest = json.loads((ROOT / "data/ready/manifest.json").read_text(encoding="utf-8"))
    if meta["training_sha256"] != manifest["files"][f"train/{source}"]["sha256"]:
        raise ValueError("Model training fingerprint differs")
    return meta


def generate(method, source):
    verify_vendor()
    verified_model(method, source)
    base = ROOT / "results/alternatives/models" / method / source / "model"
    if method.startswith("OMEN"):
        grammar = {}
        if not load_rules(str(base), grammar):
            raise ValueError("Failed to load OMEN rules")
        optimizer = Optimizer(max_length=4)
        for level in range(321):
            cracker = MarkovCracker(grammar, target_level=level, optimizer=optimizer)
            while (word := cracker.next_guess()) is not None:
                yield word.encode("ascii")
    elif method == "LearnedAffix":
        model = json.loads((base / "affix.json").read_text(encoding="utf-8"))
        roots = [(r.encode("ascii"), c) for r, c in model["roots"]]
        patterns = [(p.encode("ascii"), case, s.encode("ascii"), c) for p, case, s, c in model["patterns"]]
        yield from affix_guesses(roots, patterns)
    else:
        raise ValueError("Fusion is implemented by the stream runner")


def round_robin(streams):
    active = [iter(stream) for stream in streams]
    while active:
        remaining = []
        for stream in active:
            try:
                yield next(stream)
                remaining.append(stream)
            except StopIteration:
                pass
        active = remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "generate"))
    parser.add_argument("--method", choices=METHODS[:3], required=True)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--limit", type=int, default=100_000_000)
    args = parser.parse_args()
    if not 1 <= args.limit <= 100_000_000:
        parser.error("limit must be 1..100M")
    if args.action == "train":
        meta = train(args.method, args.source)
        print(json.dumps({k: meta[k] for k in ("method", "source", "training_records", "modeled_records", "details", "training_seconds")}), flush=True)
    else:
        from itertools import islice
        out = sys.stdout.buffer
        for word in islice(generate(args.method, args.source), args.limit):
            out.write(word + b"\n")


if __name__ == "__main__":
    main()
