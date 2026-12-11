"""Position-conditioned PCFG. Generation/training never read test passwords."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
VENDOR = HERE / "vendor/pcfg_cracker"
ARTIFACTS = HERE / "artifacts"
COMMIT = "b04bbdadfe8928fd1287fa73ad1aa46a297ff83a"
METHODS = ("PCFG_Weir_pure_c1", "PCFG_Position", "PCFG_Position_Backoff")
TAU = 1000
sys.path.insert(0, str(VENDOR))
from lib_guesser.grammar_io import load_grammar
from lib_guesser.pcfg_grammar import PcfgGrammar
from lib_guesser.priority_queue import PcfgQueue
from lib_trainer.detection_rules.multiword_detector import MultiWordDetector
from lib_trainer.detection_rules.keyboard_walk import detect_keyboard_walk
from lib_trainer.detection_rules.email_detection import email_detection
from lib_trainer.detection_rules.website_detection import website_detection
from lib_trainer.detection_rules.year_detection import year_detection
from lib_trainer.detection_rules.context_sensitive_detection import context_sensitive_detection
from lib_trainer.detection_rules.alpha_detection import alpha_detection
from lib_trainer.detection_rules.digit_detection import digit_detection
from lib_trainer.detection_rules.other_detection import other_detection
from lib_trainer.base_structure import base_structure_creation


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def peak_memory_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(key, ctypes.c_size_t) for key in ("peak_working_set", "working_set", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]
        value = Counters(); value.cb = ctypes.sizeof(value)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
            return value.peak_working_set
        return None
    import resource
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size if sys.platform == "darwin" else size * 1024


def verify_vendor():
    meta = json.loads((VENDOR / "upstream_manifest.json").read_text(encoding="utf-8"))
    assert meta["commit"] == COMMIT and not meta["pretrained_rules_extracted"]
    for name, expected in meta["files"].items():
        if sha256(VENDOR / name) != expected:
            raise ValueError(f"Pinned upstream file changed: {name}")


def training_path(source):
    return REPO / "data/processed/train" / f"{source}_train.txt"


def rules_path(source):
    return VENDOR / "Rules" / f"Course_{source}_seed20261106_c1"


def records(source):
    with training_path(source).open("rb") as stream:
        for line in stream:
            if not re.fullmatch(rb"[ -~]{1,32}\n", line):
                raise ValueError("Invalid prepared training record")
            yield line[:-1].decode("ascii")


def parse_sections(word, multiword):
    """Same ordered detection passes as the pinned upstream training parser."""
    sections, walks, keyboards = detect_keyboard_walk(word)
    email_detection(sections)
    website_detection(sections)
    year_detection(sections)
    context_sensitive_detection(sections)
    alpha_detection(sections, multiword)
    digit_detection(sections)
    other_detection(sections)
    joined = "".join(text for text, kind in sections)
    # Upstream normalizes some W/E sections, which its trawling grammar
    # excludes. Preserve that behavior; supported outputs remain lossless.
    if any(kind[0] in ("W", "E") for text, kind in sections):
        assert joined.lower() == word.lower()
    else:
        assert joined == word
    return sections


def position(index, size):
    if size == 1:
        return "whole"
    return "prefix" if index == 0 else ("suffix" if index == size - 1 else "middle")


def distribution(global_probs, context, method):
    """Return normalized probabilities over explicitly enumerable terminals."""
    if method == METHODS[0] or not context:
        return dict(global_probs)
    total = sum(context.values())
    if method == METHODS[1]:
        return {word: context[word] / total for word in global_probs if context.get(word, 0)}
    if method != METHODS[2]:
        raise ValueError("Unknown PCFG method")
    return {word: (context.get(word, 0) + TAU * probability) / (total + TAU) for word, probability in global_probs.items()}


def grouped_table(probabilities):
    # Stable sort retains upstream terminal order inside equal-probability bins.
    values = sorted(probabilities, key=lambda word: -probabilities[word])
    groups = []
    for word in values:
        probability = probabilities[word]
        if probability <= 0:
            continue
        if groups and groups[-1]["prob"] == probability:
            groups[-1]["values"].append(word)
        else:
            groups.append({"prob": probability, "values": [word]})
    if not math.isclose(sum(group["prob"] * len(group["values"]) for group in groups), 1, abs_tol=1e-8):
        raise ValueError("Terminal probabilities are not normalized")
    return groups


def flatten(table):
    return {word: group["prob"] for group in table for word in group["values"]}


def load_base(source):
    metadata_path = ARTIFACTS / "baseline" / f"{source}_original_training.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sha256(training_path(source)) != metadata["training_sha256"]:
        raise ValueError("Baseline training checksum mismatch")
    for name, expected in metadata["rule_file_sha256"].items():
        if sha256(rules_path(source) / name) != expected:
            raise ValueError(f"Baseline rule file differs: {name}")
    grammar, base, info = load_grammar(f"Course_{source}_seed20261106_c1", str(rules_path(source)), "4.8", False, False, "Grammar")
    if not base or any(key.startswith("M") for row in base for key in row["replacements"]):
        raise ValueError("The baseline must be a nonempty pure PCFG")
    return grammar, base, info


def augment_grammar(grammar, base, contexts, method):
    for row in base:
        physical = [key for key in row["replacements"] if not key.startswith("C")]
        index = 0
        for i, key in enumerate(row["replacements"]):
            if key.startswith("C"):
                continue
            location = position(index, len(physical)); index += 1
            if key[0] not in ("D", "Y") or location == "whole":
                continue
            alias = f"{key}@{location}"
            if alias not in grammar:
                grammar[alias] = grouped_table(distribution(flatten(grammar[key]), contexts.get(alias), method))
            row["replacements"][i] = alias


def export_multiword(detector):
    result = []
    stack = [(detector.lookup, "")]
    while stack:
        node, prefix = stack.pop()
        if "count" in node:
            result.append([prefix, node["count"]])
        for letter, child in node.items():
            if letter != "count":
                stack.append((child, prefix + letter))
    return sorted(result)


def restore_multiword(words):
    detector = MultiWordDetector(threshold=5, min_len=4, max_len=21)
    for word, count in words:
        node = detector.lookup
        for letter in word:
            node = node.setdefault(letter, {})
        node["count"] = count
    return detector


def train_position(source):
    verify_vendor()
    manifest = json.loads((REPO / "reports/dataset_manifest.json").read_text(encoding="utf-8"))
    expected = manifest["outputs"][f"data/processed/train/{source}_train.txt"]["sha256"]
    if sha256(training_path(source)) != expected:
        raise ValueError("Training hash differs from team manifest")
    target = ARTIFACTS / "position" / source
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(target)
    start = time.perf_counter()
    multiword = MultiWordDetector(threshold=5, min_len=4, max_len=21)
    rows = 0
    for word in records(source):
        rows += 1
        multiword.train(word)
    if rows != 1_000_000:
        raise ValueError("Expected 1M training rows")
    contexts, global_counts, structures = defaultdict(Counter), defaultdict(Counter), Counter()
    for word in records(source):
        sections = parse_sections(word, multiword)
        supported, structure = base_structure_creation(sections)
        if supported:
            structures[structure] += 1
        for i, (text, kind) in enumerate(sections):
            if kind[0] in ("D", "Y"):
                global_counts[kind][text] += 1
                contexts[f"{kind}@{position(i, len(sections))}"][text] += 1
    grammar, base, info = load_base(source)
    base_probs = {"".join(key for key in row["replacements"] if not key.startswith("C")): row["prob"] for row in base}
    assert set(base_probs) == set(structures)
    for structure, count in structures.items():
        assert math.isclose(count / structures.total(), base_probs[structure], rel_tol=1e-12)
    for symbol, counts in global_counts.items():
        probs = flatten(grammar[symbol])
        assert set(probs) == set(counts)
        assert all(math.isclose(count / counts.total(), probs[word], rel_tol=1e-12) for word, count in counts.items())
    body = {"contexts": dict(contexts), "multiword_words": export_multiword(multiword)}
    save_json(target / "counts.json", body)
    stats = {"training_source": source, "training_records": rows, "training_sha256": expected, "training_seconds": time.perf_counter() - start, "peak_memory_bytes": peak_memory_bytes(), "numeric_tables": len(global_counts), "position_contexts": {key: {"occurrences": value.total(), "distinct": len(value)} for key, value in contexts.items()}, "structure_count": len(structures), "supported_records": structures.total(), "exact_baseline_structure_and_numeric_probabilities_match": True, "counts_sha256": sha256(target / "counts.json"), "model_bytes": (target / "counts.json").stat().st_size, "implementation_sha256": sha256(__file__), "tau": TAU}
    save_json(target / "metadata.json", stats)
    # Aggregate structure counts are safe to submit; no terminal strings.
    save_json(REPO / "reports/member_B/training_statistics" / f"{source}.json", {"statistics": stats, "structures": dict(structures.most_common())})
    return stats


class PositionGrammar(PcfgGrammar):
    """Use upstream enumeration with post-load, context-specific terminal keys."""
    def __init__(self, source, method):
        self.grammar, self.base, self.ruleset_info = load_base(source)
        self.encoding, self.debug = "utf-8", False
        self.rulename = source
        self.method = method
        self.source = source
        self.model = None
        if method != METHODS[0]:
            directory = ARTIFACTS / "position" / source
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            if sha256(directory / "counts.json") != metadata["counts_sha256"] or metadata["tau"] != TAU:
                raise ValueError("Position model hash/configuration mismatch")
            self.model = json.loads((directory / "counts.json").read_text(encoding="utf-8"))
            augment_grammar(self.grammar, self.base, self.model["contexts"], method)
        self._base_index = {tuple(row["replacements"]): row for row in self.base}
        self._scorer_tables = None
        self._multiword = None

    def log_prob(self, password):
        """Probability of the canonical derivation, not a sum over ambiguity."""
        if self.model is None:
            directory = ARTIFACTS / "position" / self.source
            self.model = json.loads((directory / "counts.json").read_text(encoding="utf-8"))
        if self._multiword is None:
            self._multiword = restore_multiword(self.model["multiword_words"])
            self._scorer_tables = {key: flatten(table) for key, table in self.grammar.items()}
        sections = parse_sections(password, self._multiword)
        supported, structure = base_structure_creation(sections)
        if not supported:
            return -math.inf
        # Map canonical physical sections into the same augmented grammar.
        replacements, values = [], []
        for i, (text, key) in enumerate(sections):
            location = position(i, len(sections))
            alias = f"{key}@{location}" if self.method != METHODS[0] and key[0] in ("D", "Y") and location != "whole" else key
            replacements.append(alias); values.append(text.lower() if key.startswith("A") else text)
            if key.startswith("A"):
                replacements.append("C" + key[1:]); values.append("".join("U" if c.isupper() else "L" for c in text))
        row = self._base_index.get(tuple(replacements))
        if row is None:
            return -math.inf
        probabilities = [row["prob"]] + [self._scorer_tables.get(key, {}).get(value, 0) for key, value in zip(replacements, values)]
        return sum(map(math.log, probabilities)) if all(probabilities) else -math.inf

    def score(self, password):
        return math.exp(self.log_prob(password))


def generate(source, method, limit, runtime_file):
    verify_vendor()
    loaded = time.perf_counter()
    grammar = PositionGrammar(source, method)
    load_seconds = time.perf_counter() - loaded
    count, checkpoints = 0, {}
    start = time.perf_counter()
    out = sys.stdout.buffer
    def emit(word):
        nonlocal count
        out.write(word.encode("ascii") + b"\n")
        count += 1
        if count in (1_000_000, 10_000_000, 100_000_000):
            checkpoints[str(count)] = {"generation_seconds": time.perf_counter() - start, "peak_memory_bytes": peak_memory_bytes()}
    grammar.print_guess = emit
    queue = PcfgQueue(grammar)
    previous = 1.0
    while count < limit:
        item = queue.next()
        if item is None:
            break
        if item["prob"] > previous * (1 + 1e-12):
            raise ValueError("Enumeration probability increased")
        previous = item["prob"]
        grammar.create_guesses(item["pt"], limit=limit - count)
    out.flush()
    save_json(runtime_file, {"source": source, "method": method, "model_load_seconds": load_seconds, "actual_guesses": count, "generation_seconds": time.perf_counter() - start, "peak_memory_bytes": peak_memory_bytes(), "checkpoints": checkpoints})
