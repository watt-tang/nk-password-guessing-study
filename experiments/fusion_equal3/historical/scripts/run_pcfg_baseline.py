"""Train and evaluate the pinned PCFG baseline on the prepared course splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_guesses as evaluation

VENDOR = ROOT / "vendor/pcfg_cracker"
ENTRY = ROOT / "scripts/pcfg_vendor_entry.py"
OUT = ROOT / "results/pcfg"
COMMIT = "b04bbdadfe8928fd1287fa73ad1aa46a297ff83a"
METHOD = "PCFG_Weir_pure_c1"
CONFIG = {"coverage": 1.0, "encoding": "utf-8", "skip_brute": False, "skip_case": False, "mode": "true_prob_order", "external_multiword_file": None, "pythonhashseed": "0", "trainer_version": "4.7", "guesser_version": "4.8"}


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def environment():
    env = os.environ.copy()
    env.update(PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    env.pop("PYTHONUNBUFFERED", None)
    return env


def verify_vendor():
    manifest = json.loads((VENDOR / "upstream_manifest.json").read_text(encoding="utf-8"))
    if manifest["commit"] != COMMIT or manifest["pretrained_rules_extracted"]:
        raise ValueError("Unexpected PCFG source manifest")
    for name, expected in manifest["files"].items():
        if digest(VENDOR / name) != expected:
            raise ValueError(f"Pinned source was modified: {name}")
    return manifest


def rule_name(source):
    return "Course_" + source + "_seed20261106_c1"


def rules_digest(directory):
    hashes = {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    combined = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return combined, hashes


def training(source):
    verify_vendor()
    path = ROOT / "data/ready/train" / f"{source}.txt"
    data_manifest = json.loads((ROOT / "data/ready/manifest.json").read_text(encoding="utf-8"))
    file_hash = digest(path)
    if file_hash != data_manifest["files"][f"train/{source}"]["sha256"]:
        raise ValueError("Training data checksum mismatch")
    directory = VENDOR / "Rules" / rule_name(source)
    metadata_path = OUT / "training" / f"{source}.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["training_sha256"] == file_hash and metadata["configuration"] == CONFIG and metadata["rules_sha256"] == rules_digest(directory)[0]:
            print(f"Reusing verified rules: {source}", flush=True)
            return metadata
        raise ValueError("Existing training metadata/model differs")
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Rules directory already exists without verified metadata: {directory}")
    log_path = OUT / "training" / f"{source}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(ENTRY), "trainer", "--training", str(path), "--rule", rule_name(source), "--encoding", "utf-8", "--coverage", "1.0", "--comments", "Course baseline; independent 1M training; no external training words; no OMEN guessing"]
    print(f"Training {source} on exactly 1,000,000 records; log: {log_path}", flush=True)
    start = time.perf_counter()
    with log_path.open("wb") as log:
        completed = subprocess.run(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - start
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    valid = re.search(r"Number of Valid Passwords:\s*(\d+)", log_text)
    encoding_errors = re.search(r"Number of Encoding Errors Found in Training Set:\s*(\d+)", log_text)
    if completed.returncode or not valid or int(valid.group(1)) != 1_000_000 or not encoding_errors or int(encoding_errors.group(1)) or not (directory / "config.ini").exists() or not (directory / "Grammar/grammar.txt").exists():
        raise RuntimeError(f"PCFG training failed validation; see {log_path}")
    model_hash, files = rules_digest(directory)
    metadata = {"source": source, "method": METHOD, "upstream_commit": COMMIT, "configuration": CONFIG, "training_file": str(path), "training_sha256": file_hash, "valid_training_records": int(valid.group(1)), "encoding_errors": 0, "rules_directory": str(directory), "rules_sha256": model_hash, "rule_file_sha256": files, "elapsed_seconds": elapsed, "command": command, "python_version": sys.version, "trainer_log": str(log_path)}
    save_json(metadata_path, metadata)
    print(json.dumps({"source": source, "training_complete": True, "valid_records": int(valid.group(1)), "elapsed_seconds": round(elapsed, 2), "rules_sha256": model_hash}), flush=True)
    return metadata


class TeeReader:
    def __init__(self, reader, output):
        self.reader = reader
        self.output = output

    def readline(self, maximum=-1):
        line = self.reader.readline(maximum)
        self.output.write(line)
        return line


def generate_evaluate(source, budget, run_name):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", run_name):
        raise ValueError("Run name must contain only letters, digits, '-' or '_'")
    verify_vendor()
    metadata_path = OUT / "training" / f"{source}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    previous_config = dict(CONFIG, skip_brute=True)
    if metadata["configuration"] == previous_config:
        metadata["configuration"] = CONFIG
        metadata["compatibility_note"] = "coverage=1 already removes Markov bases; omit redundant --skip_brute to avoid upstream no-M file-pointer bug. Training/model bytes are unchanged."
        save_json(metadata_path, metadata)
    if metadata["configuration"] != CONFIG or rules_digest(Path(metadata["rules_directory"]))[0] != metadata["rules_sha256"]:
        raise ValueError("Trained ruleset checksum/configuration mismatch")
    with (Path(metadata["rules_directory"]) / "Grammar/grammar.txt").open(encoding="utf-8") as grammar:
        structures = [line.partition("\t")[0] for line in grammar]
    if not structures or any("M" in structure for structure in structures):
        raise ValueError("Pure PCFG baseline requires a nonempty grammar with no Markov bases")
    result_dir = OUT / run_name / source
    result_dir.parent.mkdir(parents=True, exist_ok=True)
    if result_dir.exists() and any(result_dir.iterdir()):
        raise FileExistsError(f"Result already exists: {result_dir}")
    guess_dir = OUT / "guesses"
    guess_dir.mkdir(parents=True, exist_ok=True)
    guess_file = guess_dir / f"{source}_{run_name}.txt"
    partial_file = guess_file.with_suffix(".txt.part")
    if guess_file.exists() or partial_file.exists():
        raise FileExistsError(f"Guess output already exists: {guess_file}")
    generator_log = OUT / run_name / f"{source}_generator.log"
    state_file = OUT / run_name / f"{source}_status.json"
    command = [sys.executable, str(ENTRY), "guesser", "--rule", rule_name(source), "--session", f"course_{source}_{run_name}", "--limit", str(budget), "--mode", "true_prob_order"]
    targets = evaluation.load_targets(ROOT / "data/ready/test")
    state = {"source": source, "method": METHOD, "upstream_commit": COMMIT, "configuration": CONFIG, "budget": budget, "rules_sha256": metadata["rules_sha256"], "generator_entry_sha256": digest(ENTRY), "runner_sha256": digest(__file__), "stdout_policy": "Banner to stderr; unfiltered ordered guesses in UTF-8/LF", "command": command, "guess_file": str(guess_file), "generator_log": str(generator_log), "state": "running"}
    save_json(state_file, state)
    print(f"Generating and evaluating {source}: {budget:,} guesses ({run_name})", flush=True)
    start = time.perf_counter()
    process = None
    try:
        with generator_log.open("wb") as log, partial_file.open("wb", buffering=1024 * 1024) as guesses:
            # Keep stdin open: upstream's interactive status thread treats EOF
            # as a request to stop. No interactive window or keystroke is used.
            process = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
            state["generator_pid"] = process.pid
            save_json(state_file, state)
            result = evaluation.evaluate_stream(TeeReader(process.stdout, guesses), targets, method=METHOD, training_source=source, max_guesses=budget, progress_every=1_000_000, input_info={"source": str(guess_file), "compression": "none", "generator_commit": COMMIT, "rules_sha256": metadata["rules_sha256"]})
            extra = process.stdout.read(1)
            if extra:
                raise RuntimeError("Upstream generator emitted more than its requested limit")
            returncode = process.wait(timeout=30)
            guesses.flush()
        if returncode or result["input"]["guesses_evaluated"] != budget or result["input"]["invalid_guesses"]:
            raise RuntimeError(f"Generator did not produce the exact valid budget: returncode={returncode}, received={result['input']['guesses_evaluated']}, invalid={result['input']['invalid_guesses']}")
        if digest(partial_file) != result["input"]["prefix_sha256"]:
            raise RuntimeError("Saved guesses differ from evaluated stream")
        partial_file.replace(guess_file)
        evaluation.write_run(result, result_dir)
        state.update(state="complete", elapsed_seconds=time.perf_counter() - start, prefix_sha256=result["input"]["prefix_sha256"], actual_guesses=result["input"]["guesses_evaluated"], result_file=str(result_dir / "result.json"), checkpoint_rates=[{"guesses": p["guesses"], "reached": p["reached"], "rates": [s["success_rate_pct"] for s in p["scenarios"]]} for p in result["checkpoints"]])
        save_json(state_file, state)
        print(json.dumps(state, ensure_ascii=False), flush=True)
    except BaseException as exc:
        state.update(state="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - start)
        save_json(state_file, state)
        raise
    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.stdin:
                process.stdin.close()
            if process.stdout:
                process.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train")
    train.add_argument("--source", choices=evaluation.TRAIN_SITES, required=True)
    generate = commands.add_parser("generate-evaluate")
    generate.add_argument("--source", choices=evaluation.TRAIN_SITES, required=True)
    generate.add_argument("--budget", type=int, default=100_000_000)
    generate.add_argument("--run-name", default="full")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Use the workspace Python 3.12 runtime")
    if args.action == "train":
        training(args.source)
    else:
        if not 1 <= args.budget <= evaluation.MAX_BUDGET:
            parser.error("Budget must be between 1 and 100,000,000")
        generate_evaluate(args.source, args.budget, args.run_name)


if __name__ == "__main__":
    main()
