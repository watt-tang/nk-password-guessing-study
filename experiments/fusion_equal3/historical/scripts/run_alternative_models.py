"""Freeze, mechanically verify, and evaluate the predeclared alternatives."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alternative_models as models
import evaluate_guesses as evaluation

ROOT = models.ROOT
OUT = ROOT / "results/alternatives"


class TeeReader:
    def __init__(self, reader, output):
        self.reader, self.output = reader, output
        self.count, self.digest, self.prefixes = 0, hashlib.sha256(), {}

    def readline(self, maximum=-1):
        line = self.reader.readline(maximum)
        if line:
            self.output.write(line)
            self.digest.update(line)
            self.count += 1
            if self.count in (1_000, 1_000_000, 10_000_000, 100_000_000):
                self.prefixes[str(self.count)] = self.digest.hexdigest()
        return line


class IteratorReader:
    def __init__(self, iterator, limit):
        self.iterator = iter(islice(iterator, limit))

    def readline(self, maximum=-1):
        return next(self.iterator, b"")


def frozen_configuration():
    plan = ROOT / "docs/plans/2026-12-11-alternative-models.md"
    config = {"methods": models.CONFIG, "models_script_sha256": models.sha256(models.__file__), "runner_script_sha256": models.sha256(__file__), "evaluator_sha256": evaluation.evaluator_hash(), "plan_sha256": models.sha256(plan), "upstream_commit": models.verify_vendor(), "budget_counting": "all emitted lines, including duplicates", "target_feedback": False}
    path = OUT / "frozen_configuration.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Experiment implementation/configuration changed after freezing")
    else:
        models.save_json(path, config)
    return config


def smoke():
    """Does not open test files or calculate any target hit rate."""
    frozen_configuration()
    path = OUT / "smoke_verification.json"
    if path.exists():
        raise FileExistsError(path)
    results = []
    for method in models.METHODS[:3]:
        for source in models.SOURCES:
            start = time.perf_counter()
            digest = hashlib.sha256()
            first, count = [], 0
            for word in islice(models.generate(method, source), 100_000):
                if not models.VALID.fullmatch(word):
                    raise ValueError("Invalid smoke output")
                count += 1
                digest.update(word + b"\n")
                if count <= 1_000:
                    first.append(word)
            elapsed = time.perf_counter() - start
            if count != 100_000 or list(islice(models.generate(method, source), 1_000)) != first:
                raise ValueError("Smoke cardinality or reproducibility failure")
            row = {"method": method, "source": source, "valid_guesses": count, "sha256": digest.hexdigest(), "seconds": elapsed, "repeat_first_1000_equal": True}
            results.append(row)
            print(json.dumps(row), flush=True)
    models.save_json(path, {"test_files_opened": False, "checks": results})


def saved_stream(method, source, budget):
    if method == "PCFG_Weir_pure_c1":
        path = ROOT / "results/pcfg/guesses" / f"{source}_full.txt"
        status = json.loads((ROOT / "results/pcfg/full" / f"{source}_status.json").read_text(encoding="utf-8"))
    else:
        path = OUT / "guesses" / method / f"{source}_{budget}.txt"
        status = json.loads((OUT / str(budget) / method / f"{source}_status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete" or status["prefix_sha256"] != models.sha256(path):
        raise ValueError(f"Unverified source stream: {method}/{source}")
    return path


def run(method, source, budget):
    config = frozen_configuration()
    result_dir = OUT / str(budget) / method / source
    state_path = result_dir.parent / f"{source}_status.json"
    if result_dir.exists() and any(result_dir.iterdir()):
        raise FileExistsError(result_dir)
    guess_file = OUT / "guesses" / method / f"{source}_{budget}.txt"
    guess_file.parent.mkdir(parents=True, exist_ok=True)
    partial = guess_file.with_suffix(".txt.part")
    if guess_file.exists() or partial.exists():
        raise FileExistsError(guess_file)
    log_path = result_dir.parent / f"{source}_generator.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    state = {"state": "running", "method": method, "source": source, "budget": budget, "configuration": models.CONFIG[method], "guess_file": str(guess_file), "frozen_configuration_sha256": models.sha256(OUT / "frozen_configuration.json")}
    process = None
    start = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if method == "FusionEqual3":
            paths = [saved_stream(name, source, budget) for name in models.CONFIG[method]["cycle"]]
            files = [stack.enter_context(path.open("rb")) for path in paths]
            reader = IteratorReader(models.round_robin(files), budget)
            state["component_files"] = [str(path) for path in paths]
        else:
            models.verified_model(method, source)
            command = [sys.executable, str(ROOT / "scripts/alternative_models.py"), "generate", "--method", method, "--source", source, "--limit", str(budget)]
            log = stack.enter_context(log_path.open("wb"))
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, cwd=ROOT)
            reader = process.stdout
            state.update(command=command, generator_pid=process.pid)
        targets = evaluation.load_targets(ROOT / "data/ready/test")
        models.save_json(state_path, state)
        print(f"Evaluating {method}/{source}: {budget:,} emitted guesses", flush=True)
        try:
            output = stack.enter_context(partial.open("wb", buffering=1024 * 1024))
            tee = TeeReader(reader, output)
            result = evaluation.evaluate_stream(tee, targets, method=method, training_source=source, max_guesses=budget, progress_every=1_000_000, input_info={"source": str(guess_file), "compression": "none", "experiment_configuration": str(OUT / "frozen_configuration.json")})
            if reader.readline(64):
                raise ValueError("Generator exceeded its declared budget")
            if process is not None and process.wait(timeout=30):
                raise RuntimeError(f"Generator failed; see {log_path}")
            if result["input"]["guesses_evaluated"] != budget or result["input"]["invalid_guesses"]:
                raise ValueError("Exact valid emitted budget was not reached")
            output.flush()
            output.close()
            if models.sha256(partial) != result["input"]["prefix_sha256"]:
                raise ValueError("Saved/evaluated byte mismatch")
            # An extension must have exactly the already measured prefix.
            if budget > 10_000_000:
                previous_path = OUT / "10000000" / method / f"{source}_status.json"
                if previous_path.exists():
                    previous = json.loads(previous_path.read_text(encoding="utf-8"))
                    if tee.prefixes["10000000"] != previous["prefix_sha256"]:
                        raise ValueError("Extended stream changed its measured 10M prefix")
            partial.replace(guess_file)
            evaluation.write_run(result, result_dir)
            state.update(state="complete", elapsed_seconds=time.perf_counter() - start, prefix_sha256=result["input"]["prefix_sha256"], prefix_hashes=tee.prefixes, actual_guesses=budget, invalid_guesses=0, result_json=str(result_dir / "result.json"))
            models.save_json(state_path, state)
            print(json.dumps({"method": method, "source": source, "complete": True, "seconds": state["elapsed_seconds"], "actual_guesses": budget}), flush=True)
        except BaseException as error:
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
            state.update(state="failed", error=str(error), elapsed_seconds=time.perf_counter() - start)
            models.save_json(state_path, state)
            raise


def summarize(budget):
    for method in models.METHODS:
        directory = OUT / str(budget) / method
        runs = [json.loads((directory / source / "result.json").read_text(encoding="utf-8")) for source in models.SOURCES]
        summary = evaluation.combine_results(*runs)
        evaluation.write_summary(summary, directory / "summary")
        print(json.dumps({"method": method, "ranking_ready": summary["ranking_ready"], "checkpoints": [{"guesses": p["guesses"], **p["averages"]} for p in summary["checkpoints"]]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run", "batch", "summarize"))
    parser.add_argument("--method", choices=models.METHODS)
    parser.add_argument("--source", choices=models.SOURCES)
    parser.add_argument("--budget", type=int, choices=(10_000_000, 100_000_000), default=10_000_000)
    args = parser.parse_args()
    if args.action == "smoke":
        smoke()
    elif args.action == "summarize":
        summarize(args.budget)
    elif args.action == "batch":
        for method in models.METHODS:
            for source in models.SOURCES:
                run(method, source, args.budget)
        summarize(args.budget)
    else:
        if args.method is None or args.source is None:
            parser.error("run requires --method and --source")
        run(args.method, args.source, args.budget)


if __name__ == "__main__":
    main()
