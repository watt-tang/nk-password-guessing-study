"""Extend the frozen FusionEqual3 stream to 100M without redundant full pools.

All four alternatives retain their completed 10M results. Only FusionEqual3
gets the additional formal 100M evaluation. Component pools are raw internal
streams with explicit counts, not labeled as 100M evaluated experiments.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alternative_models as models
import evaluate_guesses as evaluation
import run_alternative_models as runner

ROOT, OUT = models.ROOT, runner.OUT
EXT = OUT / "fusion_extension"
POOL_COUNT = (100_000_000 + 2) // 3


def extension_configuration():
    runner.frozen_configuration()  # the original generator/evaluator are unchanged
    config = {"initial_configuration_sha256": models.sha256(OUT / "frozen_configuration.json"), "extension_script_sha256": models.sha256(__file__), "method": "FusionEqual3", "cycle": models.CONFIG["FusionEqual3"]["cycle"], "budget": 100_000_000, "component_pool_size": POOL_COUNT, "candidate_algorithm_changed": False, "reason": "complete 100M measurement for the leading fixed 10M method; all 10M alternatives retained"}
    path = EXT / "configuration.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Extension implementation/configuration changed")
    else:
        models.save_json(path, config)


def component(method, source):
    model_meta = models.verified_model(method, source)
    directory = EXT / "components" / method
    path = directory / f"{source}_{POOL_COUNT}.txt"
    status_path = directory / f"{source}_{POOL_COUNT}.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status["state"] == "complete" and status["actual_component_candidates"] == POOL_COUNT and models.sha256(path) == status["sha256"]:
            return path
        raise ValueError("Existing component pool is not verified")
    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".txt.part")
    if path.exists() or partial.exists():
        raise FileExistsError(path)
    old = json.loads((OUT / "10000000" / method / f"{source}_status.json").read_text(encoding="utf-8"))
    start = time.perf_counter()
    command = [sys.executable, str(ROOT / "scripts/alternative_models.py"), "generate", "--method", method, "--source", source, "--limit", str(POOL_COUNT)]
    status = {"state": "running", "method": method, "source": source, "role": "internal component pool, not a formal evaluated guess stream", "requested_component_candidates": POOL_COUNT, "training_sha256": model_meta["training_sha256"], "command": command}
    models.save_json(status_path, status)
    print(f"Extending internal pool {method}/{source} to {POOL_COUNT:,}; no targets read", flush=True)
    try:
        with (directory / f"{source}_generator.log").open("wb") as log, partial.open("wb", buffering=1024 * 1024) as output:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, cwd=ROOT)
            tee = runner.TeeReader(process.stdout, output)
            for number in range(1, POOL_COUNT + 1):
                line = tee.readline(64)
                if not line.endswith(b"\n") or not models.VALID.fullmatch(line[:-1]):
                    process.terminate()
                    raise ValueError("Invalid component candidate or premature EOF")
                if number % 5_000_000 == 0:
                    print(f"{method}/{source}: {number:,} internal candidates", flush=True)
            if process.stdout.read(1) or process.wait(timeout=30):
                raise ValueError("Component generator count/exit mismatch")
            output.flush()
        if tee.prefixes["10000000"] != old["prefix_sha256"] or tee.prefixes["1000000"] != old["prefix_hashes"]["1000000"]:
            raise ValueError("Extended component changed its original prefixes")
        digest = models.sha256(partial)
        if digest != tee.digest.hexdigest():
            raise ValueError("Component saved bytes disagree with generated stream")
        partial.replace(path)
        status.update(state="complete", actual_component_candidates=POOL_COUNT, elapsed_seconds=time.perf_counter() - start, sha256=digest, prefix_hashes=tee.prefixes, original_1M_and_10M_prefixes_equal=True)
        models.save_json(status_path, status)
        return path
    except BaseException as error:
        if "process" in locals() and process.poll() is None:
            process.terminate()
            process.wait(timeout=30)
        status.update(state="failed", error=str(error))
        models.save_json(status_path, status)
        raise


def evaluate_source(source):
    method, budget = "FusionEqual3", 100_000_000
    result_dir = OUT / str(budget) / method / source
    state_path = result_dir.parent / f"{source}_status.json"
    if result_dir.exists() and any(result_dir.iterdir()):
        raise FileExistsError(result_dir)
    paths = [runner.saved_stream("PCFG_Weir_pure_c1", source, budget), component("OMEN4", source), component("LearnedAffix", source)]
    guess_file = OUT / "guesses" / method / f"{source}_{budget}.txt"
    partial = guess_file.with_suffix(".txt.part")
    if guess_file.exists() or partial.exists():
        raise FileExistsError(guess_file)
    state = {"state": "running", "method": method, "source": source, "budget": budget, "configuration": models.CONFIG[method], "guess_file": str(guess_file), "component_files": [str(p) for p in paths], "extension_configuration_sha256": models.sha256(EXT / "configuration.json")}
    models.save_json(state_path, state)
    start = time.perf_counter()
    print(f"Evaluating unchanged {method}/{source}: 100,000,000 final guesses", flush=True)
    try:
        with contextlib.ExitStack() as stack:
            files = [stack.enter_context(p.open("rb")) for p in paths]
            reader = runner.IteratorReader(models.round_robin(files), budget)
            output = stack.enter_context(partial.open("wb", buffering=1024 * 1024))
            tee = runner.TeeReader(reader, output)
            targets = evaluation.load_targets(ROOT / "data/ready/test")
            result = evaluation.evaluate_stream(tee, targets, method=method, training_source=source, max_guesses=budget, progress_every=5_000_000, input_info={"source": str(guess_file), "compression": "none", "experiment_configuration": str(OUT / "frozen_configuration.json"), "extension_configuration": str(EXT / "configuration.json")})
            if reader.readline(64) or result["input"]["guesses_evaluated"] != budget or result["input"]["invalid_guesses"]:
                raise ValueError("Formal extension did not reach the exact valid budget")
            output.flush()
        previous = json.loads((OUT / "10000000" / method / f"{source}_status.json").read_text(encoding="utf-8"))
        if any(tee.prefixes[key] != previous["prefix_hashes"][key] for key in ("1000", "1000000", "10000000")):
            raise ValueError("Formal fusion prefixes changed")
        if models.sha256(partial) != result["input"]["prefix_sha256"]:
            raise ValueError("Formal saved/evaluated hash mismatch")
        previous_run = json.loads((OUT / "10000000" / method / source / "result.json").read_text(encoding="utf-8"))
        if result["checkpoints"][:2] != previous_run["checkpoints"][:2]:
            raise ValueError("Formal extension checkpoint scores changed")
        partial.replace(guess_file)
        evaluation.write_run(result, result_dir)
        state.update(state="complete", elapsed_seconds=time.perf_counter() - start, prefix_sha256=result["input"]["prefix_sha256"], prefix_hashes=tee.prefixes, actual_guesses=budget, invalid_guesses=0, result_json=str(result_dir / "result.json"), original_prefixes_and_scores_equal=True)
        models.save_json(state_path, state)
        print(json.dumps({"method": method, "source": source, "complete": True, "budget": budget, "seconds": state["elapsed_seconds"]}), flush=True)
    except BaseException as error:
        state.update(state="failed", error=str(error))
        models.save_json(state_path, state)
        raise


def main():
    extension_configuration()
    for source in models.SOURCES:
        evaluate_source(source)
    directory = OUT / "100000000/FusionEqual3"
    runs = [json.loads((directory / source / "result.json").read_text(encoding="utf-8")) for source in models.SOURCES]
    summary = evaluation.combine_results(*runs)
    evaluation.write_summary(summary, directory / "summary")
    print(json.dumps({"method": "FusionEqual3", "ranking_ready": summary["ranking_ready"], "checkpoints": [{"guesses": p["guesses"], **p["averages"]} for p in summary["checkpoints"]]}), flush=True)


if __name__ == "__main__":
    main()
