"""Run the frozen B experiments using the unchanged private course evaluator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model
import data_adapter
import evaluate_guesses as evaluation

REPORTS = model.REPO / "reports/member_B"
ART = model.ARTIFACTS
SOURCES = ("rockyou", "000webhost")


def command(method, source, limit, runtime):
    return [sys.executable, str(HERE / "cli.py"), "generate", "--method", method, "--source", source, "--limit", str(limit), "--runtime", str(runtime)]


def environment():
    env = os.environ.copy(); env.update(PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    return env


def prefix_bytes(path, number):
    with Path(path).open("rb") as stream:
        return b"".join(stream.readline() for _ in range(number))


class TeeReader:
    def __init__(self, incoming, output):
        self.incoming, self.output = incoming, output
        self.digest, self.count, self.prefixes = hashlib.sha256(), 0, {}

    def readline(self, limit=-1):
        line = self.incoming.readline(limit)
        if line:
            self.output.write(line)
            self.digest.update(line); self.count += 1
            if self.count in (1000, 1_000_000, 10_000_000, 100_000_000):
                self.prefixes[str(self.count)] = self.digest.hexdigest()
        return line


def smoke():
    results = []
    directory = ART / "smoke"
    directory.mkdir(parents=True, exist_ok=True)
    for method in model.METHODS:
        for source in SOURCES:
            output = directory / f"{method}_{source}.txt"
            if output.exists():
                raise FileExistsError(output)
            with output.open("wb") as stream:
                subprocess.run(command(method, source, 100_000, directory / f"{method}_{source}.json"), env=environment(), stdout=stream, check=True)
            with output.open("rb") as stream:
                lines = list(stream)
            if len(lines) != 100_000 or any(not evaluation.VALID.fullmatch(line[:-1]) or not line.endswith(b"\n") for line in lines):
                raise ValueError("Invalid mechanical smoke stream")
            repeated = subprocess.check_output(command(method, source, 1000, directory / f"{method}_{source}_repeat.json"), env=environment())
            if repeated != b"".join(lines[:1000]):
                raise ValueError("Generation is not deterministic")
            legacy_prefix_equal = None
            if method == model.METHODS[0]:
                legacy_meta = ART / "baseline" / f"{source}_result.json"
                if legacy_meta.exists():
                    old = json.loads(legacy_meta.read_text(encoding="utf-8"))
                    legacy = Path(old["input"]["source"])
                    legacy_prefix_equal = prefix_bytes(legacy, 100_000) == b"".join(lines)
                    if not legacy_prefix_equal:
                        raise ValueError("Adapted baseline changed the original candidate prefix")
            row = {"method": method, "source": source, "valid_guesses": len(lines), "sha256": model.sha256(output), "repeat_1000_equal": True, "legacy_baseline_100k_equal": legacy_prefix_equal}
            results.append(row)
            print(json.dumps(row), flush=True)
    model.save_json(REPORTS / "smoke_verification.json", {"test_files_opened": False, "checks": results})


def freeze():
    names = ("model.py", "cli.py", "experiment.py", "data_adapter.py", "evaluate_guesses.py", "test_model.py", "upstream.json")
    value = {"methods": list(model.METHODS), "changed_terminals": ["D", "Y"], "context": ["physical_position", "type", "length"], "whole_password_numeric": "unchanged", "backoff_tau": model.TAU, "duplicates": "retained; every emitted line counts", "test_feedback": False, "source_hashes": {name: model.sha256(HERE / name) for name in names}, "team_manifest_sha256": model.sha256(model.REPO / "reports/dataset_manifest.json"), "position_models": {}, "upstream_commit": model.COMMIT}
    for source in SOURCES:
        meta = json.loads((ART / "position" / source / "metadata.json").read_text(encoding="utf-8"))
        value["position_models"][source] = meta["counts_sha256"]
    path = REPORTS / "config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError("Generator/configuration changed after freezing")
    else:
        model.save_json(path, value)
    return value


def run(method, source, budget):
    freeze()
    out = REPORTS / "runs" / method / source
    state_path = ART / "runs" / method / f"{source}.json"
    guesses = ART / "guesses" / method / f"{source}.txt"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["state"] == "complete" and state["actual_guesses"] == budget and model.sha256(guesses) == state["prefix_sha256"]:
            print(f"Reusing completed, verified run: {method}/{source}", flush=True)
            return
        raise FileExistsError("Existing run is incomplete or differs; refusing overwrite")
    partial = guesses.with_suffix(".txt.part")
    if guesses.exists() or partial.exists() or (out.exists() and any(out.iterdir())):
        raise FileExistsError("Existing experiment output")
    guesses.parent.mkdir(parents=True, exist_ok=True)
    runtime_file = ART / "runtime" / method / f"{source}.json"
    targets = data_adapter.load_targets()
    cmd = command(method, source, budget, runtime_file)
    state = {"state": "running", "method": method, "source": source, "budget": budget, "guess_file": str(guesses), "config_sha256": model.sha256(REPORTS / "config.json"), "command": cmd}
    start = time.perf_counter()
    log = ART / "logs" / method / f"{source}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    process = None
    try:
        with log.open("wb") as err, partial.open("wb", buffering=1024 * 1024) as saved:
            process = subprocess.Popen(cmd, cwd=model.REPO, env=environment(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
            state["pid"] = process.pid
            model.save_json(state_path, state)
            print(f"Formal run {method}/{source}: {budget:,} emitted guesses", flush=True)
            tee = TeeReader(process.stdout, saved)
            result = evaluation.evaluate_stream(tee, targets, method=method, training_source=source, max_guesses=budget, progress_every=5_000_000, input_info={"source": str(guesses), "compression": "none", "configuration_sha256": state["config_sha256"]})
            if process.stdout.read(1) or process.wait(timeout=30):
                raise ValueError("Generator count or exit status mismatch")
            saved.flush()
        if result["input"]["guesses_evaluated"] != budget or result["input"]["invalid_guesses"] or model.sha256(partial) != result["input"]["prefix_sha256"]:
            raise ValueError("Actual valid budget or saved-byte audit failed")
        if method == model.METHODS[0]:
            reference_file = ART / "baseline" / f"{source}_result.json"
            if reference_file.exists():
                reference = json.loads(reference_file.read_text(encoding="utf-8"))
                if result["evaluator_sha256"] != reference["evaluator_sha256"] or result["data_fingerprint"] != reference["data_fingerprint"] or result["checkpoints"] != reference["checkpoints"] or result["input"]["prefix_sha256"] != reference["input"]["prefix_sha256"]:
                    raise ValueError("Reproduced baseline differs from its frozen original")
        partial.replace(guesses)
        evaluation.write_run(result, out)
        runtime = json.loads(runtime_file.read_text(encoding="utf-8"))
        state.update(state="complete", actual_guesses=budget, invalid_guesses=0, prefix_sha256=result["input"]["prefix_sha256"], prefix_hashes=tee.prefixes, wall_seconds=time.perf_counter() - start, runtime=runtime)
        model.save_json(state_path, state)
        print(json.dumps({"method": method, "source": source, "complete": True, "seconds": state["wall_seconds"]}), flush=True)
    except BaseException as exc:
        if process is not None and process.poll() is None:
            process.terminate(); process.wait(timeout=30)
        state.update(state="failed", error=str(exc))
        model.save_json(state_path, state)
        raise


def summarize():
    for method in model.METHODS:
        directory = REPORTS / "runs" / method
        runs = [json.loads((directory / source / "result.json").read_text(encoding="utf-8")) for source in SOURCES]
        summary = evaluation.combine_results(*runs)
        evaluation.write_summary(summary, directory / "summary")
        print(json.dumps({"method": method, "ranking_ready": summary["ranking_ready"], "ranking_key": summary["ranking_key"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "freeze", "batch", "run", "summarize"))
    parser.add_argument("--method", choices=model.METHODS)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--budget", type=int, default=100_000_000)
    args = parser.parse_args()
    if args.action == "smoke": smoke()
    elif args.action == "freeze": freeze()
    elif args.action == "summarize": summarize()
    elif args.action == "batch":
        for method in model.METHODS:
            for source in SOURCES: run(method, source, args.budget)
        summarize()
    else:
        if not args.method or not args.source: parser.error("run requires --method and --source")
        run(args.method, args.source, args.budget)
