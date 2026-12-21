"""Run the final FusionEqual4 candidate-stream merge on both training sources.

This script expects the pools produced by the experiment preparation steps
(documented in experiments/fusion_equal4/README.md).  It calls the compiled
C++ merger, combines the two training-source streams into eight scenarios,
and writes the 24-row result CSV/JSON plus the report.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = HERE / "artifacts"
RESULTS = ROOT / "results" / "fusion_equal4"
REPORTS = ROOT / "reports" / "fusion_equal4"
TESTS = ("rockyou", "000webhost", "taobao", "libero")
TRAINS = ("rockyou", "000webhost")
BUDGETS = (1_000_000, 10_000_000, 100_000_000)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compile_merger() -> Path:
    exe = ART / "fusion_merge.exe"
    source = HERE / "fusion_merge.cpp"
    if exe.exists() and exe.stat().st_mtime >= source.stat().st_mtime:
        return exe
    exe.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "g++", "-O3", "-std=c++20", "-DNDEBUG", "-march=native",
        str(source), "-o", str(exe),
    ], cwd=ROOT, check=True)
    return exe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--sources", nargs="+", choices=TRAINS, default=list(TRAINS))
    parser.add_argument("--skip-report", action="store_true")
    args = parser.parse_args()
    config = load_json(args.config)
    budget = args.budget or int(config["budget"])
    if budget not in BUDGETS:
        raise SystemExit("budget must be one of the three course checkpoints")
    if budget < max(BUDGETS):
        # A partial merge can be useful for development, but its output is
        # explicitly marked and never overwritten into the final metrics file.
        print("partial budget run: writing to *_partial.json files", flush=True)
    exe = compile_merger()
    merged_results = {}
    for source in args.sources:
        streams = [
            str(ROOT / config["stream_paths"][name].format(source=source))
            for name in config["stream_order"]
        ]
        for path in streams:
            if path != "-" and not Path(path).is_file():
                raise SystemExit(f"missing stream file: {path}")
        phases = config["phases"][source]
        phase_args = [
            f"{phase['start']}:{','.join(str(weight) for weight in phase['weights'])}"
            for phase in phases
        ]
        suffix = "" if budget == max(BUDGETS) else f"_{budget}"
        output = RESULTS / f"fusion_equal4_raw_{source}{suffix}.json"
        RESULTS.mkdir(parents=True, exist_ok=True)
        command = [
            str(exe), str(output), "-", str(budget), str(ROOT / "data" / "processed" / "test"),
            *streams, *phase_args,
        ]
        print("running", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        merged_results[source] = load_json(output)

    if args.sources != list(TRAINS):
        print("partial source run complete", flush=True)
        return
    if budget < max(BUDGETS):
        print("partial budget run complete", flush=True)
        return

    rows = []
    for train_index, train in enumerate(TRAINS):
        checkpoints = {int(item["budget"]): item for item in merged_results[train]["checkpoints"]}
        for test_index, test in enumerate(TESTS):
            scenario = train_index * 4 + test_index + 1
            for checkpoint_budget in BUDGETS:
                item = checkpoints[checkpoint_budget]
                hits = item["hits"][test_index]
                rows.append({
                    "method": "FusionEqual4",
                    "scenario": scenario,
                    "train_source": train,
                    "test_source": test,
                    "same_site": train == test,
                    "budget": checkpoint_budget,
                    "hits": hits,
                    "targets": 100_000,
                    "success_rate_pct": round(100.0 * hits / 100_000, 6),
                })
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS / "fusion_equal4_metrics.csv"
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {}
    for checkpoint_budget in BUDGETS:
        selected = [row for row in rows if row["budget"] == checkpoint_budget]
        aggregate[str(checkpoint_budget)] = {
            "all_eight_mean_pct": sum(row["success_rate_pct"] for row in selected) / 8,
            "same_site_mean_pct": sum(row["success_rate_pct"] for row in selected
                                      if row["same_site"]) / 2,
            "cross_site_mean_pct": sum(row["success_rate_pct"] for row in selected
                                       if not row["same_site"]) / 6,
        }
    existing_path = RESULTS / "existing_24_cells.csv"
    existing = {}
    if existing_path.is_file():
        with existing_path.open(encoding="utf-8-sig", newline="") as stream:
            for item in csv.DictReader(stream):
                existing[int(item["scenario"]), int(item["budget"])] = {
                    "open": float(item["open_vocab_pct"]),
                    "f3": float(item["fusion_equal3_pct"]),
                }
    target_analysis = {"absolute_5pp": {}, "relative_5pct": {}, "cell_absolute_5pp_passed": 0}
    if existing:
        for checkpoint_budget in BUDGETS:
            f4_mean = aggregate[str(checkpoint_budget)]["all_eight_mean_pct"]
            old_best = max(
                sum(existing[scenario, checkpoint_budget]["open"] for scenario in range(1, 9)) / 8,
                sum(existing[scenario, checkpoint_budget]["f3"] for scenario in range(1, 9)) / 8,
            )
            target_analysis["absolute_5pp"][str(checkpoint_budget)] = {
                "old_best_mean_pct": old_best,
                "target_pct": old_best + 5.0,
                "measured_pct": f4_mean,
                "passed": f4_mean >= old_best + 5.0,
                "gap_pp": (old_best + 5.0) - f4_mean,
            }
            target_analysis["relative_5pct"][str(checkpoint_budget)] = {
                "old_best_mean_pct": old_best,
                "target_pct": old_best * 1.05,
                "measured_pct": f4_mean,
                "passed": f4_mean >= old_best * 1.05,
            }
        for row in rows:
            old = existing[row["scenario"], row["budget"]]
            if row["success_rate_pct"] >= max(old["open"], old["f3"]) + 5.0:
                target_analysis["cell_absolute_5pp_passed"] += 1
    payload = {
        "scope": "FusionEqual4: four-stream weighted candidate fusion (exploratory on fixed course split)",
        "config": config,
        "dataset_seed": 20261106,
        "budget": budget,
        "scenarios": rows,
        "aggregate": aggregate,
        "target_analysis": target_analysis,
        "raw_train_source_results": merged_results,
    }
    (RESULTS / "fusion_equal4.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2, ensure_ascii=False), flush=True)
    if not args.skip_report:
        report = HERE / "write_report.py"
        if report.is_file():
            subprocess.run([sys.executable, str(report)], cwd=ROOT, check=True)
    print("wrote", metrics_path, flush=True)


if __name__ == "__main__":
    main()
