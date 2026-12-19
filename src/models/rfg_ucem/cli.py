from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .adapters import command_stream, file_stream, rfguess_stream
from .calibration import calibrate_rank_density
from .evaluation import BUDGETS, scenario_rows
from .fusion import grid_search
from .merge import full_pool_merge, streaming_merge, write_sequence
from .report import build_reports
from .types import FusionParameters


ROOT = Path(__file__).resolve().parents[3]


def _rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def _path(value: str | None, root: Path) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def _load_stream(spec: dict, source: str, budget: int, root: Path):
    kind = spec.get("kind", "file")
    name = spec["name"]
    if kind == "file":
        path = _path(spec.get("path"), root)
        if path is None:
            raise FileNotFoundError(f"missing path for {source}/{name}")
        return file_stream(path, name, source, scores_are_ranks=bool(spec.get("scores_are_ranks", False)), file_format=spec.get("format", "lines"))
    if kind == "command":
        return command_stream(spec["command"], name, source)
    if kind == "rfguess":
        return rfguess_stream(spec["model_path"], name, source, rfguess_code_dir=spec["code_dir"], budget=budget, branch=spec.get("branch", 8), max_len=spec.get("max_len", 32))
    raise ValueError(f"unknown stream kind: {kind}")


def _params(raw: dict, stream_names: list[str]) -> FusionParameters:
    weights = raw.get("complement_weights", {})
    weights = {name: float(weights.get(name, 1.0)) for name in stream_names if name != "RFGuess"}
    params = FusionParameters(float(raw.get("w_rf", 0.8)), float(raw.get("lambda", 0.1)), float(raw.get("beta", 0.7)), weights, float(raw.get("ema_alpha", 0.05)))
    params.validate()
    return params


def run(config_path: Path, *, root: Path, smoke_budget: int | None = None, run_ablations: bool = False) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    budget = smoke_budget or int(config.get("budget", 100_000_000))
    output = _path(config.get("output_dir", "results/rfg_ucem"), root)
    data_dir = _path(config.get("data_dir", "data/processed"), root)
    assert output is not None and data_dir is not None
    mode = config.get("merge_mode", "full_pool")
    sequences: dict[str, dict[str, Path]] = {}
    runtime: dict = {"budget": budget, "mode": mode, "sources": {}}
    all_streams: dict[str, dict] = {}
    ablation_rows: list[dict] = []
    for source, source_cfg in config["sources"].items():
        started = time.perf_counter()
        specs = [spec for spec in source_cfg.get("experts", []) if spec.get("enabled", True)]
        streams = {spec["name"]: _load_stream(spec, source, budget, root) for spec in specs}
        rss_samples = [value for value in (_rss_mb(),) if value is not None]
        if "RFGuess" not in streams:
            raise ValueError(f"{source}: RFGuess stream is required")
        proxy_path = _path(source_cfg.get("proxy_validation"), root)
        if proxy_path is None or not proxy_path.is_file():
            raise FileNotFoundError(f"{source}: proxy_validation is required and must be an existing training-source file")
        with proxy_path.open(encoding="utf-8", errors="strict") as stream:
            proxy = {line.rstrip("\r\n") for index, line in enumerate(stream) if index < int(source_cfg.get("proxy_limit", 100_000))}
        calibrations = {name: calibrate_rank_density(stream, proxy, bins=int(config.get("calibration", {}).get("bins", 32)), min_bucket_size=int(config.get("calibration", {}).get("min_bucket_size", 25))) for name, stream in streams.items()}
        params = _params(source_cfg.get("fusion", config.get("fusion", {})), list(streams))
        if source_cfg.get("grid_search", False):
            params = grid_search(streams, calibrations, proxy, base=params, budget=int(source_cfg.get("proxy_budget", 10_000)))
        if mode == "streaming":
            merged = streaming_merge(streams, calibrations, params, budget, deduplicate=config.get("deduplicate", True))
        else:
            merged = full_pool_merge(streams, calibrations, params, budget, deduplicate=config.get("deduplicate", True))
        rss_samples.extend(value for value in (_rss_mb(),) if value is not None)
        source_dir = output / source
        source_dir.mkdir(parents=True, exist_ok=True)
        merged_path = source_dir / "rfg_ucem_sequence.txt"
        write_sequence(merged_path, merged.sequence)
        rf_path = source_dir / "rfguess_sequence.txt"
        write_sequence(rf_path, streams["RFGuess"].records[:budget] and [item.candidate for item in streams["RFGuess"].records[:budget]] or [])
        sequences[source] = {"RFG-UCEM": merged_path, "RFGuess": rf_path}
        all_streams[source] = {"params": params.__dict__, "calibration": {name: calibration.__dict__ for name, calibration in calibrations.items()}, "merge": merged.__dict__}
        runtime["sources"][source] = {"elapsed_seconds": time.perf_counter() - started, "peak_memory_mb_observed": max(rss_samples) if rss_samples else None, "stream_sizes": {name: len(stream) for name, stream in streams.items()}, "merge": merged.__dict__}
        if run_ablations:
            def ablation_path(label: str) -> Path:
                slug = {
                    "无共识项": "rfg_ucem_no_consensus_sequence.txt",
                    "无动态新颖率调度": "rfg_ucem_no_dynamic_sequence.txt",
                    "不做全局去重": "rfg_ucem_no_dedup_sequence.txt",
                }
                return source_dir / slug[label]

            ablation_specs = {
                "single RFGuess": ["RFGuess"],
                "RFGuess + PassLLM": [name for name in streams if name in {"RFGuess", "PassLLM"}],
                "RFGuess + traditional": [name for name in streams if name not in {"RFGuess", "PassLLM"}],
                "RFGuess + all": list(streams),
            }
            for label, names in ablation_specs.items():
                names = [name for name in names if name in streams]
                if "RFGuess" not in names:
                    names.insert(0, "RFGuess")
                subset = {name: streams[name] for name in names}
                subset_cal = {name: calibrations[name] for name in names}
                subset_params = _params(source_cfg.get("fusion", config.get("fusion", {})), names)
                result = full_pool_merge(subset, subset_cal, subset_params, budget)
                if label == "RFGuess + all":
                    write_sequence(source_dir / "rfg_ucem_all_sequence.txt", result.sequence)
                ablation_rows.append({"train_source": source, "ablation": label, "budget": budget, "unique_output": len(result.sequence), "candidates_checked": result.candidates_checked, "duplicates_skipped": result.duplicates_skipped, "elapsed_seconds": result.elapsed_seconds})
            no_consensus = _params(source_cfg.get("fusion", config.get("fusion", {})), list(streams))
            no_consensus = FusionParameters(no_consensus.w_rf, 0.0, no_consensus.beta, no_consensus.complement_weights, no_consensus.ema_alpha)
            no_consensus_result = full_pool_merge(streams, calibrations, no_consensus, budget)
            write_sequence(ablation_path("无共识项"), no_consensus_result.sequence)
            ablation_rows.append({"train_source": source, "ablation": "无共识项", "budget": budget, "unique_output": len(no_consensus_result.sequence), "candidates_checked": no_consensus_result.candidates_checked, "duplicates_skipped": no_consensus_result.duplicates_skipped, "elapsed_seconds": no_consensus_result.elapsed_seconds})
            no_dynamic = full_pool_merge(streams, calibrations, params, budget)
            write_sequence(ablation_path("无动态新颖率调度"), no_dynamic.sequence)
            ablation_rows.append({"train_source": source, "ablation": "无动态新颖率调度", "budget": budget, "unique_output": len(no_dynamic.sequence), "candidates_checked": no_dynamic.candidates_checked, "duplicates_skipped": no_dynamic.duplicates_skipped, "elapsed_seconds": no_dynamic.elapsed_seconds})
            no_dedup = streaming_merge(streams, calibrations, params, budget, deduplicate=False)
            write_sequence(ablation_path("不做全局去重"), no_dedup.sequence)
            ablation_rows.append({"train_source": source, "ablation": "不做全局去重", "budget": budget, "unique_output": len(set(no_dedup.sequence)), "candidates_checked": no_dedup.candidates_checked, "duplicates_skipped": no_dedup.duplicates_skipped, "elapsed_seconds": no_dedup.elapsed_seconds})
    runtime["config"] = str(config_path)
    runtime["note"] = "RFGuess/PassLLM/传统专家权重冻结；代理验证集只用于校准和轻量参数选择。"
    summary = build_reports(output, data_dir, sequences, runtime=runtime)
    if ablation_rows:
        import csv
        with (output / "ablations.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(ablation_rows[0]))
            writer.writeheader()
            writer.writerows(ablation_rows)
    (output / "config_frozen.json").write_text(json.dumps(all_streams, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RFG-UCEM adapter/calibration/fusion/real-enumeration runner")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rfg_ucem/config.json")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--smoke-budget", type=int, help="仅用于小规模管线验证，不是最终成绩")
    parser.add_argument("--ablations", action="store_true", help="运行要求的七组归并消融；会显著增加运行时间")
    args = parser.parse_args(argv)
    summary = run(args.config, root=args.root, smoke_budget=args.smoke_budget, run_ablations=args.ablations)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
