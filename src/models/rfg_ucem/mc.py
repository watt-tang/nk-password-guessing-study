"""Monte-Carlo evaluation of already materialized candidate sequences.

This module never trains or changes an expert. It samples target records with
replacement after a one-pass target-rank index has been built from each
materialized sequence. The output is explicitly an MC estimate, not a direct
enumeration score.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from .evaluation import BUDGETS, TESTS, TRAIN_SOURCES


SCENARIOS = {
    ("rockyou", "rockyou"): 1,
    ("rockyou", "000webhost"): 2,
    ("rockyou", "taobao"): 3,
    ("rockyou", "libero"): 4,
    ("000webhost", "rockyou"): 5,
    ("000webhost", "000webhost"): 6,
    ("000webhost", "taobao"): 7,
    ("000webhost", "libero"): 8,
}


@dataclass
class SequenceScan:
    path: Path
    lines_read: int
    target_ranks: dict[str, int]
    sampled_candidates: dict[tuple[int, int], list[str]]
    elapsed_seconds: float


def deterministic_seed(base: int, *parts: str | int) -> int:
    payload = "|".join([str(base), *(str(part) for part in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def load_tests(data_dir: Path) -> dict[str, list[str]]:
    result = {}
    for name in TESTS:
        path = data_dir / "test" / f"{name}_test.txt"
        with path.open(encoding="utf-8") as stream:
            result[name] = [line.rstrip("\r\n") for line in stream]
    return result


def sample_positions(seed: int, sample_size: int, budget: int, *, source: str, test: str) -> list[int]:
    rng = random.Random(deterministic_seed(seed, source, test, budget, "candidate-rank-sample"))
    return [rng.randrange(1, budget + 1) for _ in range(sample_size)]


def sample_indices(seed: int, sample_size: int, total: int, *, source: str, test: str, budget: int) -> list[int]:
    rng = random.Random(deterministic_seed(seed, source, test, budget, "target-sample"))
    return [rng.randrange(total) for _ in range(sample_size)]


def scan_sequence(
    path: Path,
    targets: set[str],
    max_budget: int,
    positions: dict[tuple[int, int], set[int]],
) -> SequenceScan:
    started = time.perf_counter()
    target_ranks: dict[str, int] = {}
    sampled: dict[tuple[int, int], dict[int, str]] = {key: {} for key in positions}
    position_to_keys: dict[int, list[tuple[int, int]]] = {}
    for key, ranks in positions.items():
        for rank in ranks:
            position_to_keys.setdefault(rank, []).append(key)
    lines = 0
    with path.open(encoding="utf-8", errors="strict") as stream:
        for line in stream:
            lines += 1
            if lines > max_budget:
                break
            candidate = line.rstrip("\r\n")
            if candidate in targets and candidate not in target_ranks:
                target_ranks[candidate] = lines
            for key in position_to_keys.get(lines, ()):
                sampled[key][lines] = candidate
    sampled_lists = {key: [values.get(rank, "") for rank in sorted(positions[key])] for key, values in sampled.items()}
    return SequenceScan(path, lines, target_ranks, sampled_lists, time.perf_counter() - started)


def _stats(values: list[float], sample_size: int) -> dict[str, float | int | str]:
    average = mean(values) if values else 0.0
    deviation = stdev(values) if len(values) >= 2 else 0.0
    proportion = average / 100.0
    mc_variance = proportion * (1.0 - proportion) if 0.0 <= proportion <= 1.0 else 0.0
    mc_se = (mc_variance / sample_size) ** 0.5 * 100.0 if sample_size else 0.0
    seed_se = deviation / (len(values) ** 0.5) if values else 0.0
    half = 1.96 * seed_se
    return {
        "mean_pct": average,
        "sd_seed_pp": deviation,
        "mc_se_pp": mc_se,
        "ci95_low_pct": max(0.0, average - half),
        "ci95_high_pct": min(100.0, average + half),
        "seed_values_pct": json.dumps(values, separators=(",", ":")),
    }


def _sample_repeat_rate(values: list[str]) -> float:
    if not values:
        return 0.0
    return 100.0 * (1.0 - len(set(values)) / len(values))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if not rows:
            stream.write("\n")
            return
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sequence_paths(output_dir: Path, source: str, include_ablations: bool) -> dict[str, Path]:
    source_dir = output_dir / source
    paths = {"RFGuess": source_dir / "rfguess_sequence.txt", "RFG-UCEM": source_dir / "rfg_ucem_sequence.txt"}
    if include_ablations:
        paths.update({
            "RFG-UCEM-no-consensus": source_dir / "rfg_ucem_no_consensus_sequence.txt",
            "RFG-UCEM-no-dynamic": source_dir / "rfg_ucem_no_dynamic_sequence.txt",
            "RFG-UCEM-no-dedup": source_dir / "rfg_ucem_no_dedup_sequence.txt",
        })
    return paths


def evaluate_mc(
    *,
    data_dir: Path,
    output_dir: Path,
    sample_size: int = 20_000,
    seeds: tuple[int, ...] = (20261106, 20261107, 20261108),
    budgets: tuple[int, ...] = BUDGETS,
    include_ablations: bool = False,
) -> dict:
    tests = load_tests(data_dir)
    target_union = set().union(*(set(values) for values in tests.values()))
    max_budget = max(budgets)
    sequence_paths = {source: _sequence_paths(output_dir, source, include_ablations) for source in TRAIN_SOURCES}
    missing = [str(path) for paths in sequence_paths.values() for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing materialized sequence(s):\n" + "\n".join(missing))

    positions: dict[tuple[int, int], set[int]] = {}
    for source in TRAIN_SOURCES:
        for test in TESTS:
            for budget in budgets:
                for seed in seeds:
                    key = (seed, budget)
                    positions.setdefault(key, set()).update(sample_positions(seed, sample_size, budget, source=source, test=test))

    scans: dict[tuple[str, str], SequenceScan] = {}
    runtime: dict = {"method": "MC_estimate", "sample_size": sample_size, "seeds": list(seeds), "budgets": list(budgets), "sources": {}}
    for source, paths in sequence_paths.items():
        runtime["sources"][source] = {}
        for model, path in paths.items():
            scan = scan_sequence(path, target_union, max_budget, positions)
            scans[source, model] = scan
            runtime["sources"][source][model] = {
                "path": str(path),
                "sequence_lines_read": scan.lines_read,
                "scan_seconds": scan.elapsed_seconds,
                "actual_checks": scan.lines_read,
                "sample_repeat_rate_pct": mean(_sample_repeat_rate(scan.sampled_candidates[key]) for key in scan.sampled_candidates) if scan.sampled_candidates else 0.0,
            }

    per_seed: dict[tuple[str, str, str, int], list[float]] = {}
    metrics_rows: list[dict] = []
    for source in TRAIN_SOURCES:
        for model in sequence_paths[source]:
            scan = scans[source, model]
            for test in TESTS:
                target = tests[test]
                rank_values = [scan.target_ranks.get(candidate, max_budget + 1) for candidate in target]
                for budget in budgets:
                    values: list[float] = []
                    for seed in seeds:
                        indices = sample_indices(seed, sample_size, len(target), source=source, test=test, budget=budget)
                        rate = 100.0 * mean(rank_values[index] <= budget for index in indices)
                        values.append(rate)
                    per_seed[model, source, test, budget] = values
                    stats = _stats(values, sample_size)
                    metrics_rows.append({"method": "MC_estimate", "model": model, "train_source": source, "test_source": test, "scenario": SCENARIOS[source, test], "budget": budget, "mc_sample_size": sample_size, "seed_count": len(seeds), **stats, "sequence_lines_read": scan.lines_read, "sequence_sample_repeat_rate_pct": runtime["sources"][source][model]["sample_repeat_rate_pct"], "note": "target-record sampling with replacement over a fixed materialized sequence; not direct enumeration"})

    mc_rows = [row for row in metrics_rows if row["model"] == "RFG-UCEM"]
    _write_csv(output_dir / "metrics_mc.csv", mc_rows)

    comparison_rows: list[dict] = []
    groups = [("eight_scenario_mean", list(SCENARIOS.values())), ("same_site_mean", [1, 6]), ("cross_site_mean", [2, 3, 4, 5, 7, 8])]
    for source in TRAIN_SOURCES:
        for test in TESTS:
            for budget in budgets:
                rf = per_seed["RFGuess", source, test, budget]
                uc = per_seed["RFG-UCEM", source, test, budget]
                delta = [u - r for u, r in zip(uc, rf)]
                stats_rf = _stats(rf, sample_size)
                stats_uc = _stats(uc, sample_size)
                stats_delta = _stats(delta, sample_size)
                comparison_rows.append({"method": "MC_estimate", "train_source": source, "scenario": SCENARIOS[source, test], "test_source": test, "budget": budget, "rfguess_mean_pct": stats_rf["mean_pct"], "rfg_ucem_mean_pct": stats_uc["mean_pct"], "delta_mean_pp": stats_delta["mean_pct"], "delta_sd_seed_pp": stats_delta["sd_seed_pp"], "delta_ci95_low_pp": stats_delta["ci95_low_pct"], "delta_ci95_high_pp": stats_delta["ci95_high_pct"], "mc_sample_size": sample_size, "seed_count": len(seeds)})
        for label, scenarios in groups:
            for budget in budgets:
                by_seed_rf = []
                by_seed_uc = []
                for seed_index in range(len(seeds)):
                    rf_values = [per_seed["RFGuess", source, test_name, budget][seed_index] for (src, test_name), scenario in SCENARIOS.items() if src == source and scenario in scenarios]
                    uc_values = [per_seed["RFG-UCEM", source, test_name, budget][seed_index] for (src, test_name), scenario in SCENARIOS.items() if src == source and scenario in scenarios]
                    by_seed_rf.append(mean(rf_values))
                    by_seed_uc.append(mean(uc_values))
                delta = [u - r for u, r in zip(by_seed_uc, by_seed_rf)]
                stats_delta = _stats(delta, sample_size)
                comparison_rows.append({"method": "MC_estimate", "train_source": source, "scenario": label, "test_source": "ALL", "budget": budget, "rfguess_mean_pct": mean(by_seed_rf), "rfg_ucem_mean_pct": mean(by_seed_uc), "delta_mean_pp": stats_delta["mean_pct"], "delta_sd_seed_pp": stats_delta["sd_seed_pp"], "delta_ci95_low_pp": stats_delta["ci95_low_pct"], "delta_ci95_high_pp": stats_delta["ci95_high_pct"], "mc_sample_size": sample_size, "seed_count": len(seeds)})
    all_groups = [
        ("eight_scenario_mean", list(SCENARIOS)),
        ("same_site_mean", [("rockyou", "rockyou"), ("000webhost", "000webhost")]),
        ("cross_site_mean", [key for key in SCENARIOS if key not in {("rockyou", "rockyou"), ("000webhost", "000webhost")}]),
    ]
    for label, scenario_pairs in all_groups:
        for budget in budgets:
            by_seed_rf = [mean([per_seed["RFGuess", source, test, budget][seed_index] for source, test in scenario_pairs]) for seed_index in range(len(seeds))]
            by_seed_uc = [mean([per_seed["RFG-UCEM", source, test, budget][seed_index] for source, test in scenario_pairs]) for seed_index in range(len(seeds))]
            delta = [u - r for u, r in zip(by_seed_uc, by_seed_rf)]
            stats_delta = _stats(delta, sample_size)
            comparison_rows.append({"method": "MC_estimate", "train_source": "ALL", "scenario": label, "test_source": "ALL", "budget": budget, "rfguess_mean_pct": mean(by_seed_rf), "rfg_ucem_mean_pct": mean(by_seed_uc), "delta_mean_pp": stats_delta["mean_pct"], "delta_sd_seed_pp": stats_delta["sd_seed_pp"], "delta_ci95_low_pp": stats_delta["ci95_low_pct"], "delta_ci95_high_pp": stats_delta["ci95_high_pct"], "mc_sample_size": sample_size, "seed_count": len(seeds)})
    _write_csv(output_dir / "comparison_mc.csv", comparison_rows)

    overlap_rows: list[dict] = []
    for source in TRAIN_SOURCES:
        rf_scan = scans[source, "RFGuess"]
        uc_scan = scans[source, "RFG-UCEM"]
        for test in TESTS:
            target = tests[test]
            rf_ranks = [rf_scan.target_ranks.get(candidate, max_budget + 1) for candidate in target]
            uc_ranks = [uc_scan.target_ranks.get(candidate, max_budget + 1) for candidate in target]
            for budget in budgets:
                categories = {"rf_only": [], "uc_only": [], "both": [], "union": []}
                for seed in seeds:
                    indices = sample_indices(seed, sample_size, len(target), source=source, test=test, budget=budget)
                    rf_hit = [rf_ranks[index] <= budget for index in indices]
                    uc_hit = [uc_ranks[index] <= budget for index in indices]
                    categories["rf_only"].append(100.0 * mean(r and not u for r, u in zip(rf_hit, uc_hit)))
                    categories["uc_only"].append(100.0 * mean(u and not r for r, u in zip(rf_hit, uc_hit)))
                    categories["both"].append(100.0 * mean(r and u for r, u in zip(rf_hit, uc_hit)))
                    categories["union"].append(100.0 * mean(r or u for r, u in zip(rf_hit, uc_hit)))
                union = categories["union"]
                both = categories["both"]
                overlap_ratio = [100.0 * b / u if u else 0.0 for b, u in zip(both, union)]
                row = {"method": "MC_estimate", "train_source": source, "test_source": test, "scenario": SCENARIOS[source, test], "budget": budget, "mc_sample_size": sample_size, "seed_count": len(seeds)}
                for name, values in (("rf_only_hits_pct", categories["rf_only"]), ("rfg_ucem_only_hits_pct", categories["uc_only"]), ("both_hits_pct", both), ("repeated_hit_ratio_pct", overlap_ratio), ("union_upper_bound_pct", union)):
                    stats = _stats(values, sample_size)
                    row.update({f"{name}_mean": stats["mean_pct"], f"{name}_sd_seed_pp": stats["sd_seed_pp"], f"{name}_ci95_low": stats["ci95_low_pct"], f"{name}_ci95_high": stats["ci95_high_pct"]})
                overlap_rows.append(row)
    _write_csv(output_dir / "overlap_mc.csv", overlap_rows)
    runtime["output_note"] = "All MC tables are estimates from materialized sequences; they are not the required final direct-enumeration tables."
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "runtime_mc.json").write_text(json.dumps(runtime, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    analysis = write_analysis(output_dir / "analysis_mc.md", comparison_rows, sample_size, seeds)
    return {"metrics_rows": len(mc_rows), "comparison_rows": len(comparison_rows), "overlap_rows": len(overlap_rows), "analysis": str(analysis)}


def write_analysis(path: Path, comparison_rows: list[dict], sample_size: int, seeds: tuple[int, ...]) -> Path:
    rows = [row for row in comparison_rows if row["scenario"] == "eight_scenario_mean" and row["budget"] == 10_000_000]
    lines = [
        "# RFG-UCEM Monte-Carlo 方向性评估",
        "",
        "## 方法",
        "",
        f"对已物化的 RFGuess 和 RFG-UCEM 候选序列进行目标记录有放回抽样；每个场景、预算使用相同的 {sample_size} 个样本和种子 `{', '.join(map(str, seeds))}`。先单次扫描序列建立测试口令首次排名索引，再对目标记录抽样估计前缀成功率。重复样本不删除，样本量和重复率均写入 CSV/JSON。",
        "",
        "这是 MC_estimate，不是最终真实枚举值；真实提交仍需对唯一物理序列直接枚举。MC 只避免逐个读取测试集口令并用于方向性筛选。",
        "",
        "## 10M 八场景平均",
        "",
        "| 训练来源 | RFGuess | RFG-UCEM | 差值 pp | 差值 95% CI | 判定 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        low, high = row["delta_ci95_low_pp"], row["delta_ci95_high_pp"]
        decision = "方向性支持融合" if low > 0 else "无法判定" if high >= 0 else "方向性支持 RFGuess"
        lines.append(f"| {row['train_source']} | {row['rfguess_mean_pct']:.4f}% | {row['rfg_ucem_mean_pct']:.4f}% | {row['delta_mean_pp']:+.4f} | [{low:+.4f}, {high:+.4f}] | {decision} |")
    lines += [
        "",
        "## 局限性",
        "",
        "- 候选序列本身必须先由冻结专家生成；本脚本不生成模型候选，也不训练任何参数。",
        "- 目标记录抽样的置信区间反映 MC 估计误差和种子波动，不是对模型泛化误差的保证。",
        "- `repeated_hit_ratio_pct` 定义为 MC 样本中 RFGuess 与融合同时命中的比例除以其并集命中比例。",
        "- 缺失专家、短于 100M 的序列或未完成的消融不会被填充为零；脚本会直接报告缺失并停止。",
        "- 最终是否提交融合版只能由真实去重物理序列的 1M/10M/100M 直接枚举决定。",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
