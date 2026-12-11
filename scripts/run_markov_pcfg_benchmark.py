"""Run the C Markov-PCFG model on the official eight course scenarios."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.markov_pcfg.real_model import (
    MARKOV_BEAM_WIDTH,
    build_component_logs,
    build_ngram_counts,
    build_stats,
    describe_model,
    evaluate_records,
    fuse_component_logs,
    read_records,
    select_hyperparameters,
    write_candidate_model,
)


TRAIN_SOURCES = ("rockyou", "000webhost")
TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")
CHECKPOINTS = (1_000_000, 10_000_000, 100_000_000)
DEFAULT_OUTPUT = ROOT / "results" / "markov_pcfg" / "real_benchmark.json"
DEFAULT_REPORT = ROOT / "reports" / "member_C" / "real_benchmark.md"
SEED = 20261211


def compile_enumerator(destination: Path) -> Path:
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("g++ was not found on PATH")
    source = ROOT / "src" / "models" / "markov_pcfg" / "candidate_enumerator.cpp"
    executable = destination / "candidate_enumerator.exe"
    command = [
        compiler,
        "-O3",
        "-std=c++20",
        "-DNDEBUG",
        "-march=native",
        str(source),
        "-o",
        str(executable),
    ]
    print("Compiling candidate enumerator...", flush=True)
    subprocess.run(command, check=True, cwd=ROOT)
    return executable


def run_candidate_enumerator(
    executable: Path,
    model_path: Path,
    test_directory: Path,
    output_path: Path,
    max_guesses: int,
) -> dict:
    command = [
        str(executable),
        str(model_path),
        str(test_directory),
        str(output_path),
        str(max_guesses),
    ]
    subprocess.run(command, check=True, cwd=ROOT)

    checkpoints = {}
    summary = None
    exhausted = False
    for line in output_path.read_text(encoding="ascii").splitlines():
        fields = line.split("\t")
        if fields[0] == "CHECKPOINT":
            guesses = int(fields[1])
            checkpoints[guesses] = {
                source: int(fields[index + 2])
                for index, source in enumerate(TEST_SOURCES)
            }
        elif fields[0] == "SUMMARY":
            summary = {
                "generated_guesses": int(fields[1]),
                "elapsed_seconds": float(fields[2]),
            }
        elif fields[0] == "EXHAUSTED":
            exhausted = True
    if summary is None:
        raise RuntimeError("candidate enumerator did not write a summary")
    return {
        **summary,
        "exhausted_candidate_space": exhausted,
        "checkpoints": checkpoints,
    }


def add_rates(run: dict, test_counts: dict) -> dict:
    result = {}
    for guesses, hits_by_source in run["checkpoints"].items():
        result[guesses] = {
            source: {
                "hits": hits_by_source[source],
                "test_records": test_counts[source],
                "success_rate_pct": (
                    100.0 * hits_by_source[source] / test_counts[source]
                ),
            }
            for source in TEST_SOURCES
        }
    return result


def make_scenarios(training_results: dict, test_counts: dict) -> list[dict]:
    scenarios = []
    scenario_id = 0
    for train_source in TRAIN_SOURCES:
        run = training_results[train_source]["guessing"]
        rates = add_rates(run, test_counts)
        for test_source in TEST_SOURCES:
            scenario_id += 1
            scenarios.append(
                {
                    "scenario": scenario_id,
                    "train_source": train_source,
                    "test_source": test_source,
                    "same_site": train_source == test_source,
                    "checkpoints": {
                        str(guesses): rates.get(guesses, {}).get(test_source)
                        for guesses in CHECKPOINTS
                    },
                }
            )
    return scenarios


def aggregate_scenarios(scenarios: list[dict]) -> dict:
    result = {}
    for guesses in CHECKPOINTS:
        values = [
            row["checkpoints"][str(guesses)]["success_rate_pct"]
            for row in scenarios
            if row["checkpoints"][str(guesses)] is not None
        ]
        same_site = [
            row["checkpoints"][str(guesses)]["success_rate_pct"]
            for row in scenarios
            if row["same_site"] and row["checkpoints"][str(guesses)] is not None
        ]
        cross_site = [
            row["checkpoints"][str(guesses)]["success_rate_pct"]
            for row in scenarios
            if not row["same_site"] and row["checkpoints"][str(guesses)] is not None
        ]
        result[str(guesses)] = {
            "all_eight_mean_pct": sum(values) / len(values) if values else None,
            "same_site_mean_pct": (
                sum(same_site) / len(same_site) if same_site else None
            ),
            "cross_site_mean_pct": (
                sum(cross_site) / len(cross_site) if cross_site else None
            ),
        }
    return result


def write_markdown(path: Path, result: dict) -> None:
    beam_widths = {
        item["model"]["markov_beam_width_per_class_length"]
        for item in result["training"].values()
    }
    beam_width = max(beam_widths) if beam_widths else 0
    lines = [
        "# C 模块：真实课程数据 Markov-PCFG 联合模型实验",
        "",
        "## 实验设置",
        "",
        "- 使用课程指定的两份训练集和四份测试集；每个训练来源只训练一个模型。",
        "- 同一训练模型生成一条全局有序候选序列，并同时在四份测试集上计数。",
        "- 计分点为 1M、10M、100M；命中按测试口令去重。",
        "- 结构先验来自 PCFG；结构内终结符分布由 PCFG 频率与字符 Markov N-gram 几何融合。",
        (
            "- 终结符词表仅使用训练中观察到的片段（closed vocabulary）；"
            "候选由观察到的结构与片段词表笛卡尔积构成。"
            if beam_width == 0
            else "- 终结符词表包含训练观察片段及 Markov beam 扩展片段；"
            f"每个字符类别和长度最多补入 {beam_width:,} 个 beam 候选。"
        ),
        "- 结构只取训练中观察到的结构；未观察到的结构不会被生成。",
        "",
        "## 参数选择与训练规模",
        "",
        "| 训练来源 | 训练记录 | 结构数 | 观察片段数 | 扩展终结符数 | Markov 阶数 | Markov 融合权重 | 验证集覆盖率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for source, item in result["training"].items():
        model = item["model"]
        validation = item["validation"]
        lines.append(
            f"| {source} | {model['training_records']:,} | "
            f"{model['observed_structures']:,} | {model['observed_unique_segments']:,} | "
            f"{model['candidate_terminal_vocabulary']:,} | "
            f"{model['markov_order']} | {model['markov_terminal_fusion_weight']:.2f} | "
            f"{validation['validation_coverage_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 八个场景的猜测成功率",
            "",
            "| 场景 | 训练来源 | 测试来源 | 类型 | 1M | 10M | 100M |",
            "|---:|---|---|---|---:|---:|---:|",
        ]
    )
    for row in result["scenarios"]:
        values = []
        for guesses in CHECKPOINTS:
            item = row["checkpoints"].get(str(guesses))
            values.append(
                f"{item['success_rate_pct']:.3f}%"
                if item is not None
                else "未达到"
            )
        lines.append(
            f"| {row['scenario']} | {row['train_source']} | {row['test_source']} | "
            f"{'同站' if row['same_site'] else '跨站'} | "
            + " | ".join(values)
            + " |"
        )

    lines.extend(
        [
            "",
            "![八个场景的猜测成功率曲线](../../results/markov_pcfg/real_benchmark_scenarios.svg)",
            "",
            "## 同站与跨站平均表现",
            "",
            "| 猜测次数 | 八场景平均 | 同站平均 | 跨站平均 |",
            "|---:|---:|---:|---:|",
        ]
    )
    for guesses in CHECKPOINTS:
        row = result["aggregate"][str(guesses)]
        lines.append(
            f"| {guesses:,} | {row['all_eight_mean_pct']:.3f}% | "
            f"{row['same_site_mean_pct']:.3f}% | "
            f"{row['cross_site_mean_pct']:.3f}% |"
        )

    lines.extend(
        [
            "",
            f"![同站与跨站平均成功率](../../results/markov_pcfg/real_benchmark_site_comparison.svg)",
            "",
            "## 与课程课件参考基线比较",
            "",
            "下表中的 PassLLM、PCFG、Markov 数值来自课程课件的八场景平均参考结果；",
            "C 模块一列是本次在已划分数据上的实测八场景平均值。",
            "",
            "| 方法 | 1M | 10M | 100M |",
            "|---|---:|---:|---:|",
            "| PassLLM（课件参考） | 4.220% | 10.950% | 20.630% |",
            "| PCFG（课件参考） | 2.760% | 7.210% | 12.550% |",
            "| Markov（课件参考） | 1.240% | 4.180% | 8.560% |",
            f"| C Markov-PCFG（本次实测） | {result['aggregate']['1000000']['all_eight_mean_pct']:.3f}% | "
            f"{result['aggregate']['10000000']['all_eight_mean_pct']:.3f}% | "
            f"{result['aggregate']['100000000']['all_eight_mean_pct']:.3f}% |",
            "",
        ]
    )

    lines.extend(
        [
            "",
            "## 测试集概率覆盖",
            "",
            "| 训练来源 | 测试来源 | 覆盖率 | 支持子集平均 NLL |",
            "|---|---|---:|---:|",
        ]
    )
    for train_source, item in result["training"].items():
        for test_source, metrics in item["test_probability_metrics"].items():
            nll = metrics["mean_nll_supported"]
            nll_text = f"{nll:.6f}" if nll is not None else "N/A"
            lines.append(
                f"| {train_source} | {test_source} | "
                f"{metrics['coverage_pct']:.2f}% | {nll_text} |"
            )

    pilot = result.get("beam_expansion_pilot")
    if pilot:
        closed_hits = pilot["closed_vocab_1m_hits"]
        beam_hits = pilot["guessing"]["checkpoints"]["1000000"]
        lines.extend(
            [
                "",
                "## Markov beam 终结符扩展消融（RockYou 训练源，1M）",
                "",
                "beam 将验证集覆盖率和四个测试集的概率支持覆盖率略微提高，",
                "但 1M 排名命中没有稳定提升，因此正式八场景结果保留 closed-vocabulary 配置。",
                "",
                "| 测试来源 | Closed-vocab 命中 | Beam-2000 命中 | 差值 |",
                "|---|---:|---:|---:|",
            ]
        )
        for source in TEST_SOURCES:
            difference = beam_hits[source] - closed_hits[source]
            lines.append(
                f"| {source} | {closed_hits[source]:,} | {beam_hits[source]:,} | "
                f"{difference:+,} |"
            )
        lines.extend(
            [
                "",
                f"- 验证集覆盖率：{pilot['closed_vocab_validation_coverage_pct']:.2f}% → "
                f"{pilot['validation']['validation_coverage_pct']:.2f}%。",
                f"- RockYou 测试覆盖率：{pilot['closed_vocab_rockyou_coverage_pct']:.2f}% → "
                f"{pilot['test_probability_metrics']['rockyou']['coverage_pct']:.2f}%。",
                f"- 1M 训练和猜测耗时：{pilot['training_seconds']:.1f}s + "
                f"{pilot['guessing']['elapsed_seconds']:.2f}s（仅 RockYou 训练源试验）。",
            ]
        )

    lines.extend(
        [
            "",
            "## 解释与限制",
            "",
            "候选生成器在该有限候选空间内按联合概率精确进行全局降序枚举；每个候选只生成一次，",
            "因此重复猜测数为 0。测试集命中数按不同口令计数，同一测试口令最多命中一次。",
            "本实现用 PCFG 结构先验和 Markov N-gram 终结符模型进行联合概率排序。",
            (
                "当前正式结果使用 closed-vocabulary 终结符集合；未观察到的片段不会进入候选空间。"
                if beam_width == 0
                else "本次结果使用 Markov beam 扩展终结符集合；beam 之外的未见片段不会进入候选空间。"
            ),
            "覆盖率与这一限制需要和成功率一起解读。",
            "",
            "原始口令、候选口令和任何可用于登录的内容均未写入结果文件；结果仅包含聚合统计。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-guesses", type=int, default=100_000_000)
    parser.add_argument("--beam-width", type=int, default=MARKOV_BEAM_WIDTH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--train-sources",
        nargs="+",
        choices=TRAIN_SOURCES,
        default=list(TRAIN_SOURCES),
    )
    args = parser.parse_args()
    if args.max_guesses <= 0:
        parser.error("--max-guesses must be positive")
    if args.beam_width < 0:
        parser.error("--beam-width cannot be negative")

    with (ROOT / "reports" / "dataset_manifest.json").open(
        "r", encoding="utf-8"
    ) as stream:
        manifest = json.load(stream)
    if manifest.get("validation", {}).get("status") != "passed":
        raise RuntimeError("dataset manifest does not report successful validation")

    test_paths = {
        source: ROOT / "data" / "processed" / "test" / f"{source}_test.txt"
        for source in TEST_SOURCES
    }
    test_counts = {}
    for source, path in test_paths.items():
        with path.open("rb") as stream:
            test_counts[source] = sum(1 for _ in stream)
    if any(count != 100_000 for count in test_counts.values()):
        raise RuntimeError(f"unexpected test record counts: {test_counts}")

    result = {
        "scope": (
            "official_eight_scenario_closed_vocab_markov_pcfg"
            if args.beam_width == 0
            else "official_eight_scenario_beam_expanded_markov_pcfg"
        ),
        "dataset_seed": manifest["random_seed"],
        "validation_seed": SEED,
        "beam_width": args.beam_width,
        "max_guesses": args.max_guesses,
        "checkpoints": list(CHECKPOINTS),
        "test_record_counts": test_counts,
        "training": {},
    }

    with tempfile.TemporaryDirectory(prefix="nk_markov_pcfg_real_") as temp_name:
        temp = Path(temp_name)
        executable = compile_enumerator(temp)

        for train_source in args.train_sources:
            print(f"\n=== Training source: {train_source} ===", flush=True)
            train_path = (
                ROOT / "data" / "processed" / "train" / f"{train_source}_train.txt"
            )
            records = read_records(train_path)
            if len(records) != 1_000_000:
                raise RuntimeError(
                    f"{train_source} expected 1000000 training records, got {len(records)}"
                )

            started = time.perf_counter()
            print(
                "Selecting Markov order and fusion weight on an internal 10% holdout...",
                flush=True,
            )
            validation = select_hyperparameters(records, SEED, args.beam_width)
            print(
                f"selected order={validation['selected_order']} "
                f"lambda={validation['selected_markov_weight']:.2f} "
                f"validation_nll={validation['selected_validation_nll']:.6f} "
                f"coverage={validation['validation_coverage_pct']:.2f}%",
                flush=True,
            )

            print("Fitting final model on all 1,000,000 training records...", flush=True)
            stats = build_stats(records)
            ngram_counts, ngram_totals = build_ngram_counts(stats["segment_counts"])
            components = build_component_logs(
                stats,
                validation["selected_order"],
                ngram_counts,
                ngram_totals,
                beam_width=args.beam_width,
            )
            terminal_logs = fuse_component_logs(
                components, validation["selected_markov_weight"]
            )
            training_seconds = time.perf_counter() - started

            test_probability_metrics = {}
            for test_source, test_path in test_paths.items():
                test_records = read_records(test_path)
                test_probability_metrics[test_source] = evaluate_records(
                    test_records, stats, terminal_logs
                )
                del test_records

            model_metadata = describe_model(
                stats,
                validation["selected_order"],
                validation["selected_markov_weight"],
                terminal_logs,
                args.beam_width,
            )
            model_path = temp / f"{train_source}_hybrid.mpc"
            write_candidate_model(model_path, stats, terminal_logs)

            guess_output = temp / f"{train_source}_hybrid.tsv"
            print(
                f"Generating up to {args.max_guesses:,} globally ranked unique candidates...",
                flush=True,
            )
            guessing = run_candidate_enumerator(
                executable,
                model_path,
                ROOT / "data" / "processed" / "test",
                guess_output,
                args.max_guesses,
            )
            result["training"][train_source] = {
                "model": model_metadata,
                "validation": validation,
                "training_seconds": training_seconds,
                "test_probability_metrics": test_probability_metrics,
                "guessing": guessing,
            }
            print(
                f"{train_source}: generated={guessing['generated_guesses']:,} "
                f"seconds={guessing['elapsed_seconds']:.2f}",
                flush=True,
            )
            del records, stats, ngram_counts, ngram_totals, components, terminal_logs

    if set(args.train_sources) == set(TRAIN_SOURCES):
        result["scenarios"] = make_scenarios(result["training"], test_counts)
        result["aggregate"] = aggregate_scenarios(result["scenarios"])
    else:
        result["scenarios"] = []
        result["aggregate"] = {}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if result["scenarios"]:
        from scripts.plot_real_benchmark import plot_results

        plot_results(result, ROOT / "results" / "markov_pcfg")
        write_markdown(args.report, result)
        csv_path = args.output.with_suffix(".csv")
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "scenario",
                    "train_source",
                    "test_source",
                    "site_relation",
                    "guesses",
                    "hits",
                    "test_records",
                    "success_rate_pct",
                ]
            )
            for scenario in result["scenarios"]:
                for guesses in CHECKPOINTS:
                    metrics = scenario["checkpoints"].get(str(guesses))
                    if metrics is None:
                        continue
                    writer.writerow(
                        [
                            scenario["scenario"],
                            scenario["train_source"],
                            scenario["test_source"],
                            "same" if scenario["same_site"] else "cross",
                            guesses,
                            metrics["hits"],
                            metrics["test_records"],
                            f"{metrics['success_rate_pct']:.8f}",
                        ]
                    )
        print(f"\nJSON: {args.output}", flush=True)
        print(f"CSV: {csv_path}", flush=True)
        print(f"Report: {args.report}", flush=True)
    else:
        print(f"\nPartial training-source result written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
