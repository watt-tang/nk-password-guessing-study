"""Train and evaluate the open-vocabulary Markov-PCFG model on all 8 scenarios."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_markov_pcfg_benchmark import (  # noqa: E402
    CHECKPOINTS,
    TEST_SOURCES,
    TRAIN_SOURCES,
    aggregate_scenarios,
    compile_enumerator,
    make_scenarios,
    run_candidate_enumerator,
)
from src.models.markov_pcfg.open_vocab import (  # noqa: E402
    CharacterNgramModel,
    build_stats,
    build_structure_vocabulary,
    build_terminal_vocabulary,
    describe_open_model,
    evaluate_open_records,
    select_open_hyperparameters,
    write_open_candidate_model,
)
from src.models.markov_pcfg.real_model import read_records  # noqa: E402


DEFAULT_OUTPUT = ROOT / "results" / "markov_pcfg" / "open_vocab_benchmark.json"
DEFAULT_REPORT = ROOT / "reports" / "member_C" / "open_vocab_benchmark.md"
SEED = 20261211

TEACHER_BEST = {
    1: (5.657, 21.062, 40.628),
    2: (1.983, 6.068, 11.509),
    3: (1.460, 4.943, 13.807),
    4: (11.979, 22.686, 34.395),
    5: (2.727, 8.606, 18.048),
    6: (4.281, 10.437, 17.961),
    7: (0.848, 2.629, 6.714),
    8: (5.202, 11.917, 21.967),
}
TEACHER_MEAN = {1_000_000: 4.220, 10_000_000: 10.950, 100_000_000: 20.630}
RELATIVE_MARGIN = 0.20
REQUIRED_CELL_FRACTION = 0.80


def _target_analysis(scenarios: list[dict], aggregate: dict) -> dict:
    cells = []
    for scenario in scenarios:
        scenario_id = scenario["scenario"]
        for index, guesses in enumerate(CHECKPOINTS):
            measured = scenario["checkpoints"].get(str(guesses))
            baseline = TEACHER_BEST[scenario_id][index]
            rate = measured["success_rate_pct"] if measured else None
            target = baseline * (1.0 + RELATIVE_MARGIN)
            cells.append(
                {
                    "scenario": scenario_id,
                    "guesses": guesses,
                    "measured_pct": rate,
                    "teacher_best_pct": baseline,
                    "target_pct": target,
                    "relative_improvement_pct": (
                        100.0 * (rate / baseline - 1.0) if rate is not None else None
                    ),
                    "passed": rate is not None and rate > target,
                }
            )

    passed = sum(cell["passed"] for cell in cells)
    required = int(len(cells) * REQUIRED_CELL_FRACTION + 0.999999)
    means = {}
    mean_targets_passed = True
    for guesses in CHECKPOINTS:
        measured = aggregate[str(guesses)]["all_eight_mean_pct"]
        baseline = TEACHER_MEAN[guesses]
        target = baseline * (1.0 + RELATIVE_MARGIN)
        means[str(guesses)] = {
            "measured_pct": measured,
            "teacher_best_mean_pct": baseline,
            "target_pct": target,
            "relative_improvement_pct": 100.0 * (measured / baseline - 1.0),
            "passed": measured > target,
        }
        mean_targets_passed = mean_targets_passed and measured > target

    return {
        "relative_margin_required_pct": 100.0 * RELATIVE_MARGIN,
        "cell_pass_count": passed,
        "cell_count": len(cells),
        "cell_pass_fraction_pct": 100.0 * passed / len(cells),
        "cell_passes_required": required,
        "mean_targets": means,
        "all_mean_targets_passed": mean_targets_passed,
        "comprehensive_target_achieved": passed >= required and mean_targets_passed,
        "cells": cells,
    }


def write_report(path: Path, result: dict) -> None:
    target = result["target_analysis"]
    lines = [
        "# C 模块：开放词表 Markov-PCFG 八场景实验",
        "",
        "## 研究目标与评测协议",
        "",
        "- 使用课程规定的 RockYou、000webhost 两份 100 万条训练集，以及四份各 10 万种不同口令的测试集。",
        "- 两个训练来源分别训练独立模型；每个模型按同一全局猜测顺序评价四份测试集。",
        "- 计分点为 1M、10M、100M，成功率分母为对应测试集 100,000 种不同口令。",
        "- 数据文件、随机种子、训练/测试隔离规则沿用已通过校验的课程数据清单，不重新抽样。",
        "",
        "## 模型改进",
        "",
        "1. 终结符由封闭词表改为开放词表：对每个字符类别和片段长度建立位置条件、长度条件的字符 N-gram。",
        "2. 正向与反向字符 Markov 分布组成归一化混合，改善前缀、后缀及位置分布建模。",
        "3. 终结符概率采用经验片段分布与全字符空间 Markov 分布的概率混合；未见片段获得非零概率。",
        "4. 结构层由完整结构频数扩展为长度受限的 run-token Markov grammar，并与经验结构分布混合。",
        "5. 结构和终结符的模型概率在完整定义空间中归一化；有限 beam 只截取候选列表，不把遗漏尾部质量重新分配给保留候选。",
        "6. 参数只通过训练来源内部、按不同口令分组的 holdout 选择；最终模型使用全部 100 万条训练记录重训。",
        "",
        "## 参数与候选空间",
        "",
        "| 训练来源 | 结构数（观察） | 结构候选数 | 片段数（观察） | 片段候选数 | N-gram 阶数 | 正向权重 | Markov 终结符质量 | Grammar 结构质量 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source, item in result["training"].items():
        model = item["model"]
        lines.append(
            f"| {source} | {model['observed_structures']:,} | {model['candidate_structures']:,} | "
            f"{model['observed_unique_segments']:,} | {model['candidate_terminal_vocabulary']:,} | "
            f"{model['markov_order']} | {model['forward_markov_weight']:.2f} | "
            f"{model['terminal_markov_mass']:.2f} | {model['structure_grammar_mass']:.2f} |"
        )
    for source, item in result["training"].items():
        selected = item["validation"].get("selected", {})
        if "validation_nll_unique" in selected:
            lines.append(
                f"- {source} 内部去重 holdout：{item['validation']['validation_unique_passwords']:,} "
                f"种不同口令；选中模型 unique-NLL={selected['validation_nll_unique']:.6f}，"
                f"频率加权 NLL={selected['validation_nll_frequency_weighted']:.6f}。"
            )

    lines.extend(
        [
            "",
            "## 八个场景实测成功率",
            "",
            "| 场景 | 训练来源 | 测试来源 | 类型 | 1M | 10M | 100M |",
            "|---:|---|---|---|---:|---:|---:|",
        ]
    )
    for row in result["scenarios"]:
        rates = [
            row["checkpoints"][str(guesses)]["success_rate_pct"]
            for guesses in CHECKPOINTS
        ]
        lines.append(
            f"| {row['scenario']} | {row['train_source']} | {row['test_source']} | "
            f"{'同站' if row['same_site'] else '跨站'} | "
            + " | ".join(f"{rate:.3f}%" for rate in rates)
            + " |"
        )

    lines.extend(
        [
            "",
            "## 八场景平均表现",
            "",
            "| 猜测次数 | 八场景平均 | 同站平均 | 跨站平均 | PassLLM 参考 | 相对提升 | +20%目标 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for guesses in CHECKPOINTS:
        mean = result["aggregate"][str(guesses)]
        comparison = target["mean_targets"][str(guesses)]
        lines.append(
            f"| {guesses:,} | {mean['all_eight_mean_pct']:.3f}% | "
            f"{mean['same_site_mean_pct']:.3f}% | {mean['cross_site_mean_pct']:.3f}% | "
            f"{comparison['teacher_best_mean_pct']:.3f}% | "
            f"{comparison['relative_improvement_pct']:+.2f}% | "
            f"{'通过' if comparison['passed'] else '未通过'} ({comparison['target_pct']:.3f}%) |"
        )

    lines.extend(
        [
            "",
            "## 与课件逐场景最高参考值比较",
            "",
            "每个场景每个计分点均取课件 PassLLM、PCFG、Markov 三者中的最高值；要求严格超过该值 20%。",
            "",
            "| 场景 | 猜测次数 | 本模型 | 课件最高 | +20%目标 | 相对提升 | 结果 |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for cell in target["cells"]:
        lines.append(
            f"| {cell['scenario']} | {cell['guesses']:,} | "
            f"{cell['measured_pct']:.3f}% | {cell['teacher_best_pct']:.3f}% | "
            f"{cell['target_pct']:.3f}% | {cell['relative_improvement_pct']:+.2f}% | "
            f"{'通过' if cell['passed'] else '未通过'} |"
        )

    lines.extend(
        [
            "",
            "## 目标验收",
            "",
            f"- 逐场景计分单元超过课件最高值 20%：{target['cell_pass_count']}/{target['cell_count']} "
            f"({target['cell_pass_fraction_pct']:.1f}%)；要求至少 {target['cell_passes_required']} 项。",
            f"- 三个八场景平均值均超过课件参考均值 20%：{'是' if target['all_mean_targets_passed'] else '否'}。",
            f"- 综合目标：{'已达成' if target['comprehensive_target_achieved'] else '尚未达成'}。",
            "",
            "## 概率覆盖与效率",
            "",
            "| 训练来源 | 测试来源 | 有限候选覆盖率 | 完整模型平均 NLL |",
            "|---|---|---:|---:|",
        ]
    )
    for train_source, item in result["training"].items():
        for test_source, metrics in item["test_probability_metrics"].items():
            lines.append(
                f"| {train_source} | {test_source} | "
                f"{metrics['candidate_coverage_pct']:.2f}% | {metrics['mean_nll']:.6f} |"
            )

    lines.extend(
        [
            "",
            "## 复现与限制",
            "",
            "运行：`python scripts/run_open_vocab_benchmark.py --terminal-beam-width 2000 --structure-width 100000`。",
            "候选枚举器对写入候选模型的有限结构/片段列表进行全局降序枚举；beam 外的尾部候选不在本次实际猜测列表中。",
            "因此，完整概率模型 NLL 与有限候选列表 coverage 分开报告。所有成功率均由本地 C++ 枚举器实际命中计数得到，不从 NLL 推算。",
            "原始口令和生成的完整候选列表不写入结果文件；结果仅保存聚合命中数、概率指标和模型配置。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-guesses", type=int, default=100_000_000)
    parser.add_argument("--terminal-beam-width", type=int, default=2_000)
    parser.add_argument("--structure-width", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--train-sources", nargs="+", choices=TRAIN_SOURCES, default=list(TRAIN_SOURCES)
    )
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--force-validation", action="store_true")
    args = parser.parse_args()
    if args.max_guesses <= 0 or args.terminal_beam_width < 0 or args.structure_width < 0:
        parser.error("guess count must be positive and beam widths cannot be negative")

    manifest = json.loads((ROOT / "reports" / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("validation", {}).get("status") != "passed":
        raise RuntimeError("course dataset manifest has not passed validation")

    test_paths = {
        source: ROOT / "data" / "processed" / "test" / f"{source}_test.txt"
        for source in TEST_SOURCES
    }
    test_counts = {source: sum(1 for _ in path.open("rb")) for source, path in test_paths.items()}
    if any(count != 100_000 for count in test_counts.values()):
        raise RuntimeError(f"unexpected course test record counts: {test_counts}")

    result = {
        "scope": "official_eight_scenario_open_vocabulary_markov_pcfg",
        "dataset_seed": manifest["random_seed"],
        "validation_seed": SEED,
        "max_guesses": args.max_guesses,
        "terminal_beam_width": args.terminal_beam_width,
        "structure_width": args.structure_width,
        "checkpoints": list(CHECKPOINTS),
        "test_record_counts": test_counts,
        "training": {},
    }

    with tempfile.TemporaryDirectory(prefix="nk_open_vocab_mpcfg_") as temporary:
        temp = Path(temporary)
        executable = compile_enumerator(temp)

        for train_source in args.train_sources:
            print(f"\n=== Open-vocabulary training source: {train_source} ===", flush=True)
            train_path = ROOT / "data" / "processed" / "train" / f"{train_source}_train.txt"
            records = read_records(train_path)
            if len(records) != 1_000_000:
                raise RuntimeError(f"{train_source}: expected 1,000,000 records, got {len(records)}")

            validation_started = time.perf_counter()
            validation_path = ROOT / "results" / "markov_pcfg" / f"open_vocab_validation_{train_source}.json"
            if args.skip_validation:
                selected = {
                    "order": 4,
                    "forward_weight": 0.5,
                    "terminal_markov_mass": 0.25,
                    "structure_grammar_mass": 0.10,
                }
                validation = {"selected": selected, "skipped": True}
            elif validation_path.is_file() and not args.force_validation:
                validation = json.loads(validation_path.read_text(encoding="utf-8"))
                selected = validation["selected"]
                print(f"reusing cached internal validation: {validation_path}", flush=True)
            else:
                validation = select_open_hyperparameters(records, SEED)
                selected = validation["selected"]
                validation_path.parent.mkdir(parents=True, exist_ok=True)
                validation_path.write_text(
                    json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            validation_seconds = time.perf_counter() - validation_started
            print(
                "selected " + json.dumps(selected, ensure_ascii=False)
                + f" validation_seconds={validation_seconds:.1f}",
                flush=True,
            )

            model_started = time.perf_counter()
            stats = build_stats(records)
            structure_logs, grammar = build_structure_vocabulary(
                stats, args.structure_width, selected["structure_grammar_mass"]
            )
            terminal_logs = build_terminal_vocabulary(
                stats,
                selected["order"],
                selected["terminal_markov_mass"],
                selected["forward_weight"],
                args.terminal_beam_width,
            )
            model_build_seconds = time.perf_counter() - model_started
            model_metadata = describe_open_model(
                stats,
                terminal_logs,
                structure_logs,
                selected,
                args.terminal_beam_width,
                args.structure_width,
            )
            print(
                f"model structures={model_metadata['candidate_structures']:,} "
                f"terminals={model_metadata['candidate_terminal_vocabulary']:,} "
                f"build_seconds={model_build_seconds:.1f}",
                flush=True,
            )

            forward_model = CharacterNgramModel(stats["segment_counts"], selected["order"], False)
            reverse_model = CharacterNgramModel(stats["segment_counts"], selected["order"], True)
            test_probability_metrics = {}
            for test_source, test_path in test_paths.items():
                test_records = read_records(test_path)
                test_probability_metrics[test_source] = evaluate_open_records(
                    test_records,
                    stats,
                    terminal_logs,
                    structure_logs,
                    grammar,
                    selected["terminal_markov_mass"],
                    selected["structure_grammar_mass"],
                    selected["order"],
                    selected["forward_weight"],
                    forward_model=forward_model,
                    reverse_model=reverse_model,
                )
                print(
                    f"coverage {train_source}->{test_source}="
                    f"{test_probability_metrics[test_source]['candidate_coverage_pct']:.2f}%",
                    flush=True,
                )
                del test_records

            model_path = temp / f"{train_source}_open_vocab.mpc"
            write_open_candidate_model(model_path, terminal_logs, structure_logs)
            guess_output = temp / f"{train_source}_open_vocab.tsv"
            print(f"enumerating {args.max_guesses:,} candidates...", flush=True)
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
                "validation_seconds": validation_seconds,
                "model_build_seconds": model_build_seconds,
                "test_probability_metrics": test_probability_metrics,
                "guessing": guessing,
            }
            print(
                f"{train_source}: generated={guessing['generated_guesses']:,} "
                f"enumeration_seconds={guessing['elapsed_seconds']:.1f}",
                flush=True,
            )
            del records, stats, structure_logs, terminal_logs, grammar
            del forward_model, reverse_model
            gc.collect()

    if set(args.train_sources) == set(TRAIN_SOURCES):
        result["scenarios"] = make_scenarios(result["training"], test_counts)
        result["aggregate"] = aggregate_scenarios(result["scenarios"])
        result["target_analysis"] = _target_analysis(result["scenarios"], result["aggregate"])
    else:
        result["scenarios"] = []
        result["aggregate"] = {}
        result["target_analysis"] = None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if result["scenarios"]:
        csv_path = args.output.with_suffix(".csv")
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["scenario", "train_source", "test_source", "site_relation", "guesses", "hits", "test_records", "success_rate_pct"]
            )
            for scenario in result["scenarios"]:
                for guesses in CHECKPOINTS:
                    metrics = scenario["checkpoints"][str(guesses)]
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
        write_report(args.report, result)
        print(f"\nJSON: {args.output}\nCSV: {csv_path}\nReport: {args.report}", flush=True)
        print(
            f"TARGET: {result['target_analysis']['cell_pass_count']}/24 cells >20% margin; "
            f"comprehensive={result['target_analysis']['comprehensive_target_achieved']}",
            flush=True,
        )
    else:
        print(f"partial result written to {args.output}", flush=True)


if __name__ == "__main__":
    main()

