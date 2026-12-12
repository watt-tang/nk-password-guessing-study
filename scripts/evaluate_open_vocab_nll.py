"""Evaluate normalized password-model probabilities on the eight course splits.

This is a probability-quality audit only: it does not generate, enumerate,
rank, export, or count guessed password candidates.
"""
from __future__ import annotations
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.markov_pcfg.open_vocab import (
    CharacterNgramModel,
    StructureGrammar,
    build_stats,
    evaluate_open_records,
)
from src.models.markov_pcfg.real_model import read_records

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SOURCES = ("rockyou", "000webhost")
TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")
OUT = ROOT / "results" / "markov_pcfg" / "open_vocab_nll_evaluation.json"
CSV = ROOT / "results" / "markov_pcfg" / "open_vocab_nll_evaluation.csv"
CHECKPOINT = ROOT / "results" / "markov_pcfg" / "open_vocab_nll_checkpoint.json"
REPORT = ROOT / "reports" / "member_C" / "open_vocab_nll_evaluation.md"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_one(train_source: str, test_source: str, stats: dict,
                 grammar: StructureGrammar, params: dict,
                 forward: CharacterNgramModel,
                 reverse: CharacterNgramModel) -> dict:
    test_path = ROOT / "data" / "processed" / "test" / f"{test_source}_test.txt"
    records = read_records(test_path)
    started = time.perf_counter()
    raw = evaluate_open_records(
        records=records,
        stats=stats,
        terminal_logs={},
        structure_logs={},
        grammar=grammar,
        rho=float(params["terminal_markov_mass"]),
        eta=float(params["structure_grammar_mass"]),
        order=int(params["order"]),
        forward_weight=float(params["forward_weight"]),
        forward_model=forward,
        reverse_model=reverse,
    )
    elapsed = time.perf_counter() - started
    # represented_records is intentionally omitted: with no finite candidate
    # list loaded, it would not be a meaningful candidate-coverage statistic.
    return {
        "scenario": f"{train_source}->{test_source}",
        "train_source": train_source,
        "test_source": test_source,
        "test_records": raw["records"],
        "mean_nll_nats_per_password": raw["mean_nll"],
        "cross_entropy_bits_per_password": raw["mean_nll"] / math.log(2.0),
        "elapsed_seconds": elapsed,
        "evaluation_kind": "normalized_probability_scoring_only",
    }


def main():
    manifest = load_json(ROOT / "reports" / "dataset_manifest.json")
    if manifest.get("validation", {}).get("status") != "passed":
        raise RuntimeError("Dataset manifest validation is not passed.")

    result = {
        "scope": "eight_scenario_open_vocab_probability_quality_audit",
        "not_a_guess_success_benchmark": True,
        "candidate_generation_or_ranking_performed": False,
        "dataset_seed": manifest["random_seed"],
        "training": {},
        "scenarios": [],
        "status": "running",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    for train_index, train_source in enumerate(TRAIN_SOURCES, 1):
        train_path = ROOT / "data" / "processed" / "train" / f"{train_source}_train.txt"
        validation_path = ROOT / "results" / "markov_pcfg" / f"open_vocab_validation_{train_source}.json"
        if not validation_path.is_file():
            raise FileNotFoundError(f"Missing cached validation result: {validation_path}")
        validation = load_json(validation_path)
        params = validation["selected"]
        print(f"TRAIN {train_source}: loading 1M records; params={json.dumps(params)}", flush=True)

        train_records = read_records(train_path)
        if len(train_records) != 1_000_000:
            raise RuntimeError(f"{train_source}: expected 1M records, got {len(train_records)}")
        stats = build_stats(train_records)
        grammar = StructureGrammar(stats["structure_counts"], stats["record_count"])
        forward = CharacterNgramModel(stats["segment_counts"], int(params["order"]), False)
        reverse = CharacterNgramModel(stats["segment_counts"], int(params["order"]), True)
        result["training"][train_source] = {
            "training_records": len(train_records),
            "training_unique_passwords": len(set(train_records)),
            "selected_parameters": params,
            "validation_seed": validation["seed"],
            "validation_unique_passwords": validation["validation_unique_passwords"],
        }

        for test_index, test_source in enumerate(TEST_SOURCES, 1):
            scenario = evaluate_one(train_source, test_source, stats, grammar,
                                    params, forward, reverse)
            result["scenarios"].append(scenario)
            result["status"] = "running"
            result["completed_scenarios"] = len(result["scenarios"])
            CHECKPOINT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"CHECKPOINT {len(result['scenarios'])}/8 "
                f"{scenario['scenario']}: NLL={scenario['mean_nll_nats_per_password']:.6f}, "
                f"seconds={scenario['elapsed_seconds']:.1f}",
                flush=True,
            )
        del train_records, stats, grammar, forward, reverse

    result["status"] = "completed"
    result["completed_scenarios"] = 8
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    CHECKPOINT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    with CSV.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["scenario", "train_source", "test_source", "test_records",
                  "mean_nll_nats_per_password", "cross_entropy_bits_per_password",
                  "elapsed_seconds", "evaluation_kind"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["scenarios"])

    lines = [
        "# C 模块八场景概率质量评估",
        "",
        "> 本报告仅评估归一化模型对固定测试样本的概率质量（NLL / cross-entropy）；不生成、枚举、排序候选口令，不计算猜测命中率。",
        "",
        "## 训练参数",
        "",
        "| 训练来源 | 记录数 | 不同口令数 | 阶数 | 正向权重 | Markov 质量 | Grammar 质量 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for source, item in result["training"].items():
        p = item["selected_parameters"]
        lines.append(
            f"| {source} | {item['training_records']:,} | {item['training_unique_passwords']:,} "
            f"| {p['order']} | {p['forward_weight']:.2f} | "
            f"{p['terminal_markov_mass']:.2f} | {p['structure_grammar_mass']:.2f} |"
        )
    lines.extend([
        "",
        "## 八场景结果",
        "",
        "| 场景 | 测试记录数 | Mean NLL (nats/password) | Cross-entropy (bits/password) | 用时(s) |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in result["scenarios"]:
        lines.append(
            f"| {row['scenario']} | {row['test_records']:,} "
            f"| {row['mean_nll_nats_per_password']:.6f} "
            f"| {row['cross_entropy_bits_per_password']:.6f} "
            f"| {row['elapsed_seconds']:.1f} |"
        )
    lines.extend([
        "",
        "## 解释",
        "",
        "- NLL 越低，表示模型对测试样本分配的平均概率越高。",
        "- NLL 不是课程的 1M/10M/100M 猜测成功率，不能与 PPT 的猜测成功率直接比较。",
        "- 所有超参数来自各训练来源内部的既有验证文件；最终四份测试数据仅用于一次概率质量评估。",
        "- 结果不包含候选生成、排序、命中计数或成功率推断。",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"COMPLETE: wrote {OUT}, {CSV}, {REPORT}", flush=True)


if __name__ == "__main__":
    main()


