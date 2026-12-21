"""Build the existing-results eight-scenario x three-budget comparison table.

Reads the archived tangjian open-vocabulary result and the FusionEqual3
metrics from the Ding Ziang branch through git (no checkout/merge), and writes
the 24-row long table plus a human-readable Markdown report.
"""
from __future__ import annotations

import csv
import io
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "fusion_equal4"
REPORT = ROOT / "reports" / "fusion_equal4"
TESTS = ("rockyou", "000webhost", "taobao", "libero")
TRAINS = ("rockyou", "000webhost")
BUDGETS = (1_000_000, 10_000_000, 100_000_000)
DING_BRANCH = "origin/丁子昂"


def git_show(path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{DING_BRANCH}:{path}"], cwd=ROOT
    ).decode("utf-8")


def wilson_interval(pct: float, n: int = 100_000, z: float = 1.959963984540054):
    p = pct / 100.0
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return 100.0 * max(0.0, centre - half), 100.0 * min(1.0, centre + half)


def main() -> None:
    c_result = json.loads(
        (ROOT / "results" / "markov_pcfg" / "open_vocab_benchmark.json").read_text(
            encoding="utf-8"
        )
    )
    c_cells = {}
    for row in c_result["scenarios"]:
        for budget in BUDGETS:
            metric = row["checkpoints"][str(budget)]
            c_cells[row["scenario"], budget] = {
                "hits": metric["hits"],
                "rate": metric["success_rate_pct"],
            }
    f3_rows = list(
        csv.DictReader(io.StringIO(git_show("reports/group_fusion_equal3/metrics.csv")))
    )
    f3_cells = {}
    for row in f3_rows:
        f3_cells[int(row["scenario_id"]), int(row["budget"])] = {
            "hits": int(row["hits"]),
            "rate": float(row["success_rate_pct"]),
        }

    rows = []
    for train in TRAINS:
        for test in TESTS:
            scenario = TRAINS.index(train) * 4 + TESTS.index(test) + 1
            for budget in BUDGETS:
                c = c_cells[scenario, budget]
                f3 = f3_cells[scenario, budget]
                delta = c["rate"] - f3["rate"]
                rows.append(
                    {
                        "scenario": scenario,
                        "train_source": train,
                        "test_source": test,
                        "same_site": train == test,
                        "budget": budget,
                        "open_vocab_hits": c["hits"],
                        "open_vocab_pct": round(c["rate"], 6),
                        "fusion_equal3_hits": f3["hits"],
                        "fusion_equal3_pct": round(f3["rate"], 6),
                        "delta_c_minus_f3_pp": round(delta, 6),
                        "relative_c_vs_f3_pct": round(100.0 * (c["rate"] / f3["rate"] - 1.0), 4),
                        "winner": "C" if delta > 0 else ("FusionEqual3" if delta < 0 else "tie"),
                        "c_wilson_low_pct": round(wilson_interval(c["rate"])[0], 4),
                        "c_wilson_high_pct": round(wilson_interval(c["rate"])[1], 4),
                        "f3_wilson_low_pct": round(wilson_interval(f3["rate"])[0], 4),
                        "f3_wilson_high_pct": round(wilson_interval(f3["rate"])[1], 4),
                        "binomial_se_pp": round(
                            math.sqrt((c["rate"] / 100 * (1 - c["rate"] / 100) / 100000)
                                      + (f3["rate"] / 100 * (1 - f3["rate"] / 100) / 100000)) * 100,
                            4,
                        ),
                    }
                )
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (OUT / "existing_24_cells.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 现有双方结果：八场景 × 三预算 24 项对照",
        "",
        "来源：tangjian 的 [open_vocab_benchmark.json](../../results/markov_pcfg/open_vocab_benchmark.json)，",
        "以及丁子昂分支 `reports/group_fusion_equal3/metrics.csv`（经 `git show` 只读读取）。",
        "两者均使用课程固定划分，每格为命中不同测试口令数 / 100,000。",
        "",
        "## 24 项明细",
        "",
        "| # | 场景 | 训练 → 测试 | 预算 | Open-Vocab Markov-PCFG | FusionEqual3 | 差值 (C−F3, pp) | 胜者 |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['scenario']} | {row['train_source']}→{row['test_source']} | "
            f"{'同站' if row['same_site'] else '跨站'} | {row['budget']:,} | "
            f"{row['open_vocab_pct']:.3f}% | {row['fusion_equal3_pct']:.3f}% | "
            f"{row['delta_c_minus_f3_pp']:+.3f} | {row['winner']} |"
        )

    lines += [
        "",
        "## 八场景平均值与胜负统计",
        "",
        "| 预算 | C 八场景平均 | FusionEqual3 八场景平均 | 差值 (C−F3, pp) | C 胜/负 |",
        "|---:|---:|---:|---:|---|",
    ]
    for budget in BUDGETS:
        selected = [row for row in rows if row["budget"] == budget]
        c_mean = sum(row["open_vocab_pct"] for row in selected) / 8
        f_mean = sum(row["fusion_equal3_pct"] for row in selected) / 8
        wins = sum(row["delta_c_minus_f3_pp"] > 0 for row in selected)
        lines.append(
            f"| {budget:,} | {c_mean:.3f}% | {f_mean:.3f}% | {c_mean - f_mean:+.3f} | {wins}/{8 - wins} |"
        )
    lines += [
        "",
        "## 可信度边界（简版）",
        "",
        "- 两个方法共享同一测试集，成功率为固定有限样本的比例；每格 100,000 条。",
        "  单模型比例的二项抽样标准误约 `sqrt(p(1-p)/100000)`，在 17% 附近约 0.12 个百分点；",
        "  表中 `binomial_se_pp` 为两独立比例的保守标准误上界，逐格 95% Wilson 区间见 CSV。",
        "- 两个比较结果不是预先注册的盲评测：C 的开放词表版本、F3 的融合比例及 1 亿延伸均在",
        "  同一固定测试划分上做过结果知情的探索。故表中的胜负是描述性比较，不是对未见站点或",
        "  新划分的泛化保证。",
        "- C 的模型与参数在训练来源内部去重 holdout 上选择，最终用全部 1,000,000 条训练记录重训；",
        "  F3 没有验证选择流程，且按历史记录保留重复候选并计入预算。",
        "- 本次未重跑 C 或 F3 的全量 1 亿候选；只读取其已归档的聚合结果并核对字段与来源。",
        "",
    ]
    (REPORT / "existing_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(OUT / "existing_24_cells.csv")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
