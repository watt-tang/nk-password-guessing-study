"""Produce B's aggregate comparison, runtime record, figures and analysis."""
from collections import Counter, defaultdict
import csv
from html import escape
import json
import math
import os
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model
import experiment
import evaluate_guesses as evaluation

REPORTS = experiment.REPORTS
LABELS = {model.METHODS[0]: "原始 PCFG", model.METHODS[1]: "位置条件 PCFG", model.METHODS[2]: "位置条件＋回退 PCFG"}


def training_diagnostics():
    output = {}
    for source in experiment.SOURCES:
        body = json.loads((model.ARTIFACTS / "position" / source / "counts.json").read_text(encoding="utf-8"))
        rows = []
        for symbol in ("D2", "D4", "Y1"):
            contexts = {pos: body["contexts"].get(f"{symbol}@{pos}", {}) for pos in ("whole", "prefix", "middle", "suffix")}
            all_values = Counter()
            for values in contexts.values(): all_values.update(values)
            prefix, suffix = contexts["prefix"], contexts["suffix"]
            np, ns = sum(prefix.values()), sum(suffix.values())
            js = 0.0 if np and ns else None
            if js is not None:
                for word in prefix.keys() | suffix.keys():
                    p, q = prefix.get(word, 0) / np, suffix.get(word, 0) / ns
                    average = (p + q) / 2
                    if p: js += .5 * p * math.log2(p / average)
                    if q: js += .5 * q * math.log2(q / average)
            rows.append({"symbol": symbol, "global_vocabulary": len(all_values), "prefix_occurrences": np, "suffix_occurrences": ns, "prefix_vocabulary": len(prefix), "suffix_vocabulary": len(suffix), "prefix_vs_suffix_js_bits": js, "prefix_fraction_of_global_vocabulary": len(prefix) / len(all_values) if all_values else None, "suffix_fraction_of_global_vocabulary": len(suffix) / len(all_values) if all_values else None})
        output[source] = rows
    model.save_json(REPORTS / "training_position_diagnostic.json", {"training_only": True, "uses_exact_pinned_parser": True, "rows": output})
    return output


def bars(path, title, categories, data):
    width, height = 1100, 610
    left, right, top, bottom = 80, 40, 75, 190
    pw, ph = width - left - right, height - top - bottom
    colors = ("#2563eb", "#d97706", "#059669")
    maximum = max((data[m].get(c, 0) for m in model.METHODS for c in categories), default=1) or 1
    ceiling = max(5, min(100, int(maximum // 5 + 1) * 5))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="{left}" y="28" font-family="Arial" font-size="20">{escape(title)}</text>', '<text x="80" y="50" font-family="Arial" font-size="12">Pooled category hit rate across 8 scenarios; 10M guesses per model. Not the official macro ranking.</text>']
    for i in range(6):
        value = ceiling * i / 5; y = top + ph * (1 - i / 5)
        parts += [f'<path d="M {left} {y:.2f} H {left + pw}" stroke="#e2e8f0"/>', f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" font-family="Arial" font-size="12">{value:.1f}%</text>']
    slot = pw / max(1, len(categories)); bw = slot * .22
    for i, category in enumerate(categories):
        center = left + (i + .5) * slot
        for j, method in enumerate(model.METHODS):
            value = data[method].get(category, 0); bh = ph * value / ceiling
            parts.append(f'<rect x="{center + (j - 1.5) * bw:.2f}" y="{top + ph - bh:.2f}" width="{bw - 1:.2f}" height="{bh:.2f}" fill="{colors[j]}"><title>{escape(method)}: {value:.4f}%</title></rect>')
        parts.append(f'<text transform="translate({center:.2f},{top + ph + 15}) rotate(35)" font-family="Arial" font-size="12">{escape(category)}</text>')
    for j, method in enumerate(model.METHODS):
        y = height - 70 + j * 20
        parts += [f'<rect x="80" y="{y - 10}" width="14" height="10" fill="{colors[j]}"/>', f'<text x="102" y="{y}" font-family="Arial" font-size="12">{escape(method)}</text>']
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    experiment.freeze()
    if (REPORTS / "analysis.md").exists():
        raise FileExistsError("Existing final analysis will not be overwritten")
    model.save_json(REPORTS / "environment.json", {
        "python": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", ""),
        "logical_cpus": os.cpu_count(),
        "dependencies": "Python standard library and pinned upstream source",
        "gpu_used": False,
        "source_revision": json.loads((HERE / "upstream.json").read_text(encoding="utf-8"))["commit"],
    })
    summaries, runtimes = {}, {}
    for method in model.METHODS:
        summary = json.loads((REPORTS / "runs" / method / "summary/summary.json").read_text(encoding="utf-8"))
        assert summary["ranking_ready"]
        summaries[method] = summary
        runtimes[method] = {}
        for source in experiment.SOURCES:
            state = json.loads((model.ARTIFACTS / "runs" / method / f"{source}.json").read_text(encoding="utf-8"))
            assert state["state"] == "complete" and state["actual_guesses"] == 100_000_000 and state["invalid_guesses"] == 0
            baseline_meta = json.loads((model.ARTIFACTS / "baseline" / f"{source}_original_training.json").read_text(encoding="utf-8"))
            position_meta = json.loads((model.ARTIFACTS / "position" / source / "metadata.json").read_text(encoding="utf-8"))
            baseline_size = sum(p.stat().st_size for p in model.rules_path(source).rglob("*") if p.is_file())
            runtimes[method][source] = {"baseline_training_seconds_historical": baseline_meta["elapsed_seconds"], "baseline_training_peak_memory_bytes": None, "baseline_training_peak_note": "not recorded in the imported historical training; not invented", "additional_position_training_seconds": 0 if method == model.METHODS[0] else position_meta["training_seconds"], "position_training_peak_memory_bytes": None if method == model.METHODS[0] else position_meta["peak_memory_bytes"], "baseline_rules_bytes_including_unused_auxiliary_OMEN": baseline_size, "additional_position_model_bytes": 0 if method == model.METHODS[0] else position_meta["model_bytes"], "generation": state["runtime"], "generation_and_evaluation_wall_seconds": state["wall_seconds"], "guess_sha256": state["prefix_sha256"], "prefix_hashes": state["prefix_hashes"]}
    assert len({s["data_fingerprint"] for s in summaries.values()}) == 1
    feature_check = json.loads((REPORTS / "feature_verification.json").read_text(encoding="utf-8"))
    assert feature_check["data_fingerprint"] == summaries[model.METHODS[0]]["data_fingerprint"]
    assert len(feature_check["checks"]) == 6
    model.save_json(REPORTS / "runtime.json", {"note": "Two variants share the same positional counts; additional training was performed once per training source, not once per variant. Generator times and peak memory are newly measured for every full stream. Generator clocks include stdout/evaluator backpressure; model loading is recorded separately. The 000webhost Position and Position_Backoff runs overlap in wall time after low peak memory was confirmed; explanatory profiling overlaps the final run. These are observed batch runtimes, not controlled isolated speed comparisons.", "observed_interruption": "Tool transport timeout and exec runtime replacement occurred during the backoff runs; both progress streams show a long wall-clock gap. Raw timings are retained and should not be attributed solely to algorithm speed.", "methods": runtimes})
    metrics = []
    for method, summary in summaries.items():
        for point in summary["checkpoints"]:
            for row in point["scenarios"]:
                metrics.append([method, row["scenario_id"], row["train_source"], row["test_source"], point["guesses"], row["hits"], row["targets"], row["success_rate_pct"]])
    evaluation.write_csv(REPORTS / "metrics.csv", ["method", "scenario_id", "training_source", "test_source", "budget", "hits", "targets", "success_rate_pct"], metrics)
    baseline = {p["guesses"]: p for p in summaries[model.METHODS[0]]["checkpoints"]}
    comparison = []
    for method, summary in summaries.items():
        for point in summary["checkpoints"]:
            b = point["guesses"]; score = point["averages"]["overall_pct"]; old = baseline[b]["averages"]["overall_pct"]
            comparison.append([method, b, score, point["averages"]["same_site_pct"], point["averages"]["cross_site_pct"], score - old, (score / old - 1) * 100])
    evaluation.write_csv(REPORTS / "comparison.csv", ["method", "budget", "eight_scenario_mean_pct", "same_site_mean_pct", "cross_site_mean_pct", "delta_vs_baseline_pp", "relative_change_pct"], comparison)
    figures = REPORTS / "figures"; figures.mkdir(exist_ok=True)
    evaluation.write_svg(figures / "overall_curves.svg", "B: independent PCFG comparison", [{"name": method, "points": [(p["guesses"], p["overall_pct"]) for p in summary["average_curve"]]} for method, summary in summaries.items()])
    # Feature figures pool counts within the category; the official overall
    # comparison above always uses the eight-scenario arithmetic mean.
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with (REPORTS / "feature_profile.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["budget"] != "10000000": continue
            key = (row["dimension"], row["category"])
            value = groups[row["method"]][key]
            value[0] += int(row["hits"]); value[1] += int(row["targets"])
    dimensions = ("length", "composition", "character_structure", "grammar_training_frequency", "adjacent_character_repeat", "substring_repeat", "numeric_fragment_training_frequency", "numeric_context_support")
    for dimension in dimensions:
        sizes = {category: counts[1] for (dim, category), counts in groups[model.METHODS[0]].items() if dim == dimension}
        categories = sorted(sizes, key=lambda key: -sizes[key])[:12]
        if dimension == "length": categories = ["1-4", "5-8", "9-12", "13-16", "17-24", "25-32"]
        data = {method: {cat: 100 * groups[method][dimension, cat][0] / groups[method][dimension, cat][1] if groups[method][dimension, cat][1] else 0 for cat in categories} for method in model.METHODS}
        bars(figures / f"{dimension}.svg", f"B feature profile: {dimension}", categories, data)
    ranked = sorted(model.METHODS, key=lambda method: tuple(-n for n in summaries[method]["ranking_key"]))
    best = ranked[0]
    diagnostics = training_diagnostics()
    by_method = {method: {p["guesses"]: p for p in summaries[method]["checkpoints"]} for method in model.METHODS}
    text = ["# B：位置条件 PCFG 实验分析", "", "## 实测结论", "", f"按课程排序规则，本轮最高为 **{LABELS[best]}**。所有三种方法均已完成两个训练来源、八场景与三个计分点；没有按测试成绩调整参数。", "", "| 方法 | 100万次 | 1000万次 | 1亿次 |", "|---|---:|---:|---:|"]
    for method in model.METHODS:
        text.append(f"| {LABELS[method]} | " + " | ".join(f"{by_method[method][b]['averages']['overall_pct']:.6f}%" for b in evaluation.CHECKPOINTS) + " |")
    if best == model.METHODS[0]:
        text += ["", "**两种位置变体均未按课程排名规则超过原始PCFG，建议继续保留基线作为当前独立PCFG主结果。** 训练中的位置差异不能自动视为测试收益，本轮不根据该测试集调整回退强度来追求正提升。"]
    else:
        delta = by_method[best][10_000_000]["averages"]["overall_pct"] - baseline[10_000_000]["averages"]["overall_pct"]
        text += ["", f"主要计分点1000万次相对基线变化为{delta:+.6f}个百分点；该结论限于课程固定划分，逐场景收益仍需结合下表判断。"]
    text += ["", "这里比较的是独立PCFG，不使用Markov、不增加外部词典，也不是之前的三路字典交错实验。若变体退步，同样保留报告，不将其解释为稳定提升。", "", "## 方法与对照", "", "保持原有整体结构概率及分段顺序；只给D数字、Y年份终结符增加物理首/中/尾位置条件，大小写C节点不占位置。独占整个口令的单个数字/年份片段保留全局概率。", "", "纯位置版使用该上下文的经验分布；回退版使用 `(局部计数 + 1000 × 全局概率)/(局部总数 + 1000)`。1000在正式测评前固定。它能恢复其他位置已见片段的支持，不创造整个训练词表都未见过的新字符串。", "", "两个来源的结构分布及数字/年份全局概率都与原始基线逐项匹配。候选枚举复用固定上游概率队列及语法展开，随新概率重新排序；重复输出照常占预算。", "", "## 场景差异", ""]
    for method in model.METHODS:
        rows = by_method[method][10_000_000]["scenarios"]
        strongest, weakest = max(rows, key=lambda r:r["success_rate_pct"]), min(rows, key=lambda r:r["success_rate_pct"])
        avg = by_method[method][10_000_000]["averages"]
        text += [f"- {LABELS[method]}：最好为{strongest['train_source']}→{strongest['test_source']}，{strongest['success_rate_pct']:.3f}%；最弱为{weakest['train_source']}→{weakest['test_source']}，{weakest['success_rate_pct']:.3f}%。同站均值{avg['same_site_pct']:.6f}%，跨站均值{avg['cross_site_pct']:.6f}%。"]
    text += ["", "| 训练→测试（1000万次） | 原始PCFG | 位置条件 | 位置＋回退 |", "|---|---:|---:|---:|"]
    for i in range(8):
        case = baseline[10_000_000]["scenarios"][i]
        text.append(f"| {case['train_source']}→{case['test_source']} | " + " | ".join(f"{by_method[method][10_000_000]['scenarios'][i]['success_rate_pct']:.3f}%" for method in model.METHODS) + " |")
    text += ["", "## 训练侧稀疏性诊断", "", "以下使用与基线完全一致的年份/键盘等解析，而非此前粗粒度连续数字统计；只汇报词表大小与频次，不输出片段明文。", "", "| 来源/终结符 | 全局词表 | 词首词表 | 词尾词表 | 首尾JS差异(bits) |", "|---|---:|---:|---:|---:|"]
    for source, rows in diagnostics.items():
        for row in rows:
            js = "缺少样本" if row["prefix_vs_suffix_js_bits"] is None else f"{row['prefix_vs_suffix_js_bits']:.6f}"
            text.append(f"| {source}/{row['symbol']} | {row['global_vocabulary']} | {row['prefix_vocabulary']} | {row['suffix_vocabulary']} | {js} |")
    text += ["", "纯位置分布会将本位置未见的全局片段概率置零，回退能恢复这些片段的概率；但全局也未见的片段、未见结构及分布迁移仍未解决。画像中的numeric_context_support提供结果侧对照。规范解析的未见不等于所有推导绝对不可达，同一字符串可能由其他结构生成；这些诊断解释机制，不能单独证明某因素的因果贡献。"]
    text += ["", "## 具体特征结果（1000万次）", "", "以下仅比较八场景合并后至少1000个目标实例的类别，避免极小分组的100%/0%误导。结构明细在单个测试集不足100个目标的类别预先合并为other_small_groups；所有合并后的类别及其分母均保留CSV。合并仅依据分母，不依据命中。数字/年份频次按各训练来源独立定义。", ""]
    for method in model.METHODS:
        text += [f"### {LABELS[method]}", ""]
        for dimension in ("length", "composition", "grammar_training_frequency", "numeric_fragment_training_frequency", "numeric_context_support", "adjacent_character_repeat", "substring_repeat"):
            candidates = [(cat, 100 * h / n, n) for (dim, cat), (h, n) in groups[method].items() if dim == dimension and n >= 1000]
            if not candidates: continue
            high, low = max(candidates, key=lambda item:item[1]), min(candidates, key=lambda item:item[1])
            text += [f"- {dimension}：较强类别{high[0]}，{high[1]:.3f}%（分母{high[2]}）；较弱类别{low[0]}，{low[1]:.3f}%（分母{low[2]}）。"]
        if method != model.METHODS[0]:
            changes = []
            for (dim, category), (hits, total) in groups[method].items():
                if dim not in ("length", "composition") or total < 1000: continue
                old_hits, old_total = groups[model.METHODS[0]][dim, category]
                if old_total:
                    changes.append((100 * hits / total - 100 * old_hits / old_total, dim, category))
            high, low = max(changes), min(changes)
            text += [f"- 相对基线，变化较高组为{high[1]}/{high[2]}，{high[0]:+.3f}个百分点；变化较低组为{low[1]}/{low[2]}，{low[0]:+.3f}个百分点。"]
        text += [""]
    text += ["", "## 能力画像及解释范围", "", "feature_profile.csv包含每个方法、训练来源、测试来源、预算、长度、字符组成、字符结构、语法结构、结构训练频次、连续重复字符、连续重复子串和数字/年份片段训练频次。每个分组分母是该测试集属于该组的不同口令数量。分组命中合计在全部计分点均独立重建了正式成绩。", "", "figure中的类别柱状图按八场景该类别的命中数/目标数合并计算，用于描述能力；总体排名始终使用八场景算术平均。character_structure是跨方法固定定义；grammar_structure依赖训练来源的多词词表，仅作为B的内部诊断。具体规则见feature_definitions.json，供全组统一时审阅。", "", "画像不反馈给训练或生成，不针对测试集薄弱口令补规则。未见结构、未见词表片段、上下文稀疏、分段歧义以及训练/测试分布差异都可能限制PCFG；单靠位置条件不能解决所有这些问题。", "", "## 效率与复现", "", "runtime.json记录完整生成100万/1000万/1亿的计时和生成进程峰值内存，以及本轮位置统计训练的时间、峰值内存和模型大小。原始基线训练复用此前已验证模型；其历史训练峰值未记录，明确保留null。两个变体共享同一份位置统计，没有重复计算两次训练费用。", "", "src/models/pcfg/README.md提供下载固定源码、从头训练、测试和复现命令。config.json固定代码和数据清单哈希，smoke_verification.json记录无测试答案的确定性检查。完整候选和含词表的模型留在忽略目录，不提交GitHub。", "", "## 相关工作与复现边界", "", "- [Weir PCFG固定代码](https://github.com/lakiw/pcfg_cracker/tree/b04bbdadfe8928fd1287fa73ad1aa46a297ff83a)：实际复用的解析器、队列及展开算法。", "- [SE#PCFG，TDSC 2025](https://kar.kent.ac.uk/109853/)：语义与平滑相关工作；本方法不是其完整复现。", "- [Pos-PCFG，GAIIS 2025](https://dblp.org/rec/conf/gaiis/LiCL25)：位置建模相关题录，本次未取得全文，不声称算法相同。", "- [WordPCFG最大概率分段，ICASSP 2023](https://repository.tudelft.nl/file/File_9a907a86-2b5a-4511-aa2e-e384fa3e24bc)：备选分段思路，未在本轮实现。", ""]
    (REPORTS / "analysis.md").write_text("\n".join(text), encoding="utf-8")
    model.save_json(REPORTS / "verification.json", {"data_fingerprint": summaries[best]["data_fingerprint"], "all_three_methods_ranking_ready": True, "full_streams": 6, "actual_guesses_each": 100_000_000, "feature_score_and_byte_checks": feature_check["checks"], "frozen_config_sha256": model.sha256(REPORTS / "config.json"), "best_method_by_course_priority": best})
    print(json.dumps({"best_method": best, "ranking_keys": {method:summaries[method]["ranking_key"] for method in model.METHODS}, "report": str(REPORTS / "analysis.md")}), flush=True)


if __name__ == "__main__":
    main()
