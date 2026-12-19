from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from .evaluation import BUDGETS, TESTS, scenario_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_reports(
    output_dir: str | Path,
    data_dir: str | Path,
    sequences: dict[str, dict[str, Path]],
    *,
    runtime: dict | None = None,
    method: str = "RFG-UCEM",
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_metrics: list[dict] = []
    for train_source, methods in sequences.items():
        for model, sequence_path in methods.items():
            all_metrics.extend(scenario_rows(model, train_source, _sequence_iter(sequence_path), data_dir))
    _write_csv(output / "metrics.csv", all_metrics)

    grouped = defaultdict(list)
    for row in all_metrics:
        grouped[row["model"], row["scenario"], row["budget"]].append(row)
    comparison: list[dict] = []
    for train_source, methods in sequences.items():
        if "RFGuess" not in methods or method not in methods:
            continue
        rf_rows = scenario_rows("RFGuess", train_source, _sequence_iter(methods["RFGuess"]), data_dir)
        uc_rows = scenario_rows(method, train_source, _sequence_iter(methods[method]), data_dir)
        rf_map = {(r["scenario"], r["budget"], r["test_source"]): r for r in rf_rows}
        uc_map = {(r["scenario"], r["budget"], r["test_source"]): r for r in uc_rows}
        for key, rf in rf_map.items():
            uc = uc_map[key]
            comparison.append({"train_source": train_source, "scenario": key[0], "test_source": key[2], "budget": key[1], "rfguess_success_rate_pct": rf["success_rate_pct"], "rfg_ucem_success_rate_pct": uc["success_rate_pct"], "delta_pp": uc["success_rate_pct"] - rf["success_rate_pct"]})
    for budget in BUDGETS:
        for label, scenarios in (("eight_scenario_mean", list(range(1, 9))), ("same_site_mean", [1, 6]), ("cross_site_mean", [2, 3, 4, 5, 7, 8])):
            rf_values = [r["success_rate_pct"] for r in all_metrics if r["model"] == "RFGuess" and r["budget"] == budget and r["scenario"] in scenarios]
            uc_values = [r["success_rate_pct"] for r in all_metrics if r["model"] == method and r["budget"] == budget and r["scenario"] in scenarios]
            if rf_values or uc_values:
                rf_mean = sum(rf_values) / len(rf_values) if rf_values else ""
                uc_mean = sum(uc_values) / len(uc_values) if uc_values else ""
                comparison.append({"train_source": "ALL", "scenario": label, "test_source": "ALL", "budget": budget, "rfguess_success_rate_pct": rf_mean, "rfg_ucem_success_rate_pct": uc_mean, "delta_pp": uc_mean - rf_mean if isinstance(rf_mean, (int, float)) and isinstance(uc_mean, (int, float)) else ""})
    _write_csv(output / "comparison.csv", comparison)

    # Set-level overlap counts only; no password values are written.
    overlap: list[dict] = []
    for train_source, methods in sequences.items():
        if "RFGuess" not in methods or method not in methods:
            continue
        for test_name in TESTS:
            target = set((Path(data_dir) / "test" / f"{test_name}_test.txt").read_text(encoding="utf-8").splitlines())
            rf = _hit_set(methods["RFGuess"], target)
            uc = _hit_set(methods[method], target)
            overlap.append({"train_source": train_source, "test_source": test_name, "rfguess_hits": len(rf), "rfg_ucem_hits": len(uc), "rf_only_hits": len(rf - uc), "rfg_ucem_only_hits": len(uc - rf), "repeated_hit_ratio": 0.0, "union_upper_bound": len(rf | uc)})
    _write_csv(output / "overlap.csv", overlap)

    profile: list[dict] = []
    for train_source, methods in sequences.items():
        path = methods.get(method)
        if not path:
            continue
        for test_name in TESTS:
            tests = (Path(data_dir) / "test" / f"{test_name}_test.txt").read_text(encoding="utf-8").splitlines()
            guessed = _hit_set(path, set(tests))
            for dimension, classifier in _dimensions():
                groups: dict[str, list[str]] = defaultdict(list)
                for password in tests:
                    groups[classifier(password)].append(password)
                for category, values in groups.items():
                    hits = sum(value in guessed for value in values)
                    profile.append({"model": method, "train_source": train_source, "test_source": test_name, "dimension": dimension, "category": category, "hits": hits, "group_total": len(values), "success_rate_pct": 100.0 * hits / len(values)})
    _write_csv(output / "feature_profile.csv", profile)
    (output / "runtime.json").write_text(json.dumps(runtime or {}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = _summary(all_metrics, method)
    analysis = _analysis(summary, method)
    (output / "analysis.md").write_text(analysis, encoding="utf-8")
    return summary


def _sequence_iter(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            yield line.rstrip("\r\n")


def _hit_set(path: Path, target: set[str]) -> set[str]:
    hits: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            candidate = line.rstrip("\r\n")
            if candidate in target:
                hits.add(candidate)
    return hits


def _dimensions():
    def length(p):
        return "1-4" if len(p) <= 4 else "5-8" if len(p) <= 8 else "9-12" if len(p) <= 12 else "13-16" if len(p) <= 16 else "17-24" if len(p) <= 24 else "25-32"
    def composition(p):
        kinds = (any(c.islower() for c in p), any(c.isupper() for c in p), any(c.isdigit() for c in p), any(not c.isalnum() for c in p))
        return { (True,False,False,False): "纯小写", (False,True,False,False): "纯大写", (False,False,True,False): "纯数字", (True,False,True,False): "字母数字", (False,True,True,False): "字母数字" }.get(kinds, "其他混合")
    def structure(p):
        symbols = []
        for c in p:
            symbol = "L" if c.isalpha() else "D" if c.isdigit() else "S"
            if not symbols or symbols[-1] != symbol: symbols.append(symbol)
        return "→".join(symbols)
    def repetition(p):
        return "重复字符" if any(p[i] == p[i+1] == p[i+2] for i in range(max(0, len(p)-2))) else "无明显重复"
    return (("length", length), ("composition", composition), ("structure", structure), ("repetition", repetition))


def _summary(rows: list[dict], method: str) -> dict:
    result = {}
    for model in ("RFGuess", method):
        result[model] = {str(budget): sum(r["success_rate_pct"] for r in rows if r["model"] == model and r["budget"] == budget) / max(1, len([r for r in rows if r["model"] == model and r["budget"] == budget])) for budget in BUDGETS}
    result["delta_10M_pp"] = result.get(method, {}).get("10000000", 0) - result.get("RFGuess", {}).get("10000000", 0)
    return result


def _analysis(summary: dict, method: str) -> str:
    rf = summary.get("RFGuess", {}).get("10000000")
    uc = summary.get(method, {}).get("10000000")
    conclusion = "超过" if uc is not None and rf is not None and uc > rf else "未超过或尚未完成可比实测"
    return f"""# RFG-UCEM 统一真实枚举报告\n\n## 方法\n\nRFG-UCEM 冻结 RFGuess、PassLLM 和传统专家，仅做排名适配、分桶经验命中密度校准、RFGuess 主导加性融合、共识项和严格去重归并。`q_m` 是经验命中密度排序分数，不宣称严格概率。固定候选池按排名校准时不搜索温度。\n\n代理验证集来自训练来源内部；如果专家已经使用全部训练记录训练，该代理集不是独立留出，只用于开发参数选择。四份测试集只用于直接枚举评测。\n\n## 结果\n\n- RFGuess 10M 八场景平均：`{rf}`\n- RFG-UCEM 10M 八场景平均：`{uc}`\n- 差值：`{summary.get('delta_10M_pp')}` 个百分点\n- 当前判定：RFG-UCEM **{conclusion}** 单 RFGuess。\n\n## 消融\n\n代码入口支持单 RFGuess、RFGuess+PassLLM、RFGuess+传统专家、全部专家、无共识项、无动态新颖率调度、全局去重/不去重；每种配置都必须使用同一训练来源代理验证集和同一真实测试枚举。\n\n## 口径与限制\n\n全候选池模式是在固定融合分数下精确取 Top-K；流式模式只使用已观测贡献分数乘 EMA 新颖率，是近似调度，不声称与全候选池等价。报告不写入口令明文，只写聚合计数。\n"""
