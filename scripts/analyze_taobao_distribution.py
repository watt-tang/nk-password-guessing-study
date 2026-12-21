"""Aggregate-only distribution audit for the Taobao password benchmark.

The script never prints or writes password strings. It reports only aggregate
statistics, structural labels (character-class runs), and model scores.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.markov_pcfg.open_vocab import (  # noqa: E402
    CharacterNgramModel,
    StructureGrammar,
    _logaddexp,
    _mixture_log_probability,
    build_stats,
)
from src.models.markov_pcfg.real_model import (  # noqa: E402
    CLASS_NAMES,
    character_class,
    parse_password,
    read_records,
)

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "markov_pcfg"
REPORTS = ROOT / "reports" / "member_C"
OUT_JSON = RESULTS / "taobao_distribution_analysis.json"
OUT_MD = REPORTS / "taobao_distribution_analysis.md"

TRAIN_SOURCES = ("rockyou", "000webhost")
TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")
LENGTH_BINS = ((1, 6), (7, 8), (9, 10), (11, 12), (13, 16), (17, 20), (21, 32))


def entropy_bits(counts: Counter | dict) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum((n / total) * math.log2(n / total) for n in counts.values() if n)


def distribution_distance(left: Counter, right: Counter) -> dict:
    total_l, total_r = sum(left.values()), sum(right.values())
    keys = set(left) | set(right)
    if not total_l or not total_r:
        return {"total_variation": None, "jensen_shannon_bits": None}
    p = {k: left.get(k, 0) / total_l for k in keys}
    q = {k: right.get(k, 0) / total_r for k in keys}
    m = {k: (p[k] + q[k]) / 2 for k in keys}

    def kl(a: dict, b: dict) -> float:
        return sum(v * math.log2(v / b[k]) for k, v in a.items() if v > 0 and b[k] > 0)

    js = (kl(p, m) + kl(q, m)) / 2
    tv = sum(abs(p[k] - q[k]) for k in keys) / 2
    return {"total_variation": tv, "jensen_shannon_bits": js}


def length_bin(length: int) -> str:
    for lo, hi in LENGTH_BINS:
        if lo <= length <= hi:
            return f"{lo}-{hi}"
    return "other"


def run_bin(runs: int) -> str:
    return str(runs) if runs <= 3 else "4+"


def structure_label(structure: tuple) -> str:
    return "-".join(f"{CLASS_NAMES[class_id]}{length}" for class_id, length in structure)


def class_pattern(structure: tuple) -> str:
    return "-".join(CLASS_NAMES[class_id] for class_id, _length in structure)


def repeated_ngram(password: str, n: int) -> bool:
    if len(password) < n + 1:
        return False
    grams = Counter(password[i : i + n] for i in range(len(password) - n + 1))
    return any(count > 1 for count in grams.values())


def record_features(password: str) -> dict:
    structure, segments = parse_password(password)
    counts = Counter(character_class(ch) for ch in password)
    present = tuple(i for i in range(len(CLASS_NAMES)) if counts[i])
    signature = "+".join(CLASS_NAMES[i] for i in present)
    return {
        "length": len(password),
        "length_bin": length_bin(len(password)),
        "structure": structure,
        "structure_label": structure_label(structure),
        "class_pattern": class_pattern(structure),
        "run_count": len(structure),
        "run_bin": run_bin(len(structure)),
        "composition": signature,
        "class_counts": counts,
        "repeated_char": len(set(password)) < len(password),
        "adjacent_repeat": any(password[i] == password[i + 1] for i in range(len(password) - 1)),
        "repeated_bigram": repeated_ngram(password, 2),
        "repeated_trigram": repeated_ngram(password, 3),
        "segments": segments,
    }


def frequency_summary(records: list[str]) -> dict:
    frequencies = Counter(records)
    values = sorted(frequencies.values())
    n_records, n_unique = len(records), len(frequencies)
    sorted_desc = sorted(values, reverse=True)
    top_k = max(1, math.ceil(0.01 * n_unique)) if n_unique else 0

    def quantile(sorted_values: list[int], q: float) -> float:
        if not sorted_values:
            return 0.0
        pos = (len(sorted_values) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        if lo == hi:
            return float(sorted_values[lo])
        return sorted_values[lo] * (hi - pos) + sorted_values[hi] * (pos - lo)

    total = sum(values)
    mean = total / n_unique if n_unique else 0.0
    return {
        "records": n_records,
        "unique_passwords": n_unique,
        "excess_duplicate_records": n_records - n_unique,
        "excess_duplicate_record_pct": 100 * (n_records - n_unique) / n_records if n_records else 0.0,
        "records_belonging_to_repeated_passwords_pct": 100 * sum(v for v in values if v > 1) / n_records if n_records else 0.0,
        "unique_password_frequency_1_pct": 100 * sum(v == 1 for v in values) / n_unique if n_unique else 0.0,
        "unique_password_frequency_2plus_pct": 100 * sum(v >= 2 for v in values) / n_unique if n_unique else 0.0,
        "unique_password_frequency_5plus_pct": 100 * sum(v >= 5 for v in values) / n_unique if n_unique else 0.0,
        "mean_frequency_per_unique": mean,
        "frequency_p50": quantile(values, 0.50),
        "frequency_p90": quantile(values, 0.90),
        "frequency_p99": quantile(values, 0.99),
        "max_frequency": max(values) if values else 0,
        "top_1pct_unique_share_of_records_pct": 100 * sum(sorted_desc[:top_k]) / total if total else 0.0,
        "frequency_entropy_bits": (
            -sum((v / total) * math.log2(v / total) for v in values if v)
            if total else 0.0
        ),
    }


def summarize_dataset(name: str, records: list[str]) -> tuple[dict, dict]:
    lengths = []
    length_bin_counts = Counter()
    run_counts = Counter()
    run_bin_counts = Counter()
    structure_counts = Counter()
    pattern_counts = Counter()
    composition_counts = Counter()
    class_char_counts = Counter()
    class_password_counts = Counter()
    repeat_counts = Counter()
    for password in records:
        f = record_features(password)
        lengths.append(f["length"])
        length_bin_counts[f["length_bin"]] += 1
        run_counts[f["run_count"]] += 1
        run_bin_counts[f["run_bin"]] += 1
        structure_counts[f["structure"]] += 1
        pattern_counts[f["class_pattern"]] += 1
        composition_counts[f["composition"]] += 1
        class_char_counts.update(f["class_counts"])
        class_password_counts.update(f["class_counts"].keys())
        for key in ("repeated_char", "adjacent_repeat", "repeated_bigram", "repeated_trigram"):
            repeat_counts[key] += bool(f[key])
    sorted_lengths = sorted(lengths)

    def qtile(q: float) -> float:
        if not sorted_lengths:
            return 0.0
        pos = (len(sorted_lengths) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        if lo == hi:
            return float(sorted_lengths[lo])
        return sorted_lengths[lo] * (hi - pos) + sorted_lengths[hi] * (pos - lo)

    length_counts = Counter(lengths)
    total_chars = sum(class_char_counts.values())

    summary = {
        "records": len(records),
        "unique_passwords": len(set(records)),
        "length": {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "mean": statistics.fmean(lengths) if lengths else 0.0,
            "median": statistics.median(lengths) if lengths else 0.0,
            "p10": qtile(0.10),
            "p25": qtile(0.25),
            "p75": qtile(0.75),
            "p90": qtile(0.90),
            "entropy_bits": entropy_bits(length_counts),
            "counts": {str(k): length_counts.get(k, 0) for k in range(1, 33)},
            "bins_pct": {k: 100 * v / len(records) for k, v in sorted(length_bin_counts.items())},
        },
        "character_composition": {
            "character_share_pct": {
                CLASS_NAMES[i]: 100 * class_char_counts[i] / total_chars if total_chars else 0.0
                for i in range(len(CLASS_NAMES))
            },
            "passwords_containing_class_pct": {
                CLASS_NAMES[i]: 100 * class_password_counts[i] / len(records) if records else 0.0
                for i in range(len(CLASS_NAMES))
            },
            "composition_signature_pct": {
                k: 100 * v / len(records) for k, v in composition_counts.most_common()
            },
        },
        "structure": {
            "distinct_exact_structures": len(structure_counts),
            "exact_structure_entropy_bits": entropy_bits(structure_counts),
            "effective_exact_structures_2_pow_H": 2 ** entropy_bits(structure_counts),
            "distinct_class_patterns": len(pattern_counts),
            "class_pattern_entropy_bits": entropy_bits(pattern_counts),
            "mean_run_count": sum(k * v for k, v in run_counts.items()) / len(records) if records else 0.0,
            "run_count_distribution_pct": {str(k): 100 * v / len(records) for k, v in sorted(run_counts.items())},
            "run_count_bins_pct": {k: 100 * v / len(records) for k, v in sorted(run_bin_counts.items())},
            "top_exact_structures": [
                {"structure": structure_label(k), "count": v, "share_pct": 100 * v / len(records)}
                for k, v in structure_counts.most_common(12)
            ],
            "top_class_patterns": [
                {"pattern": k, "count": v, "share_pct": 100 * v / len(records)}
                for k, v in pattern_counts.most_common(10)
            ],
        },
        "repeated_features_pct": {
            key: 100 * value / len(records) if records else 0.0
            for key, value in repeat_counts.items()
        },
        "frequency": frequency_summary(records),
    }

    distributions = {
        "length_exact": length_counts,
        "length_bins": length_bin_counts,
        "composition": composition_counts,
        "class_pattern": pattern_counts,
        "exact_structure": structure_counts,
        "run_count": run_bin_counts,
    }
    return summary, {"distributions": distributions}


def score_taobao_groups(train_source: str, train_records: list[str], taobao_records: list[str], params: dict) -> dict:
    """Score Taobao under the full-support model; retain only grouped aggregates."""
    stats = build_stats(train_records)
    grammar = StructureGrammar(stats["structure_counts"], stats["record_count"])
    order = int(params["order"])
    rho = float(params["terminal_markov_mass"])
    eta = float(params["structure_grammar_mass"])
    forward_weight = float(params["forward_weight"])
    forward = CharacterNgramModel(stats["segment_counts"], order, False)
    reverse = CharacterNgramModel(stats["segment_counts"], order, True)
    structure_counts = stats["structure_counts"]
    segment_counts = stats["segment_counts"]
    segment_totals = {key: sum(v.values()) for key, v in segment_counts.items()}

    group_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    totals = {"records": 0, "nll_sum": 0.0, "nll_per_char_sum": 0.0,
              "unseen_structure": 0, "password_with_unseen_fragment": 0,
              "unseen_fragments": 0, "total_fragments": 0}

    for password in taobao_records:
        structure, segments = parse_password(password)
        seen_structure = structure in structure_counts
        empirical_structure = structure_counts.get(structure, 0) / stats["record_count"]
        log_structure = _mixture_log_probability(
            empirical_structure, grammar.log_probability(structure), eta
        )
        score = log_structure
        unseen_fragments = 0
        for key, segment in zip(structure, segments, strict=True):
            forward_log = forward.log_probability(key, segment)
            reverse_log = reverse.log_probability(key, segment)
            log_markov = _logaddexp(
                math.log(forward_weight) + forward_log if forward_weight > 0 else -math.inf,
                math.log1p(-forward_weight) + reverse_log if forward_weight < 1 else -math.inf,
            )
            vocabulary = segment_counts.get(key, {})
            denominator = segment_totals.get(key, 0)
            empirical = vocabulary.get(segment, 0) / denominator if denominator else 0.0
            score += _mixture_log_probability(empirical, log_markov, rho)
            if segment not in vocabulary:
                unseen_fragments += 1

        nll = -score
        nll_char = nll / len(password)
        f = record_features(password)
        groups = {
            "length_bin": f["length_bin"],
            "run_count_bin": f["run_bin"],
            "character_composition": f["composition"],
            "exact_structure_seen_in_training": "yes" if seen_structure else "no",
            "any_unseen_terminal_fragment": "yes" if unseen_fragments else "no",
            "repeated_character": "yes" if f["repeated_char"] else "no",
            "adjacent_repeat": "yes" if f["adjacent_repeat"] else "no",
            "repeated_bigram": "yes" if f["repeated_bigram"] else "no",
        }
        for dimension, category in groups.items():
            key = f"{dimension}::{category}"
            group_values[key]["nll"].append(nll)
            group_values[key]["nll_per_char"].append(nll_char)

        totals["records"] += 1
        totals["nll_sum"] += nll
        totals["nll_per_char_sum"] += nll_char
        totals["unseen_structure"] += not seen_structure
        totals["password_with_unseen_fragment"] += unseen_fragments > 0
        totals["unseen_fragments"] += unseen_fragments
        totals["total_fragments"] += len(segments)

    grouped = {}
    for key, values in sorted(group_values.items()):
        nlls = values["nll"]
        per_char = values["nll_per_char"]
        grouped[key] = {
            "count": len(nlls),
            "share_pct": 100 * len(nlls) / len(taobao_records),
            "mean_nll_nats_per_password": statistics.fmean(nlls),
            "median_nll_nats_per_password": statistics.median(nlls),
            "p90_nll_nats_per_password": sorted(nlls)[math.ceil(0.90 * len(nlls)) - 1],
            "mean_nll_nats_per_character": statistics.fmean(per_char),
        }
    n = totals["records"]
    return {
        "training_source": train_source,
        "parameters": params,
        "scoring_scope": "full_support_normalized_probability; no candidate generation or ranking",
        "overall": {
            "records": n,
            "mean_nll_nats_per_password": totals["nll_sum"] / n,
            "mean_nll_nats_per_character": totals["nll_per_char_sum"] / n,
            "exact_structure_unseen_pct": 100 * totals["unseen_structure"] / n,
            "passwords_with_any_unseen_terminal_fragment_pct": 100 * totals["password_with_unseen_fragment"] / n,
            "terminal_fragments_unseen_pct": 100 * totals["unseen_fragments"] / totals["total_fragments"],
            "full_support_finite_score_pct": 100.0,
        },
        "groups": grouped,
    }


def pct_table(summaries: dict, section: str, field: str) -> list[dict]:
    rows = []
    for source, summary in summaries.items():
        values = summary[section][field]
        for key, value in values.items():
            rows.append({"source": source, "category": key, "pct": value})
    return rows


def main() -> None:
    manifest = json.loads((ROOT / "reports" / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("validation", {}).get("status") != "passed":
        raise RuntimeError("Dataset manifest validation is not passed")

    summaries, internal = {}, {}
    for split, sources in (("train", TRAIN_SOURCES), ("test", TEST_SOURCES)):
        for source in sources:
            name = f"{split}_{source}"
            path = DATA / split / f"{source}_{split}.txt"
            records = read_records(path)
            summaries[name], internal[name] = summarize_dataset(name, records)
            print(f"PROFILED {name}: n={len(records):,}; unique={len(set(records)):,}", flush=True)
            del records

    taobao_name = "test_taobao"
    comparisons = {}
    compare_sources = ["train_rockyou", "train_000webhost", "test_rockyou", "test_000webhost", "test_libero"]
    for source in compare_sources:
        comparisons[f"taobao_vs_{source}"] = {
            feature: distribution_distance(
                internal[taobao_name]["distributions"][feature],
                internal[source]["distributions"][feature],
            )
            for feature in ("length_exact", "length_bins", "composition", "class_pattern", "exact_structure", "run_count")
        }

    benchmark = json.loads((RESULTS / "open_vocab_benchmark.json").read_text(encoding="utf-8"))
    model_support = {}
    for source in TRAIN_SOURCES:
        model_info = benchmark["training"][source]
        params = model_info["validation"]["selected"]
        train_records = read_records(DATA / "train" / f"{source}_train.txt")
        taobao_records = read_records(DATA / "test" / "taobao_test.txt")
        model_support[source] = score_taobao_groups(
            source, train_records, taobao_records, params
        )
        print(f"SCORED Taobao with {source}: mean NLL={model_support[source]['overall']['mean_nll_nats_per_password']:.4f}", flush=True)
        del train_records, taobao_records

    result = {
        "scope": "aggregate_only_taobao_distribution_audit",
        "dataset_seed": manifest["random_seed"],
        "raw_passwords_written_or_printed": False,
        "records": {name: summary["records"] for name, summary in summaries.items()},
        "datasets": summaries,
        "taobao_distribution_distances": comparisons,
        "taobao_full_support_model_analysis": model_support,
        "definitions": {
            "character_classes": {"L": "lowercase", "U": "uppercase", "D": "digits", "S": "other printable ASCII"},
            "structure": "maximal consecutive runs, each represented by character class and run length",
            "exact_structure_entropy": "Shannon entropy in bits over observed exact run structures",
            "effective_structures": "2 raised to exact-structure entropy",
            "repeated_character": "at least one character occurs more than once anywhere in the password",
            "adjacent_repeat": "at least one pair of equal adjacent characters",
            "repeated_bigram_or_trigram": "at least one repeated overlapping substring of length 2 or 3",
            "distribution_distance": "Jensen-Shannon divergence in bits and total variation distance; no smoothing",
            "model_nll": "negative log probability in nats, using the current normalized open-vocabulary Markov-PCFG full-support distribution",
            "model_seen_support": "whether exact run structure / terminal fragment appeared in the corresponding training split; distinct from finite top-K candidate coverage",
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Taobao 测试集分布画像与模型概率支持分析",
        "",
        "> 本报告只输出聚合统计、字符类别结构标签和概率指标；不输出、保存或展示任何原始口令明文。",
        "",
        "## 1. 数据规模与频率",
        "",
        "| 数据集 | 记录数 | 不同口令数 | 重复记录占比 | 至少出现两次的不同口令占比 | 最大出现频次 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        f = s["frequency"]
        lines.append(f"| {name} | {s['records']:,} | {s['unique_passwords']:,} | {f['excess_duplicate_record_pct']:.2f}% | {f['unique_password_frequency_2plus_pct']:.2f}% | {f['max_frequency']:,} |")

    lines += [
        "",
        "## 2. 长度分布",
        "",
        "| 数据集 | 均值 | 中位数 | P10 | P90 | 长度熵(bits) | 1–6 | 7–8 | 9–10 | 11–12 | 13–16 | 17–20 | 21–32 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        x = s["length"]
        b = x["bins_pct"]
        lines.append(f"| {name} | {x['mean']:.2f} | {x['median']:.0f} | {x['p10']:.0f} | {x['p90']:.0f} | {x['entropy_bits']:.3f} | " + " | ".join(f"{b.get(k, 0):.2f}%" for k in ("1-6", "7-8", "9-10", "11-12", "13-16", "17-20", "21-32")) + " |")

    lines += [
        "",
        "## 3. 字符组成",
        "",
        "### 全部字符中的类别占比",
        "",
        "| 数据集 | 小写字母 L | 大写字母 U | 数字 D | 其他可打印字符 S |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        x = s["character_composition"]["character_share_pct"]
        lines.append(f"| {name} | {x['L']:.2f}% | {x['U']:.2f}% | {x['D']:.2f}% | {x['S']:.2f}% |")
    lines += [
        "",
        "### 含有该类别的口令占比",
        "",
        "| 数据集 | 含小写 L | 含大写 U | 含数字 D | 含其他字符 S |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        x = s["character_composition"]["passwords_containing_class_pct"]
        lines.append(f"| {name} | {x['L']:.2f}% | {x['U']:.2f}% | {x['D']:.2f}% | {x['S']:.2f}% |")

    lines += [
        "",
        "## 4. 结构多样性与熵",
        "",
        "| 数据集 | 不同精确结构数 | 精确结构熵(bits) | 有效结构数 2^H | 不同类别序列数 | 类别序列熵(bits) | 平均连续片段数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        x = s["structure"]
        lines.append(f"| {name} | {x['distinct_exact_structures']:,} | {x['exact_structure_entropy_bits']:.3f} | {x['effective_exact_structures_2_pow_H']:,.1f} | {x['distinct_class_patterns']:,} | {x['class_pattern_entropy_bits']:.3f} | {x['mean_run_count']:.2f} |")

    lines += [
        "",
        "### Taobao 与其他来源的分布距离",
        "",
        "JSD 越大表示两个分布差异越大；TV 越大表示需要重新分配的概率质量越多。",
        "",
        "| 比较 | 长度 JSD | 字符组成 JSD | 类别序列 JSD | 精确结构 JSD | 精确结构 TV |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for comp, values in comparisons.items():
        lines.append("| " + comp.replace("taobao_vs_", "Taobao vs ") + " | " + " | ".join(f"{values[k]['jensen_shannon_bits']:.4f}" for k in ("length_bins", "composition", "class_pattern", "exact_structure")) + f" | {values['exact_structure']['total_variation']:.4f} |")

    lines += [
        "",
        "## 5. 重复字符与重复子串",
        "",
        "| 数据集 | 任意字符重复 | 相邻相同字符 | 重复二元子串 | 重复三元子串 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, s in summaries.items():
        x = s["repeated_features_pct"]
        lines.append(f"| {name} | {x['repeated_char']:.2f}% | {x['adjacent_repeat']:.2f}% | {x['repeated_bigram']:.2f}% | {x['repeated_trigram']:.2f}% |")

    lines += [
        "",
        "## 6. 当前模型对 Taobao 不同特征群体的概率支持",
        "",
        "这里使用完整归一化开放词表模型计算 NLL，不生成或排序候选。NLL 越低，模型给该群体分配的平均概率越高。",
        "训练中未观察到的结构/片段仍由 Grammar/Markov 分量获得非零概率；因此‘训练观察支持率’不等于‘模型概率为零’。",
        "",
    ]
    for source, model in model_support.items():
        o = model["overall"]
        lines += [
            f"### {source} 训练模型",
            "",
            f"- Taobao 平均 NLL：{o['mean_nll_nats_per_password']:.4f} nats/口令（{o['mean_nll_nats_per_password']/math.log(2):.4f} bits/口令）",
            f"- 平均每字符 NLL：{o['mean_nll_nats_per_character']:.4f} nats/字符",
            f"- 精确结构未在训练中出现：{o['exact_structure_unseen_pct']:.2f}%",
            f"- 至少含一个训练未见片段：{o['passwords_with_any_unseen_terminal_fragment_pct']:.2f}%",
            f"- 终结符片段中训练未见的比例：{o['terminal_fragments_unseen_pct']:.2f}%",
            "",
            "| 分组维度 | 群体 | 样本数 | 占 Taobao 比例 | 平均 NLL (nats/口令) | 平均 NLL (nats/字符) | P90 NLL |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        selected = [
            (k, v) for k, v in model["groups"].items()
            if k.startswith(("length_bin::", "run_count_bin::", "exact_structure_seen_in_training::", "any_unseen_terminal_fragment::", "character_composition::", "repeated_bigram::"))
            and v["count"] >= 100
        ]
        selected.sort(key=lambda kv: (kv[0].split("::")[0], kv[0].split("::")[1]))
        for key, v in selected:
            dimension, category = key.split("::", 1)
            lines.append(f"| {dimension} | {category} | {v['count']:,} | {v['share_pct']:.2f}% | {v['mean_nll_nats_per_password']:.4f} | {v['mean_nll_nats_per_character']:.4f} | {v['p90_nll_nats_per_password']:.4f} |")
        lines.append("")

    lines += [
        "## 7. 解释边界",
        "",
        "1. 长度、字符组成、结构、重复特征和频率均为数据文件的直接聚合统计。",
        "2. JSD/TV 是分布差异度量，不代表因果关系。",
        "3. 模型分组 NLL 是完整概率分布上的评分，不等于 1M/10M/100M 猜测成功率。",
        "4. 本报告中的‘训练未见’表示经验计数中未出现；开放词表模型仍通过平滑与 Markov/Grammar 混合赋予非零概率。",
        "5. 课程测试集已按不同口令去重；训练集保留原始频率，因此两者频率指标不可直接当作同一种抽样机制。",
        "6. 全部分析仅保存聚合统计；没有写出任何原始口令或可还原口令的片段。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {OUT_JSON}", flush=True)
    print(f"WROTE {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
