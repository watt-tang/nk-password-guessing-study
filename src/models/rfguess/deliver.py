"""汇总 RFGuess 结果，生成课程交付物：metrics.csv / config.json / runtime.json / summary.json。

从 results/metrics_{source}.csv（GPU 忠实参数结果）合并得到 24 行主表。
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"

SCENARIO_NAME = {
    (1, "rockyou"): "场景1(同站 RockYou→RockYou)",
    (2, "000webhost"): "场景2(跨站 RockYou→000webhost)",
    (3, "taobao"): "场景3(跨站 RockYou→Taobao)",
    (4, "libero"): "场景4(跨站 RockYou→Libero)",
    (5, "rockyou"): "场景5(跨站 000webhost→RockYou)",
    (6, "000webhost"): "场景6(同站 000webhost→000webhost)",
    (7, "taobao"): "场景7(跨站 000webhost→Taobao)",
    (8, "libero"): "场景8(跨站 000webhost→Libero)",
}


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows_ry = load_csv(RES / "metrics_rockyou.csv")
    rows_wb = load_csv(RES / "metrics_000webhost.csv")
    rows = rows_ry + rows_wb
    # 排序：scenario, budget
    rows.sort(key=lambda r: (int(r["scenario"]), int(r["budget"])))
    fieldnames = ["model", "train_source", "test_source", "scenario", "budget",
                  "hits", "test_total", "success_rate_pct"]
    with open(RES / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    # 汇总
    budgets = [1_000_000, 10_000_000, 100_000_000]
    m = {}
    for r in rows:
        m[(int(r["scenario"]), int(r["budget"]))] = float(r["success_rate_pct"])
    avg = {b: sum(m[(s, b)] for s in range(1, 9)) / 8 for b in budgets}
    same = {b: (m[(1, b)] + m[(6, b)]) / 2 for b in budgets}
    cross = {b: (sum(m[(s, b)] for s in (2, 3, 4, 5, 7, 8))) / 6 for b in budgets}

    summary = {
        "method": "RFGuess (trawling)",
        "paper": "Wang et al., Password Guessing Using Random Forest, USENIX Security 2023",
        "scenarios": {str(s): SCENARIO_NAME[(s, t)] for s, t in
                      [(1, "rockyou"), (2, "000webhost"), (3, "taobao"), (4, "libero"),
                       (5, "rockyou"), (6, "000webhost"), (7, "taobao"), (8, "libero")]},
        "success_rate_pct": {str(s): {str(b): m[(s, b)] for b in budgets} for s in range(1, 9)},
        "avg_8_scenarios": {str(b): round(avg[b], 4) for b in budgets},
        "avg_same_site": {str(b): round(same[b], 4) for b in budgets},
        "avg_cross_site": {str(b): round(cross[b], 4) for b in budgets},
        "baselines_avg_10M": {"PassLLM": 10.95, "PCFG": 7.21, "Markov": 4.18,
                              "RFGuess(本方法)": round(avg[10_000_000], 4)},
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # config.json
    config = {
        "method": "RFGuess",
        "scenario": "trawling (普通批量猜测)",
        "reference_paper": "Wang, Zou, Zhang, Xiu. Password Guessing Using Random Forest. USENIX Security 2023.",
        "feature_encoding": {
            "dim": 26,
            "desc": "6-order 前缀 × 4 维(字符类型0/1/2/3, 类内序号, 键盘行, 键盘列) + 2 个长度特征(口令内位置, 片段内位置)",
            "char_type_map": "0=特殊 1=数字 2=大写 3=小写",
            "serial_map": "a-z=1..26, A-Z=1..26, 1-9=1..9, 0=10, 特殊按ASCII升序1..33",
            "label": "96 类 = 95 个可打印ASCII + 结束符Es(-1), 起始符Bs=0",
        },
        "model": {
            "n_estimators": 30, "criterion": "gini", "min_samples_leaf": 10,
            "max_features": 0.8, "n_jobs": 30, "random_state": 20261106,
        },
        "smoothing": {"type": "add-delta", "delta": 0.001},
        "training": {
            "sources": ["rockyou", "000webhost"],
            "records_per_source": 1000000,
            "n_samples": {"rockyou": 8908437, "000webhost": 11054004},
        },
        "evaluation": {
            "method": "Monte Carlo guess-number estimation (Dell'Amico & Filippone, CCS 2015)",
            "n_samples_mc": 10000000,
            "seed": 20261106,
            "note": "显式枚举 1 亿次在 RFGuess 生成速度(论文实测 130~677 pw/s)下不可行，采用论文同款蒙特卡洛估计",
        },
        "hardware": {"cpu": "192 核", "ram": "1TB", "gpu": "RTX 4090 D 24GB (训练未用GPU，随机森林为CPU)"},
        "env": {"python": "3.12.3", "sklearn": "1.10.0", "numpy": "2.4.6"},
    }
    (ROOT / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # runtime.json
    rt = {"model": {"rockyou": {"train_seconds": 606.0, "peak_rss_mb": 25208.0, "model_mb": 9205.1},
                    "000webhost": {"train_seconds": 779.4, "peak_rss_mb": 38881.0, "model_mb": 16548.3}},
          "sampling": {"rockyou_seconds": 1708, "000webhost_seconds": 3020,
                       "n_samples": 10000000},
          "guess_number_estimation": {"per_test_set_seconds": "约 20~25"},
          "note": "训练在 GPU 服务器(192核/1TB内存)完成；随机森林为 CPU 计算，未使用 GPU。"}
    (ROOT / "runtime.json").write_text(json.dumps(rt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("八场景平均（%）:", {str(b): round(avg[b], 4) for b in budgets})
    print("同站平均（%）:", {str(b): round(same[b], 4) for b in budgets})
    print("跨站平均（%）:", {str(b): round(cross[b], 4) for b in budgets})
    print("已写: results/metrics.csv, results/summary.json, config.json, runtime.json")


if __name__ == "__main__":
    main()
