"""RFGuess 结果图：成功曲线 + 五维特征画像 + 同站/跨站对比。"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

SCEN = {1: "S1 RY->RY(same)", 2: "S2 RY->WH", 3: "S3 RY->TB", 4: "S4 RY->LB",
        5: "S5 WH->RY", 6: "S6 WH->WH(same)", 7: "S7 WH->TB", 8: "S8 WH->LB"}
DIM_EN = {"length": "Length", "composition": "Composition", "structure": "Structure",
          "repetition": "Repetition", "fragment": "Fragment"}
CAT_EN = {
    "1-4": "1-4", "5-8": "5-8", "9-12": "9-12", "13-16": "13-16",
    "17-24": "17-24", "25-32": "25-32",
    "纯小写": "lower only", "纯大写": "upper only", "纯数字": "digits only",
    "纯特殊": "special only",
    "字母数字": "letters+digits", "字母特殊": "letters+special", "数字特殊": "digits+special",
    "其他混合": "mixed", "纯字母": "letters only", "字母→数字": "letters->digits",
    "数字→字母": "digits->letters", "字母+特殊": "letters+special",
    "数字+特殊": "digits+special", "字母+数字+特殊": "L+D+S",
    "重复字符": "repeated char", "重复子串": "repeated substr", "无明显重复": "no repetition",
    "常见字母/单词片段": "common word", "常见数字片段": "common digits",
    "无高频片段": "no common fragment",
}


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def curves_figure():
    rows = load(RES / "curves_rockyou.csv") + load(RES / "curves_000webhost.csv")
    plt.figure(figsize=(10, 6))
    for s in range(1, 9):
        pts = sorted((int(r["budget"]), float(r["success_rate_pct"]))
                     for r in rows if int(r["scenario"]) == s)
        plt.plot([x for x, _ in pts], [y for _, y in pts], marker="o", label=SCEN[s])
    plt.xscale("log")
    plt.xlabel("Guesses (log scale)")
    plt.ylabel("Success rate (%)")
    plt.title("RFGuess success rate curves (8 scenarios)")
    plt.legend(fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "success_curves.png", dpi=150)
    plt.close()


def profile_figure():
    rows = load(RES / "feature_profile_rockyou.csv") + load(RES / "feature_profile_000webhost.csv")
    rows = [r for r in rows if int(r["budget"]) == 10_000_000]
    dims = ["length", "composition", "structure", "repetition", "fragment"]
    fig, axes = plt.subplots(len(dims), 1, figsize=(10, 3.0 * len(dims)))
    for ax, dim in zip(axes, dims):
        agg = defaultdict(lambda: [0, 0])
        for r in rows:
            if r["dimension"] == dim:
                agg[r["category"]][0] += int(r["hits"])
                agg[r["category"]][1] += int(r["group_total"])
        items = sorted(((CAT_EN.get(c, c), h / t * 100 if t else 0, t) for c, (h, t) in agg.items()),
                       key=lambda x: -x[1])
        cats = [x[0] for x in items]
        vals = [x[1] for x in items]
        ax.bar(range(len(cats)), vals)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Success rate (%)")
        ax.set_title(f"{DIM_EN[dim]} @10M guesses (8 scenarios weighted)")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "feature_profile.png", dpi=150)
    plt.close()


def site_figure():
    rows = load(RES / "metrics.csv")
    budgets = [1_000_000, 10_000_000, 100_000_000]
    m = {(int(r["scenario"]), int(r["budget"])): float(r["success_rate_pct"]) for r in rows}
    same = [np.mean([m[(1, b)], m[(6, b)]]) for b in budgets]
    cross = [np.mean([m[(s, b)] for s in (2, 3, 4, 5, 7, 8)]) for b in budgets]
    x = np.arange(3)
    w = 0.35
    plt.figure(figsize=(7, 5))
    plt.bar(x - w / 2, same, w, label="Same-site (S1, S6)")
    plt.bar(x + w / 2, cross, w, label="Cross-site (other 6)")
    plt.xticks(x, ["1M", "10M", "100M"])
    plt.ylabel("Avg success rate (%)")
    plt.title("Same-site vs cross-site")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "same_vs_cross.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    curves_figure()
    profile_figure()
    site_figure()
    print("figures generated")
