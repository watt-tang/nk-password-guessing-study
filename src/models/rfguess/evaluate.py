"""蒙特卡洛评测 RFGuess：8 场景 × 3 计分点成功率、7 档曲线、5 维特征画像。

猜测次数用论文同款蒙特卡洛重要性采样估计（[18]），显式枚举 1 亿次在
RFGuess 生成速度（130~677 pw/s）下不可行。

用法：
    python evaluate.py --source rockyou --n-samples 5000000
    python evaluate.py --source 000webhost --n-samples 5000000
"""
import argparse
import csv
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfguess as R

DATA = Path(__file__).resolve().parent / "data"
MODELS = Path(__file__).resolve().parent / "models"
RES = Path(__file__).resolve().parent / "results"

MAIN_BUDGETS = [1_000_000, 10_000_000, 100_000_000]
CURVE_BUDGETS = [100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000]
TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")
SCENARIO = {
    ("rockyou", "rockyou"): 1, ("rockyou", "000webhost"): 2,
    ("rockyou", "taobao"): 3, ("rockyou", "libero"): 4,
    ("000webhost", "rockyou"): 5, ("000webhost", "000webhost"): 6,
    ("000webhost", "taobao"): 7, ("000webhost", "libero"): 8,
}


# ---------------------------------------------------------------------------
# 特征画像分类（与团队规范对齐）
# ---------------------------------------------------------------------------
def classify_length(pw):
    L = len(pw)
    for hi, lab in ((4, "1-4"), (8, "5-8"), (12, "9-12"), (16, "13-16"), (24, "17-24")):
        if L <= hi:
            return lab
    return "25-32"


def classify_composition(pw):
    lo = any(c.islower() for c in pw)
    up = any(c.isupper() for c in pw)
    dg = any(c.isdigit() for c in pw)
    sp = any(not c.isalnum() for c in pw)
    kinds = (lo, up, dg, sp)
    if kinds == (True, False, False, False):
        return "纯小写"
    if kinds == (False, True, False, False):
        return "纯大写"
    if kinds == (False, False, True, False):
        return "纯数字"
    if (lo or up) and dg and not sp:
        return "字母数字"
    if (lo or up) and sp and not dg:
        return "字母特殊"
    if dg and sp and not (lo or up):
        return "数字特殊"
    return "其他混合"


def classify_structure(pw):
    seg = []
    for c in pw:
        t = R.char_type(c)
        sym = "L" if t in (2, 3) else ("D" if t == 1 else "S")
        if not seg or seg[-1] != sym:
            seg.append(sym)
    s = "".join(seg)
    if s == "L":
        return "纯字母"
    if s == "D":
        return "纯数字"
    if s == "S":
        return "纯特殊"
    if "L" in s and "D" in s and "S" in s:
        return "字母+数字+特殊"
    if "L" in s and "D" in s:
        return "字母→数字" if s[0] == "L" else "数字→字母"
    if "L" in s and "S" in s:
        return "字母+特殊"
    if "D" in s and "S" in s:
        return "数字+特殊"
    return "其他"


def classify_repetition(pw):
    # 连续重复字符 >=3
    i = 0
    while i < len(pw):
        j = i
        while j < len(pw) and pw[j] == pw[i]:
            j += 1
        if j - i >= 3:
            return "重复字符"
        i = j
    # 连续重复子串（长度>=2 重复>=2）
    for L in range(2, len(pw) // 2 + 1):
        for i in range(len(pw) - 2 * L + 1):
            if pw[i:i + L] == pw[i + L:i + 2 * L]:
                return "重复子串"
    return "无明显重复"


_COMMON_WORD = ("love", "ilove", "pass", "password", "admin", "qwerty", "abc",
                "asdf", "hello", "master", "dragon", "monkey", "welcome",
                "princess", "shadow", "superman", "letmein", "star", "angel",
                "baby", "secret", "sunshine", "hunter", "jordan", "baseball",
                "football", "charlie", "cookie", "flower", "diamond", "money")
_COMMON_NUM = ("123456", "12345", "1234", "123", "123456789", "000", "0000",
               "111", "1111", "222", "666", "888", "520", "521", "1314",
               "2020", "2019", "2018", "2017", "2016", "2015", "1990", "1991",
               "1992", "1993", "1994", "1995", "1996", "1997", "1998", "1999",
               "2000", "2001", "2002", "2003", "2004", "2005", "2006", "2007",
               "2008", "2009", "2010", "2011", "2012", "2013", "2014", "456",
               "789", "007")


def classify_fragment(pw):
    lw = pw.lower()
    for f in _COMMON_WORD:
        if f in lw:
            return "常见字母/单词片段"
    for f in _COMMON_NUM:
        if f in pw:
            return "常见数字片段"
    return "无高频片段"


DIMENSIONS = [
    ("length", classify_length),
    ("composition", classify_composition),
    ("structure", classify_structure),
    ("repetition", classify_repetition),
    ("fragment", classify_fragment),
]


def load_tests(name):
    with open(DATA / f"test_{name}.txt", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=("rockyou", "000webhost"))
    ap.add_argument("--n-samples", type=int, default=5_000_000)
    ap.add_argument("--seed", type=int, default=20261106)
    args = ap.parse_args()

    RES.mkdir(exist_ok=True)
    clf, meta = R.load_model(MODELS / f"rfguess_{args.source}.joblib")
    print(f"模型 {args.source} 已加载（训练口令 {meta['n_passwords']} 条）", flush=True)

    t0 = time.time()
    samples, sample_logps = R.sample_batch(clf, args.n_samples, rng_seed=args.seed)
    print(f"蒙特卡洛采样 {len(samples)} 条：{time.time()-t0:.0f}s", flush=True)

    metrics_rows, curves_rows, profile_rows = [], [], []
    for tname in TEST_SOURCES:
        tests = load_tests(tname)
        t0 = time.time()
        guesses = R.estimate_guess_numbers(clf, tests, sample_logps)
        print(f"  {tname}: {len(tests)} 条，估计猜测次数 {time.time()-t0:.0f}s", flush=True)
        g = np.asarray(guesses)
        scen = SCENARIO[(args.source, tname)]
        for b in MAIN_BUDGETS:
            rate = float((g <= b).mean())
            metrics_rows.append(dict(model="RFGuess", train_source=args.source,
                                     test_source=tname, scenario=scen, budget=b,
                                     hits=round(rate * 100000), test_total=100000,
                                     success_rate_pct=round(rate * 100, 4)))
        for b in CURVE_BUDGETS:
            rate = float((g <= b).mean())
            curves_rows.append(dict(model="RFGuess", train_source=args.source,
                                    test_source=tname, scenario=scen, budget=b,
                                    hits=round(rate * 100000), test_total=100000,
                                    success_rate_pct=round(rate * 100, 4)))
        # 特征画像（3 个计分点）
        groups_by_dim = {}
        for dim, fn in DIMENSIONS:
            groups = defaultdict(list)
            for idx, pw in enumerate(tests):
                groups[fn(pw)].append(idx)
            groups_by_dim[dim] = groups
        for b in MAIN_BUDGETS:
            for dim, _ in DIMENSIONS:
                for cat, idxs in groups_by_dim[dim].items():
                    sub = g[idxs]
                    rate = float((sub <= b).mean())
                    profile_rows.append(dict(
                        model="RFGuess", train_source=args.source, test_source=tname,
                        scenario=scen, budget=b, dimension=dim, category=cat,
                        hits=round(rate * len(sub)), group_total=len(sub),
                        success_rate_pct=round(rate * 100, 4)))

    mf = ["model", "train_source", "test_source", "scenario", "budget",
          "hits", "test_total", "success_rate_pct"]
    write_csv(RES / f"metrics_{args.source}.csv", mf, metrics_rows)
    write_csv(RES / f"curves_{args.source}.csv", mf, curves_rows)
    pf = mf[:5] + ["dimension", "category", "hits", "group_total", "success_rate_pct"]
    write_csv(RES / f"feature_profile_{args.source}.csv", pf, profile_rows)

    # 汇总：8 场景平均
    m = np.array([r["success_rate_pct"] for r in metrics_rows]).reshape(4, 3)
    print("\n===== 8 场景 × 3 计分点成功率（%）=====")
    print("场景      100万     1000万    1亿")
    for i, t in enumerate(TEST_SOURCES):
        print(f"{t:10s} {m[i,0]:8.4f} {m[i,1]:8.4f} {m[i,2]:8.4f}")
    print(f"八场景平均 {m[:,0].mean():8.4f} {m[:,1].mean():8.4f} {m[:,2].mean():8.4f}")
    print(f"\n文件已写：results/metrics_{args.source}.csv 等")


if __name__ == "__main__":
    main()
