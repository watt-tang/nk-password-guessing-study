# -*- coding: utf-8 -*-
"""按课件第 4 页口径准备数据（清洗 → 测试集 → 训练集），输出 UTF-8 文本。

口径（与课件逐条对应）：
- 清洗：读取 .pickle，只去掉行尾 CR/LF，保留大小写与普通空格（含首尾空格）；
  口令长度 1..32 且每个字符均为可打印 ASCII（U+0020..U+007E）。
- 先取四份测试集：按 RockYou、000webhost、Taobao、Libero 顺序；每份先去重、
  排除此前测试集已选口令，再按取数规则取 10 万种。
- 再取两份训练集：排除四份测试集的全部口令，保留其余记录重复频次，各取 100 万条；
  两份训练集之间允许重叠。
- 取数规则：每份先将口令列表按 ASCII 升序排序，新建 rng = random.Random(20261106)
  并 rng.shuffle(passwords)，取前 N 条；输出每行一个口令、每行 LF 结尾（含末行）。

输入为 MAYA 仓库的 .pickle（加载后为含密码的列表，或含 'passwords' 键的字典）。
"""
from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

SEED = 20261106
TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")
TRAIN_SOURCES = ("rockyou", "000webhost")
N_TEST = 100_000
N_TRAIN = 1_000_000


def clean_records(records: Iterable) -> List[str]:
    out: List[str] = []
    for r in records:
        if isinstance(r, bytes):
            try:
                r = r.decode("utf-8")
            except UnicodeDecodeError:
                r = r.decode("utf-8", "replace")
        if not isinstance(r, str):
            r = str(r)
        r = r.rstrip("\r\n")
        if 1 <= len(r) <= 32 and all(0x20 <= ord(c) <= 0x7E for c in r):
            out.append(r)
    return out


def load_pickle(path: Path) -> List:
    """读取 MAYA 的 .pickle。

    MAYA 有两种格式：count/plain/email 类为真正的 Python pickle（list 或含
    'passwords' 键的 dict）；formatted 类（rockyou/000webhost/taobao/libero）
    实际是“每行一个口令”的文本文件改名而来。这里两种都能读。
    """
    with open(path, "rb") as f:
        raw = f.read()
    obj = None
    try:
        obj = pickle.loads(raw)
    except Exception:
        obj = None
    if obj is None:
        # 文本文件：每行一个口令
        return raw.decode("utf-8", "replace").splitlines()
    if isinstance(obj, dict):
        for key in ("passwords", "data", "pwds"):
            if key in obj:
                obj = obj[key]
                break
    if isinstance(obj, (str, bytes)):      # 某些 pickle 直接存一大段文本
        return obj.splitlines()
    return list(obj)


def prepare_splits(raw: Dict[str, Sequence[str]],
                   n_test: int = N_TEST, n_train: int = N_TRAIN,
                   seed: int = SEED,
                   test_sources: Sequence[str] = TEST_SOURCES,
                   train_sources: Sequence[str] = TRAIN_SOURCES):
    """返回 (test_sets, train_sets)。每份独立新建 random.Random(seed)。"""
    cleaned = {s: clean_records(raw[s]) for s in list(test_sources) + list(train_sources)}

    test_sets: Dict[str, List[str]] = {}
    chosen = set()
    for s in test_sources:
        unique = list(dict.fromkeys(cleaned[s]))       # 去重，保持首次出现顺序
        unique = [p for p in unique if p not in chosen]  # 排除此前测试集已选
        unique.sort()                                  # ASCII 升序
        rng = random.Random(seed)                      # 每份独立新建
        rng.shuffle(unique)
        sel = unique[:n_test]
        test_sets[s] = sel
        chosen.update(sel)

    train_sets: Dict[str, List[str]] = {}
    for s in train_sources:
        kept = [p for p in cleaned[s] if p not in chosen]  # 排除测试口令，保留重复
        kept.sort()
        rng = random.Random(seed)
        rng.shuffle(kept)
        train_sets[s] = kept[:n_train]

    return test_sets, train_sets


def write_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        for line in lines:
            f.write(line + "\n")          # 每行 LF，含末行


def main() -> None:
    ap = argparse.ArgumentParser(description="按课件口径准备训练/测试数据")
    ap.add_argument("--rockyou", required=True, dest="rockyou", help="rockyou.pickle 路径")
    ap.add_argument("--webhost", required=True, dest="webhost", help="000webhost.pickle 路径")
    ap.add_argument("--taobao", required=True, dest="taobao", help="taobao.pickle 路径")
    ap.add_argument("--libero", required=True, dest="libero", help="libero.pickle 路径")
    ap.add_argument("--out-dir", required=True, help="输出目录（生成 data/train、data/test）")
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    args = ap.parse_args()

    out = Path(args.out_dir)
    raw = {
        "rockyou": load_pickle(Path(args.rockyou)),
        "000webhost": load_pickle(Path(args.webhost)),
        "taobao": load_pickle(Path(args.taobao)),
        "libero": load_pickle(Path(args.libero)),
    }
    test_sets, train_sets = prepare_splits(raw, n_test=args.n_test, n_train=args.n_train)

    for s in TEST_SOURCES:
        write_lines(out / "test" / f"{s}_test.txt", test_sets[s])
    for s in TRAIN_SOURCES:
        write_lines(out / "train" / f"{s}_train.txt", train_sets[s])

    print("数据准备完成：")
    for s in TEST_SOURCES:
        print(f"  test/{s}_test.txt  {len(test_sets[s])} 种")
    for s in TRAIN_SOURCES:
        print(f"  train/{s}_train.txt  {len(train_sets[s])} 条")


if __name__ == "__main__":
    main()
