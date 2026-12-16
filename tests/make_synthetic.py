# -*- coding: utf-8 -*-
"""生成合成自测数据（仅用于验证程序正确性，不是实验结果）。

生成 2 份训练文件 + 4 份测试文件（每份 100000 种不同口令，满足 report.py 的分母约定）。
口令来自小字母表 + 少量“热门口令”，保证模型能命中部分测试口令，以验证整条流水线。
"""
import random
from pathlib import Path

OUT = Path(__file__).parent / "synthetic_data"
HOT = ["a", "ab", "abc", "abcd", "12", "123", "1234", "xyz", "qwe", "pass",
       "love", "test", "aaaa", "1111", "0000", "abc1", "123abc", "a1b2"]


def make():
    rng = random.Random(20261214)
    alpha = "abcdefghijklmnopqrstuvwxyz"
    charset = alpha + "0123456789"

    def rnd_pw():
        return "".join(rng.choice(charset) for _ in range(rng.randint(1, 6)))

    def train(n, hot_bias=0.6):
        out = []
        for _ in range(n):
            out.append(rng.choice(HOT) if rng.random() < hot_bias else rnd_pw())
        return out

    def test(n):
        seen = set(HOT)
        out = list(HOT)
        while len(out) < n:
            p = rnd_pw()
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "test").mkdir(parents=True, exist_ok=True)

    def write(rel, lines):
        p = OUT / rel
        with open(p, "w", encoding="utf-8", newline="") as f:
            for ln in lines:
                f.write(ln + "\n")

    write("train/rockyou_train.txt", train(4000))
    write("train/000webhost_train.txt", train(4000))
    for s in ("rockyou", "000webhost", "taobao", "libero"):
        write(f"test/{s}_test.txt", test(100_000))
    print("synthetic data written to", OUT)


if __name__ == "__main__":
    make()
