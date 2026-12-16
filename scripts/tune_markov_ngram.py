"""Markov N-gram 改进版超参数选择：训练来源内部 holdout（不使用正式测试集）。

用法（仓库根目录）：
    py -3.12 scripts/tune_markov_ngram.py loglike --source rockyou
    py -3.12 scripts/tune_markov_ngram.py generate --source rockyou --branch 40 --limit 1000000

holdout：训练记录中按 md5(pw)[:4] % 10 == 0 选出的唯一值；这些值从训练记录中排除。
跨站代理目标：另一训练来源中同样哈希选出的唯一值，并排除本训练来源已出现的值。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "models" / "markov_ngram"))

from src.models.markov_ngram.ngram import MarkovNGram  # noqa: E402

CUR = [0.02, 0.05, 0.13, 0.30, 0.50]
HI = [0.01, 0.03, 0.08, 0.22, 0.66]
V7 = [0.005, 0.015, 0.05, 0.20, 0.73]

LOG_LL_CFGS = [
    ("base3_k1", 3, 1.0, None),
    ("o4_k0.5_cur", 4, 0.5, CUR),
    ("o4_k0.25_cur", 4, 0.25, CUR),
    ("o4_k0.5_hi", 4, 0.5, HI),
    ("o4_k0.15_hi", 4, 0.15, HI),
    ("o4_k0.08_hi", 4, 0.08, HI),
    ("o4_k0.02_v7", 4, 0.02, V7),
    ("o5_k0.5_cur", 5, 0.5, [0.01, 0.02, 0.05, 0.12, 0.30, 0.50]),
]

GEN_CFGS = {
    "cur": (0.5, CUR),
    "comp": (0.08, HI),
    "rock": (0.02, V7),
    "web": (0.15, HI),
}


def is_holdout(pw: str, mod: int = 10) -> bool:
    return int.from_bytes(hashlib.md5(pw.encode("utf-8")).digest()[:4], "big") % mod == 0


def train_path(source: str) -> Path:
    return ROOT / "data" / "processed" / "train" / f"{source}_train.txt"


def load(source: str):
    return train_path(source).read_text(encoding="utf-8").splitlines()


def split(source: str):
    data = load(source)
    hold = sorted({x for x in data if is_holdout(x)})
    hs = set(hold)
    return [x for x in data if x not in hs], hold


def cmd_loglike(args):
    train, hold = split(args.source)
    print(f"source={args.source} train={len(train)} holdout={len(hold)}")
    for name, order, k, interp in LOG_LL_CFGS:
        t = time.time()
        m = MarkovNGram(order=order, k=k, interp=interp, branch=20, band_width=0.3)
        m.train(train)
        char = 0.0
        for pw in hold:
            seq = ["\x00"] * (order - 1) + list(pw)
            for j in range(len(pw)):
                pos = (order - 1) + j
                char += m.char_logprob(tuple(seq[pos - (order - 1): pos]), seq[pos])
        char /= len(hold)
        lenv = sum(m.length_logprob(len(pw)) for pw in hold) / len(hold)
        print(f"{name:16s} total={char + lenv:.4f} t={time.time() - t:.0f}s")
        del m


def cmd_generate(args):
    train, hold_same = split(args.source)
    data = load(args.source)
    other = "000webhost" if args.source == "rockyou" else "rockyou"
    odata = load(other)
    all_vals = set(data)
    hold_cross = sorted({x for x in odata if is_holdout(x)
                         and x not in all_vals and x not in set(hold_same)})
    k, interp = GEN_CFGS[args.cfg]
    m = MarkovNGram(order=4, k=k, interp=interp, branch=args.branch, band_width=0.3)
    m.train(train)
    sets = [set(hold_same), set(hold_cross)]
    seen = [set(), set()]
    hits = [0, 0]
    t = time.time()
    for i, pw in enumerate(m.generate(args.limit), 1):
        for ti, s in enumerate(sets):
            if pw in s and pw not in seen[ti]:
                seen[ti].add(pw)
                hits[ti] += 1
    print(f"source={args.source} cfg={args.cfg} branch={args.branch} limit={args.limit} "
          f"same={100 * hits[0] / len(hold_same):.4f}% "
          f"cross={100 * hits[1] / len(hold_cross):.4f}% "
          f"time={time.time() - t:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("loglike")
    p1.add_argument("--source", default="rockyou")
    p1.set_defaults(func=cmd_loglike)
    p2 = sub.add_parser("generate")
    p2.add_argument("--source", default="rockyou")
    p2.add_argument("--cfg", default="comp", choices=sorted(GEN_CFGS))
    p2.add_argument("--branch", type=int, default=40)
    p2.add_argument("--limit", type=int, default=1_000_000)
    p2.set_defaults(func=cmd_generate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
