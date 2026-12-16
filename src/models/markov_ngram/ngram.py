# -*- coding: utf-8 -*-
"""字符级 Markov N-gram 口令模型（基础版与改进版共用同一实现，靠配置区分）。

覆盖组长分工 A 的要点：
- 可复现的基础 N-gram 基线；
- 不同 N-gram 阶数（order 可配）；
- 高阶与低阶概率插值（interp 权重可配）；
- 平滑（Laplace / add-k）缓解零概率；
- Backoff（短上下文回退，插值版天然包含，未命中上下文自动落到低阶/均匀分布）；
- 口令起始标记 BOS（历史补零）；结束标记通过**口令长度分布**建模（口令在固定长度
  处结束，这是口令猜测里与显式 EOS 等价的常用做法，也便于按概率严格有序生成）；
- 猜测序列生成接口：按估计概率非增序枚举。

字符表 = 可打印 ASCII（U+0020..U+007E），与课件第 4 页口径一致；口令长度 1..32。

概率定义：P(口令) = P(长度 L) × Π_i P(char_i | 前 N-1 个字符)。
生成：对每个长度 L 用固定深度最佳优先（惰性兄弟展开）按字符概率非增序枚举，
      再以“长度先验 + 字符概率”总概率跨长度合并，得到全局非增序。
"""
from __future__ import annotations

import functools
import heapq
import math
import struct
from collections import Counter, defaultdict
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

BOS = "\x00"          # 起始标记（不在可打印 ASCII 内，不会与口令字符冲突）
CHARSET = "".join(chr(c) for c in range(0x20, 0x7F))  # 95 个可打印 ASCII
MIN_LEN = 1
MAX_LEN = 32

Context = Tuple[str, ...]


class MarkovNGram:
    """可训练、可生成有序猜测序列的字符级 n-gram 模型。

    参数
    ----
    order : 阶数 N（上下文长度 N-1）。
    k : add-k 平滑系数（Laplace 为 k=1）。
    interp : None 表示“纯 full-order add-k”（基础版）；否则为长度 order+1 的权重表
        interp[0]=均匀分布，interp[i]=i 阶（i-gram）权重，须求和为 1（改进版插值）。
    length_k : 长度分布的先验平滑系数（add-k over 1..32）。
    """

    def __init__(self, order: int = 3, k: float = 1.0,
                 interp: Optional[Sequence[float]] = None,
                 length_k: float = 1.0, min_len: int = MIN_LEN, max_len: int = MAX_LEN,
                 branch: int = 20, band_width: float = 1.0):
        if order < 1:
            raise ValueError("order 必须 >= 1")
        if interp is not None and len(interp) != order + 1:
            raise ValueError("interp 长度须为 order+1（含均匀分布项）")
        if interp is not None and abs(sum(interp) - 1.0) > 1e-6:
            raise ValueError("interp 权重之和须为 1")
        if branch < 1:
            raise ValueError("branch 必须 >= 1")
        self.order = order
        self.k = float(k)
        self.interp = tuple(interp) if interp is not None else None
        self.length_k = float(length_k)
        self.min_len = min_len
        self.max_len = max_len
        self.branch = min(branch, len(CHARSET))
        self.band_width = float(band_width)
        self.V = len(CHARSET)
        # counts[o][ctx][ch] : o 阶（上下文长度 o-1）下 (ctx -> ch) 的频次，字符仅 95 个
        self.counts: Dict[int, Dict[Context, Counter]] = {
            o: defaultdict(Counter) for o in range(1, order + 1)
        }
        self.totals: Dict[int, Dict[Context, int]] = {
            o: defaultdict(int) for o in range(1, order + 1)
        }
        self.length_counts: Counter = Counter()
        self.n_train = 0
        self._cmin: Optional[float] = None

    # ---------------- 训练 ----------------
    def train(self, passwords: Sequence[str]) -> "MarkovNGram":
        N = self.order
        for pw in passwords:
            seq = list(pw)
            hist = [BOS] * (N - 1) + seq
            for o in range(1, N + 1):
                for j, target in enumerate(seq):          # 目标是真实字符
                    pos = (N - 1) + j
                    ctx = tuple(hist[pos - (o - 1): pos])  # 长度 o-1 的上下文
                    self.counts[o][ctx][target] += 1
                    self.totals[o][ctx] += 1
            self.length_counts[len(pw)] += 1
        self.n_train += len(passwords)
        self._sorted_next.cache_clear()
        return self

    # ---------------- 概率 ----------------
    def _order_prob(self, o: int, ctx: Context, ch: str) -> float:
        """o 阶（上下文长度 o-1）下 P(ch | ctx)，add-k 平滑。"""
        cnt = self.counts[o][ctx]
        total = self.totals[o][ctx]
        return (cnt[ch] + self.k) / (total + self.k * self.V)

    def char_logprob(self, ctx: Context, ch: str) -> float:
        """log P(ch | ctx)。ctx 为满阶上下文（长度 order-1）。"""
        if self.interp is None:
            return math.log(self._order_prob(self.order, ctx, ch))
        p = self.interp[0] / self.V  # 均匀分布项
        for o in range(1, self.order + 1):
            sub = ctx[-(o - 1):] if o > 1 else ()
            p += self.interp[o] * self._order_prob(o, sub, ch)
        return math.log(p)

    def length_logprob(self, L: int) -> float:
        """log P(长度 = L)，add-k 平滑（长度 1..32）。"""
        n_len = self.max_len - self.min_len + 1
        total = self.n_train + self.length_k * n_len
        return math.log((self.length_counts[L] + self.length_k) / total)

    def min_char_cost(self) -> float:
        """单个字符代价 -log P(ch|ctx) 的（有效）下界，用于懒启动时的长度下界。

        精确扫描训练好的各阶计数，取最大字符条件概率 max_p，再令 c_min = -log(max_p)。
        对插值版也成立：插值概率是各阶 add-k 概率与均匀分布的凸组合，故不超过 max(max_p, 1/V)。
        结果缓存，训练后首次调用时计算一次。
        """
        if self._cmin is not None:
            return self._cmin
        if self.n_train == 0:
            self._cmin = math.log(self.V)
            return self._cmin
        max_p = 0.0
        for o in range(1, self.order + 1):
            for ctx, cnt in self.counts[o].items():
                total = self.totals[o][ctx]
                if total <= 0:
                    continue
                p = (max(cnt.values()) + self.k) / (total + self.k * self.V)
                if p > max_p:
                    max_p = p
        max_p = max(max_p, 1.0 / self.V)
        self._cmin = -math.log(max_p)
        return self._cmin

    @functools.lru_cache(maxsize=200_000)
    def _sorted_next(self, ctx: Context) -> Tuple[Tuple[float, str], ...]:
        """ctx 下的下一步 (logprob, char)，按概率降序；只保留概率最高的前 branch 个。

        有限分支（beam 近似）：口令模型每个位置的概率集中在少数高频字符上，前
        branch=20 个字符已覆盖绝大多数概率质量，截断对前 1 亿猜测的影响可忽略，
        但能把生成复杂度从 95^d 降到 branch^d，避免浅层 trie 爆炸。
        """
        out = [(self.char_logprob(ctx, ch), ch) for ch in CHARSET]
        out.sort(key=lambda t: t[0], reverse=True)
        return tuple(out[:self.branch])

    def log_prob(self, pw: str) -> float:
        """完整口令的对数概率（含长度先验）。用于校验生成顺序。"""
        N = self.order
        seq = [BOS] * (N - 1) + list(pw)
        lp = self.length_logprob(len(pw))
        for j in range(len(pw)):
            pos = (N - 1) + j
            ch = seq[pos]
            ctx = tuple(seq[pos - (N - 1): pos])
            lp += self.char_logprob(ctx, ch)
        return lp

    # ---------------- 生成（猜测序列接口） ----------------
    def _max_possible_logprob(self) -> float:
        """任意口令 log_prob 的（有效）上界：每个字符都取最大概率、长度取最优。"""
        cmin = self.min_char_cost()
        return max(self.length_logprob(L) - L * cmin
                   for L in range(self.min_len, self.max_len + 1))

    def _iter_band(self, lo: float, hi: float) -> Iterator[Tuple[float, str]]:
        """yield (logprob, pw)，覆盖所有 lo <= log_prob < hi 的完整口令（带剪枝 DFS）。"""
        cmin = self.min_char_cost()
        N = self.order
        sorted_next = self._sorted_next
        for L in range(self.min_len, self.max_len + 1):
            lpL = self.length_logprob(L)
            if L * (-cmin) + lpL < lo:      # 该长度最优候选都低于带下界
                continue
            stack: List[Tuple[float, Context, str]] = [(0.0, (BOS,) * (N - 1), "")]
            while stack:
                clp, ctx, prefix = stack.pop()
                d = len(prefix)
                if d == L:
                    total = clp + lpL
                    if lo <= total < hi:
                        yield total, prefix
                    continue
                if clp + (L - d) * (-cmin) + lpL < lo:
                    continue
                limit_logp = lo - clp - (L - d - 1) * (-cmin) - lpL
                for logp, ch in sorted_next(ctx):
                    if logp < limit_logp:
                        break
                    stack.append((clp + logp, (ctx + (ch,))[-(N - 1):], prefix + ch))

    def collect_band_keys(self, lo: float, hi: float, remaining: int) -> List[bytes]:
        """收集 [lo, hi) 带内最优 remaining 个候选（按概率降序的紧凑字节键）。

        供断点续跑接口使用：只收集一条概率带，不跨带。
        """
        pack = struct.pack
        push = heapq.heappush
        replace = heapq.heapreplace
        heap: List[bytes] = []
        for lp, pw in self._iter_band(lo, hi):
            # 大端 int64，负 logprob 的字节序与数值序一致；1e-9 量化足够区分
            key = pack(">q", min(0, int(round(lp * 1_000_000_000)))) + pw.encode("ascii")
            if len(heap) < remaining:
                push(heap, key)
            elif key > heap[0]:
                replace(heap, key)
        heap.sort(reverse=True)
        return heap

    def generate(self, limit: int, start_theta: Optional[float] = None,
                 start_emitted: int = 0) -> Iterator[str]:
        """按估计概率非增序生成口令，内存受控（紧凑字节键 + 自建最小堆）。

        概率带 + 逐带输出：从上界起按固定窄带（band_width nat）向下收集候选；每带用
        自建最小堆只保留“还差多少个”的最优候选。候选以紧凑字节键
        `8 字节 logprob(int64) + 口令字节` 存储，避免 heapq.nlargest 内部的
        `(elem, order)` 元组包装，把 1 亿档候选内存从 ~14GB 降到数 GB。
        带按概率严格从上到下，逐带排序输出即全局非增序。

        `start_theta` / `start_emitted` 用于断点续跑（从某条概率带的下界继续）。
        """
        if limit <= 0:
            return
        theta = start_theta if start_theta is not None else self._max_possible_logprob()
        emitted = start_emitted
        delta = self.band_width
        while emitted < limit and theta > -500.0:
            lo = theta - delta
            keys = self.collect_band_keys(lo, theta, limit - emitted)
            for key in keys:
                emitted += 1
                yield key[8:].decode("ascii")
            theta = lo

    # ---------------- 资源估算 ----------------
    def param_count(self) -> int:
        """不同 (阶, 上下文, 下一字符) 三元组的数量，近似模型规模。"""
        return sum(len(cnt) for o in self.counts for cnt in self.counts[o].values())
