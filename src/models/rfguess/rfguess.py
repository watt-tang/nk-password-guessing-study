"""RFGuess（trawling 批量猜测）核心库。

对 Wang et al., "Password Guessing Using Random Forest" (USENIX Security 2023)
普通批量猜测流程的忠实复现与适配：

- 每个字符编码为 4 维特征（字符类型 0/1/2/3、类内序号、键盘行、键盘列）；
- 6 阶前缀 + 2 个长度特征 = 26 维特征向量；
- 用随机森林（CART/Gini）做 96 类分类（95 个可打印 ASCII + 结束符 Es）；
- add-δ 平滑（δ=0.001）；
- 猜测次数用论文同款蒙特卡洛方法（[18] Dell'Amico & Filippone）估计，
  因为显式枚举 1 亿次在生成速度 130~677 pw/s 下不可行（论文原文结论）。
"""
from __future__ import annotations

import heapq
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------------
# 字符集与编码
# ---------------------------------------------------------------------------
PRINTABLE = "".join(chr(c) for c in range(32, 127))  # 95 个可打印 ASCII（含空格）
N_CHAR = 95
N_CLASS = 96            # 95 字符 + 结束符
END_LABEL = 0           # 结束符类标号
N_ORDER = 6             # 前缀阶数
FEATURE_DIM = 26        # 4*6 + 2

SPECIALS = "".join(c for c in PRINTABLE if not c.isalnum())
_SPECIAL_IDX = {c: i + 1 for i, c in enumerate(SPECIALS)}

# 美式键盘布局（4 行 + 移位行），空格放在第 5 行第 1 列（空格键区）
_KEY_ROWS = [
    "`1234567890-=", "qwertyuiop[]\\", "asdfghjkl;'", "zxcvbnm,./",
    "~!@#$%^&*()_+", "QWERTYUIOP{}|", 'ASDFGHJKL:"', "ZXCVBNM<>?",
]
KEY_POS: dict[str, tuple[int, int]] = {}
for _r, _row in enumerate(_KEY_ROWS, 1):
    for _c, _ch in enumerate(_row, 1):
        KEY_POS[_ch] = (_r, _c)
KEY_POS[" "] = (5, 1)


def char_type(c: str) -> int:
    """0=特殊字符 1=数字 2=大写 3=小写（论文口径）。"""
    if c.isdigit():
        return 1
    if c.isupper():
        return 2
    if c.islower():
        return 3
    return 0


def char_serial(c: str) -> int:
    """类内序号：a-z=1..26, A-Z=1..26, 1-9=1..9, 0=10, 特殊按 ASCII 升序 1..33。"""
    if c.islower():
        return ord(c) - 96
    if c.isupper():
        return ord(c) - 64
    if c.isdigit():
        return 10 if c == "0" else int(c)
    return _SPECIAL_IDX[c]


def _char_feat(c: str) -> tuple[int, int, int, int]:
    row, col = KEY_POS[c]
    return (char_type(c), char_serial(c), row, col)


def label_of(c: str) -> int:
    """字符 -> 类标号 1..95（space=1, ... '~'=95）。"""
    return ord(c) - 31


def char_of(label: int) -> str:
    """类标号 1..95 -> 字符。"""
    return chr(label + 31)


def _seg_starts(pw: str) -> list[int]:
    starts = [0]
    for i in range(1, len(pw)):
        if char_type(pw[i]) != char_type(pw[i - 1]):
            starts.append(i)
    return starts


def seg_offset(pw: str, i: int) -> int:
    """位置 i（0-based，i 可为 len(pw) 表示结束符位置）在所在 L/D/S 片段内的 0-based 偏移。

    注意：位置 i 的分段边界取决于 pw[i] 的类型。若用来构造“预测位置 i”的特征，
    只能传入已生成的前缀 pw[:i]；否则会提前看到下一位字符。请使用 prefix_seg_offset()。
    """
    s = 0
    for st in _seg_starts(pw):
        if st <= i:
            s = st
        else:
            break
    return i - s


def prefix_seg_offset(pw: str, i: int) -> int:
    """预测位置 i 时可见的片段内偏移：只使用已生成的前缀 pw[:i]。"""
    return seg_offset(pw[:i], i)


def prefix_features(pw: str, i: int) -> list[int]:
    """预测位置 i（0-based，i==len(pw) 表示预测结束符）处的 26 维特征。

    所有特征只依赖已生成的前缀 pw[:i]；i == len(pw) 时整串口令就是前缀（预测结束符）。
    """
    pre = pw[max(0, i - N_ORDER): i]
    feat: list[int] = []
    for _ in range(N_ORDER - len(pre)):
        feat.extend((0, 0, 0, 0))          # 起始符号 Bs
    for ch in pre:
        feat.extend(_char_feat(ch))
    feat.append(i)                          # offsetInPassword（目标字符的 0-based 下标）
    feat.append(prefix_seg_offset(pw, i))   # offsetInSegment（只看已生成前缀）
    return feat


def pw_to_samples(pw: str):
    """一条口令 -> (特征, 类标号) 序列：每个字符一次预测 + 一次结束符预测。"""
    L = len(pw)
    for i in range(L):
        yield prefix_features(pw, i), label_of(pw[i])
    yield prefix_features(pw, L), END_LABEL


# ---------------------------------------------------------------------------
# 训练数据构造
# ---------------------------------------------------------------------------
def build_dataset(passwords, max_passwords=None, seed=20261106):
    """把口令列表转为 (X int8[n,26], y int16[n])。

    max_passwords 非空时先用种子抽样口令条数（在口令层面抽样，而非样本层面）。
    """
    passwords = list(passwords)
    if max_passwords is not None and len(passwords) > max_passwords:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(passwords), max_passwords, replace=False)
        passwords = [passwords[i] for i in idx]
    total = sum(len(p) + 1 for p in passwords)
    X = np.empty((total, FEATURE_DIM), dtype=np.int8)
    y = np.empty(total, dtype=np.int16)
    k = 0
    for p in passwords:
        for feat, lab in pw_to_samples(p):
            X[k] = feat
            y[k] = lab
            k += 1
    return X, y


def train_model(X, y, n_estimators=30, min_samples_leaf=10, max_features=0.8,
                n_jobs=4, criterion="gini", random_state=20261106):
    t0 = time.time()
    clf = RandomForestClassifier(
        n_estimators=n_estimators, criterion=criterion,
        min_samples_leaf=min_samples_leaf, max_features=max_features,
        n_jobs=n_jobs, random_state=random_state,
    )
    clf.fit(X, y)
    return clf, time.time() - t0


# ---------------------------------------------------------------------------
# 平滑条件概率
# ---------------------------------------------------------------------------
def smooth_proba(clf: RandomForestClassifier, X: np.ndarray, delta: float = 1e-3):
    """返回 (n, 96) 的 add-δ 平滑条件概率矩阵（列 0=结束符，1..95=字符）。"""
    raw = clf.predict_proba(X)                       # (n, n_seen)
    full = np.zeros((len(X), N_CLASS), dtype=np.float64)
    full[:, clf.classes_.astype(int)] = raw
    full = (full + delta) / (1.0 + delta * N_CLASS)
    return full


# ---------------------------------------------------------------------------
# 概率 / 采样
# ---------------------------------------------------------------------------
def password_logprob(clf, pw: str, delta=1e-3) -> float:
    """log P(pw)，含结束符转移项。"""
    L = len(pw)
    logp = 0.0
    feats = []
    for i in range(L + 1):
        feats.append(prefix_features(pw, i))
    probs = smooth_proba(clf, np.asarray(feats, dtype=np.int8), delta)
    for i in range(L):
        logp += np.log(probs[i, label_of(pw[i])])
    logp += np.log(probs[L, END_LABEL])
    return logp


def sample_batch(clf, n, delta=1e-3, rng_seed=20261106, max_len=32, chunk=20000):
    """祖先采样 n 条口令，返回 (list[str], logp[n])。逐块向量化预测，控制峰值内存。"""
    rng = np.random.RandomState(rng_seed)
    prefixes = ["" for _ in range(n)]
    logps = np.zeros(n, dtype=np.float64)
    alive = np.arange(n, dtype=np.int64)   # 存活的序列下标
    out: list[str] = []
    for _ in range(max_len):
        m = len(alive)
        if m == 0:
            break
        new_alive: list[int] = []
        for start in range(0, m, chunk):
            block = alive[start:start + chunk]
            feats = np.asarray(
                [prefix_features(prefixes[i], len(prefixes[i])) for i in block],
                dtype=np.int8)
            probs = smooth_proba(clf, feats, delta)          # (b, 96)
            r = rng.rand(len(block))
            cum = np.cumsum(probs, axis=1)
            picks = (cum < r[:, None]).sum(axis=1)           # 每行采中的类别
            for j, i in enumerate(block):
                c = int(picks[j])
                if c == END_LABEL:
                    out.append(prefixes[i])
                else:
                    logps[i] += np.log(probs[j, c])
                    prefixes[i] += char_of(c)
                    new_alive.append(i)
        alive = np.asarray(new_alive, dtype=np.int64)
    for i in alive:                       # 达到 max_len 仍未结束的强制收尾
        out.append(prefixes[i])
    return out, logps


def batch_password_logprobs(clf, pws, delta=1e-3, feat_chunk=50000):
    """批量计算每条口令的 log P(pw)（含结束符转移项）。返回 np.ndarray。"""
    n = len(pws)
    total = sum(len(p) + 1 for p in pws)
    X = np.empty((total, FEATURE_DIM), dtype=np.int8)
    labels = np.empty(total, dtype=np.int16)
    pw_of = np.empty(total, dtype=np.int32)
    k = 0
    for bi, pw in enumerate(pws):
        L = len(pw)
        for i in range(L):
            X[k] = prefix_features(pw, i)
            labels[k] = label_of(pw[i])
            pw_of[k] = bi
            k += 1
        X[k] = prefix_features(pw, L)
        labels[k] = END_LABEL
        pw_of[k] = bi
        k += 1
    logps = np.zeros(n, dtype=np.float64)
    for s in range(0, total, feat_chunk):
        e = min(s + feat_chunk, total)
        probs = smooth_proba(clf, X[s:e], delta)
        lp = np.log(probs[np.arange(e - s), labels[s:e]])
        logps += np.bincount(pw_of[s:e], weights=lp, minlength=n)
    return logps


# ---------------------------------------------------------------------------
# 蒙特卡洛猜测次数估计（[18]）
# ---------------------------------------------------------------------------
def estimate_guess_numbers(clf, test_pws, sample_logps, delta=1e-3):
    """用重要性采样估计每个测试口令的猜测次数。

    G(p) = 1 + (1/M) Σ_{x~P} I[P(x) > P(p)] / P(x)
    通过把采样 logp 降序排序 + 前缀和，对每个测试口令做向量化二分查找。
    返回 list[float]，与 test_pws 对齐。
    """
    sl = np.sort(sample_logps)[::-1]                 # 降序
    M = len(sl)
    inv = np.exp(-sl)
    cum = np.concatenate(([0.0], np.cumsum(inv)))
    test_logps = batch_password_logprobs(clf, test_pws, delta)
    ks = np.searchsorted(-sl, -test_logps, side="left")
    return (1.0 + cum[ks] / M).tolist()


def success_rates(guesses, budgets):
    """给定每个测试口令的估计猜测次数，返回各预算下的成功率。"""
    g = np.asarray(guesses)
    out = {}
    for b in budgets:
        out[b] = float((g <= b).mean())
    return out


# ---------------------------------------------------------------------------
# 显式 top-K 生成（best-first，用于生成前 1M 猜测并交叉验证蒙特卡洛）
# ---------------------------------------------------------------------------
def generate_topk(clf, k, delta=1e-3, branch=8, max_len=32):
    """best-first 按概率降序生成前 k 条猜测（含重复去重由调用方处理）。"""
    heap = [(-0.0, 0, "")]            # (-logp, tiebreak, prefix)
    emitted = []
    counter = 0
    while heap and len(emitted) < k:
        neglp, _, s = heapq.heappop(heap)
        lp = -neglp
        feats = np.asarray([prefix_features(s, len(s))], dtype=np.int8)
        probs = smooth_proba(clf, feats, delta)[0]
        # 结束事件
        end_p = probs[END_LABEL]
        if end_p > 0 and 1 <= len(s) <= max_len:
            heapq.heappush(heap, (-(lp + np.log(end_p)), counter, s + "\x00END"))
            counter += 1
        # 分支
        if len(s) < max_len:
            order = np.argsort(-probs[1:])[:branch] + 1   # 字符类 1..95
            for c in order:
                p = probs[int(c)]
                if p > 0:
                    heapq.heappush(heap, (-(lp + np.log(p)), counter, s + char_of(int(c))))
                    counter += 1
    # 取出堆里的结束事件
    result = []
    while heap and len(result) < k:
        neglp, _, s = heapq.heappop(heap)
        if s.endswith("\x00END"):
            result.append(s[:-4])
    return result


# ---------------------------------------------------------------------------
# 模型持久化
# ---------------------------------------------------------------------------
def save_model(clf, path: Path, meta: dict):
    joblib.dump({"clf": clf, "meta": meta}, path)


def load_model(path: Path):
    obj = joblib.load(path)
    return obj["clf"], obj["meta"]
