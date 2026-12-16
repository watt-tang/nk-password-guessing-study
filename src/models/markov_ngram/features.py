# -*- coding: utf-8 -*-
"""五维口令特征分类（对应组长规范 4.1 的“建议分类”，口径须与全组统一后再定稿）。

维度与类别：
- 长度：1-4 / 5-8 / 9-12 / 13-16 / 17-24 / 25-32
- 字符组成：纯小写 / 纯大写 / 纯数字 / 字母数字 / 字母特殊字符 / 数字特殊字符 / 其他混合
- 结构模式：字母→数字 / 数字→字母 / 字母→数字→特殊字符 / 单一类型 / 其他结构
- 重复特征：重复子串 / 重复字符 / 无明显重复
- 片段特征：常见数字片段 / 高频片段 / 低频片段（高频片段依赖训练集子串统计）

所有函数均为确定性纯函数，不依赖随机数。片段特征的“高频”集合由训练集构建。
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Set

# 常见数字片段（固定规则，用于“常见数字片段”类别）
COMMON_DIGIT = (
    "123", "1234", "12345", "123456", "1234567", "12345678",
    "000", "0000", "00000", "111", "1111", "222", "333", "444", "555",
    "666", "777", "888", "999", "6666", "8888", "000000", "111111",
    "520", "521", "1314", "5201314", "1314520", "10086",
    "1990", "1991", "1992", "1993", "1994", "1995", "1996", "1997",
    "1998", "1999", "2000", "2001", "2002", "2003", "2004", "2005",
    "2006", "2007", "2008", "2009", "2010", "2011", "2012", "2013",
    "2014", "2015", "2016", "2017", "2018", "2019", "2020", "2021",
    "2022", "2023", "2024", "2025", "2026",
)


def length_bin(pw: str) -> str:
    n = len(pw)
    if n <= 4:
        return "1-4"
    if n <= 8:
        return "5-8"
    if n <= 12:
        return "9-12"
    if n <= 16:
        return "13-16"
    if n <= 24:
        return "17-24"
    return "25-32"


def char_composition(pw: str) -> str:
    lo = any(c.islower() for c in pw)
    up = any(c.isupper() for c in pw)
    d = any(c.isdigit() for c in pw)
    s = any((not c.isalnum()) for c in pw)
    letter = lo or up
    if lo and not up and not d and not s:
        return "纯小写"
    if up and not lo and not d and not s:
        return "纯大写"
    if d and not letter and not s:
        return "纯数字"
    if letter and d and not s:
        return "字母数字"
    if letter and s and not d:
        return "字母特殊字符"
    if d and s and not letter:
        return "数字特殊字符"
    return "其他混合"


def structure(pw: str) -> str:
    runs = []
    for c in pw:
        if c.isalpha():
            k = "L"
        elif c.isdigit():
            k = "D"
        else:
            k = "S"
        if not runs or runs[-1] != k:
            runs.append(k)
    sig = "→".join(runs)
    if sig == "L→D":
        return "字母→数字"
    if sig == "D→L":
        return "数字→字母"
    if sig == "L→D→S":
        return "字母→数字→特殊字符"
    if len(runs) == 1:
        return "单一类型"
    return "其他结构"


def repetition(pw: str) -> str:
    if re.search(r"(.)\1\1", pw):       # 连续 3 个以上相同字符
        return "重复字符"
    if re.search(r"(.{2,})\1", pw):     # 相邻重复子串（长度 >= 2）
        return "重复子串"
    return "无明显重复"


class FragmentStats:
    """基于训练集子串频次构建“高频片段”集合，用于片段特征分类。"""

    def __init__(self, top_k: int = 2000, min_len: int = 3, max_len: int = 5):
        self.top_k = top_k
        self.min_len = min_len
        self.max_len = max_len
        self.high_freq: Set[str] = set()

    def build(self, passwords: Iterable[str]) -> "FragmentStats":
        counter: Counter = Counter()
        for pw in passwords:
            n = len(pw)
            for L in range(self.min_len, self.max_len + 1):
                for i in range(n - L + 1):
                    counter[pw[i:i + L]] += 1
        self.high_freq = {s for s, _ in counter.most_common(self.top_k)}
        return self

    def classify(self, pw: str) -> str:
        for d in COMMON_DIGIT:
            if d in pw:
                return "常见数字片段"
        for L in range(self.max_len, self.min_len - 1, -1):
            for i in range(len(pw) - L + 1):
                if pw[i:i + L] in self.high_freq:
                    return "高频片段"
        return "低频片段"


DIMENSIONS = ("长度", "字符组成", "结构", "重复", "片段")

_FN = {
    "长度": length_bin,
    "字符组成": char_composition,
    "结构": structure,
    "重复": repetition,
}


def classify_all(pw: str, fragments: FragmentStats) -> dict:
    """返回 {维度: 类别}。片段维度需要训练集构建的 FragmentStats。"""
    out = {dim: _FN[dim](pw) for dim in ("长度", "字符组成", "结构", "重复")}
    out["片段"] = fragments.classify(pw)
    return out
