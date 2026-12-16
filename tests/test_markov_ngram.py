# -*- coding: utf-8 -*-
"""markov_ngram 单元自测（合成数据，仅验证程序正确性，非实验结论）。

运行（仓库根目录）：python -X utf8 tests/test_markov_ngram.py
"""
import math
import os
import sys
import unittest

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "src",
        "models",
        "markov_ngram",
    ),
)

import features as F
import prepare
from ngram import BOS, CHARSET, MarkovNGram


def _sample_passwords(n=600, seed=7):
    """确定性合成“口令”语料，用于训练自测。"""
    import random
    rng = random.Random(seed)
    alpha = "abcdefghijklmnopqrstuvwxyz"
    digits = "0123456789"
    out = []
    for i in range(n):
        if i % 3 == 0:
            pw = "".join(rng.choice(alpha) for _ in range(rng.randint(3, 6)))
        elif i % 3 == 1:
            pw = "".join(rng.choice(digits) for _ in range(rng.randint(3, 6)))
        else:
            pw = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 3))) + \
                 "".join(rng.choice(digits) for _ in range(rng.randint(1, 3)))
        out.append(pw)
    return out


class TestMarkov(unittest.TestCase):
    def test_addk_normalizes(self):
        m = MarkovNGram(order=3, k=1.0).train(["ab", "abc", "ab"])
        ctx = (BOS, BOS)
        total = sum(math.exp(m.char_logprob(ctx, ch)) for ch in CHARSET)
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_interp_normalizes(self):
        m = MarkovNGram(order=4, k=0.5, interp=[0.02, 0.05, 0.13, 0.30, 0.50]).train(["ab", "abc"])
        ctx = (BOS, BOS, BOS)
        total = sum(math.exp(m.char_logprob(ctx, ch)) for ch in CHARSET)
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_interp_weights_must_sum_one(self):
        with self.assertRaises(ValueError):
            MarkovNGram(order=4, interp=[0.6, 0.3, 0.1, 0.1, 0.1])

    def test_generation_valid_and_ordered(self):
        m = MarkovNGram(order=3, max_len=3).train(_sample_passwords())
        prev = None
        got = 0
        for pw in m.generate(1500):
            self.assertEqual(pw, pw.strip("\x00\x01"))
            self.assertTrue(1 <= len(pw) <= 32)
            self.assertTrue(all(c in CHARSET for c in pw))
            lp = m.log_prob(pw)
            if prev is not None:
                self.assertLessEqual(lp, prev + 1e-9, f"顺序错误: {pw}")
            prev = lp
            got += 1
        self.assertEqual(got, 1500)

    def test_generation_no_duplicates(self):
        m = MarkovNGram(order=3, max_len=3).train(_sample_passwords())
        seen = set()
        for pw in m.generate(1000):
            self.assertNotIn(pw, seen)
            seen.add(pw)

    def test_base_and_improved_differ(self):
        base = MarkovNGram(order=3, k=1.0, max_len=3).train(_sample_passwords())
        imp = MarkovNGram(order=4, k=0.5, interp=[0.02, 0.05, 0.13, 0.30, 0.50], max_len=3).train(_sample_passwords())
        b = [pw for pw in base.generate(300)]
        i = [pw for pw in imp.generate(300)]
        self.assertNotEqual(b, i)

    def test_limit_zero(self):
        m = MarkovNGram(order=3).train(["a"])
        self.assertEqual(list(m.generate(0)), [])

    def test_log_prob_nonpositive(self):
        # log_prob 应 <= 0（概率 <= 1）
        m = MarkovNGram(order=3).train(["password", "123456"])
        self.assertLessEqual(m.log_prob("password"), 0.0)
        self.assertLessEqual(m.log_prob("123456"), 0.0)


class TestFeatures(unittest.TestCase):
    def test_length_bin(self):
        self.assertEqual(F.length_bin("a"), "1-4")
        self.assertEqual(F.length_bin("abcde"), "5-8")
        self.assertEqual(F.length_bin("a" * 9), "9-12")
        self.assertEqual(F.length_bin("a" * 13), "13-16")
        self.assertEqual(F.length_bin("a" * 17), "17-24")
        self.assertEqual(F.length_bin("a" * 32), "25-32")

    def test_char_composition(self):
        self.assertEqual(F.char_composition("abc"), "纯小写")
        self.assertEqual(F.char_composition("ABC"), "纯大写")
        self.assertEqual(F.char_composition("123"), "纯数字")
        self.assertEqual(F.char_composition("abc123"), "字母数字")
        self.assertEqual(F.char_composition("abc!"), "字母特殊字符")
        self.assertEqual(F.char_composition("123!"), "数字特殊字符")
        self.assertEqual(F.char_composition("abc123!"), "其他混合")

    def test_structure(self):
        self.assertEqual(F.structure("abc123"), "字母→数字")
        self.assertEqual(F.structure("123abc"), "数字→字母")
        self.assertEqual(F.structure("abc123!"), "字母→数字→特殊字符")
        self.assertEqual(F.structure("abc"), "单一类型")
        self.assertEqual(F.structure("a1b2"), "其他结构")

    def test_repetition(self):
        self.assertEqual(F.repetition("aaa"), "重复字符")
        self.assertEqual(F.repetition("abcabc"), "重复子串")
        self.assertEqual(F.repetition("abcdef"), "无明显重复")

    def test_fragment(self):
        stats = F.FragmentStats(top_k=2000).build(
            ["hello123", "world", "abc", "123456", "password"])
        self.assertEqual(stats.classify("123456"), "常见数字片段")
        self.assertEqual(stats.classify("hello"), "高频片段")
        self.assertEqual(stats.classify("zzzqqq"), "低频片段")


class TestPrepare(unittest.TestCase):
    def test_clean_records(self):
        self.assertEqual(prepare.clean_records(["abc\r\n", "ab", "  a  ", "a" * 33, "好"]),
                         ["abc", "ab", "  a  "])

    def test_splits_structure_and_determinism(self):
        raw = {
            "rockyou": ["b", "a", "a", "c", "d", "e"],
            "000webhost": ["b", "x", "y", "z"],
            "taobao": ["m", "n", "o"],
            "libero": ["p", "q", "r"],
        }
        t1, tr1 = prepare.prepare_splits(raw, n_test=2, n_train=3, seed=20261106)
        t2, tr2 = prepare.prepare_splits(raw, n_test=2, n_train=3, seed=20261106)
        self.assertEqual(t1, t2)
        self.assertEqual(tr1, tr2)
        # 测试集两两不相交
        all_test = set()
        for s in prepare.TEST_SOURCES:
            self.assertEqual(len(t1[s]), 2)
            for p in t1[s]:
                self.assertNotIn(p, all_test)
                all_test.add(p)
        # 训练集不含任何测试口令，且保留重复频次
        for s in prepare.TRAIN_SOURCES:
            for p in tr1[s]:
                self.assertNotIn(p, all_test)
        # rockyou 训练应包含 "e"（唯一、未被测试选中时），并且 "a" 若保留会重复
        # （此处只验证：训练集元素数等于 n_train，且来自排除测试集后的集合）
        self.assertEqual(len(tr1["rockyou"]), 3)

    def test_split_keeps_multiplicity(self):
        # 构造：训练来源有大量重复，且这些重复不在测试集内
        raw = {
            "rockyou": ["dup"] * 10 + ["uniq1", "uniq2", "uniq3", "uniq4"],
            "000webhost": ["x"] * 5,
            "taobao": ["t1", "t2"],
            "libero": ["l1", "l2"],
        }
        _, tr = prepare.prepare_splits(raw, n_test=1, n_train=4, seed=20261106)
        # 训练保留重复（"dup" 可出现多次），总数固定 n_train
        self.assertEqual(len(tr["rockyou"]), 4)
        self.assertGreaterEqual(tr["rockyou"].count("dup"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
