"""Mechanical tests use synthetic strings, never course test answers."""
import itertools
from pathlib import Path
import tempfile
import unittest

import alternative_models as models


class AlternativesTests(unittest.TestCase):
    def test_exact_product_order_matches_exhaustive(self):
        for left, right in (([8, 4, 1], [7, 3, 1]), ([3, 3, 3], [2, 2]), ([5], [2, 1]), ([], [1])):
            expected = sorted(itertools.product(range(len(left)), range(len(right))), key=lambda ij: (-left[ij[0]] * right[ij[1]], ij[0], ij[1]))
            self.assertEqual(list(models.product_indices(left, right)), expected)

    def test_split_preserves_spaces_and_case(self):
        self.assertEqual(models.split_affix(b" 42Alpha! "), (b"alpha", (b" 42", "title", b"! ")))
        self.assertEqual(models.split_affix(b"ALPHA123"), (b"alpha", (b"", "upper", b"123")))
        self.assertIsNone(models.split_affix(b"aLpHa123"))
        self.assertIsNone(models.split_affix(b"12345"))
        self.assertEqual(models.split_affix(b"abc_def"), (b"abc", (b"", "lower", b"_def")))

    def test_affix_cartesian_output_and_length(self):
        roots = [(b"alpha", 4), (b"b" * 30, 1)]
        patterns = [(b" ", "title", b"!", 3), (b"", "upper", b"123", 1)]
        guesses = list(models.affix_guesses(roots, patterns))
        self.assertEqual(guesses, [b" Alpha!", b"ALPHA123", b" " + b"B" + b"b" * 29 + b"!"])
        self.assertTrue(all(models.VALID.fullmatch(g) for g in guesses))

    def test_round_robin_retains_repeats_and_order(self):
        self.assertEqual(list(models.round_robin([[b"a", b"b"], [b"a"], [b"c", b"d", b"e"]])), [b"a", b"a", b"c", b"b", b"d", b"e"])

    def test_omen_length32_and_level_order(self):
        model = models.AlphabetLookup("ab ", 3, max_length=32)
        corpus = ["aba", "abb", "abab", "abb ", "a" * 24, "b" * 32]
        for word in corpus:
            model.parse(word)
        model.apply_smoothing()
        self.assertEqual(model.ln_counter, len(corpus))
        self.assertEqual(len(model.ln_lookup), 32)
        with tempfile.TemporaryDirectory(dir=models.ROOT / "tmp") as temp:
            directory = Path(temp) / "omen"
            models.write_omen(model, directory, 3)
            grammar = {}
            self.assertTrue(models.load_rules(str(directory), grammar))
            self.assertIn(30, [n for group in grammar["ln"].values() for n in group])
            optimizer = models.Optimizer(max_length=4)
            actual = []
            # Exhaustively enumerate short strings in a tiny model and compare
            # the generated set at each integer cost against direct scoring.
            grammar["ln"] = {level: [n for n in ns if n <= 2] for level, ns in grammar["ln"].items()}
            ip_costs = {ip: level for level, ips in grammar["ip"].items() for ip in ips}
            cp_costs = {ip + char: level for ip, groups in grammar["cp"].items() for level, chars in groups.items() for char in chars}
            ln_costs = {n + 2: level for level, ns in grammar["ln"].items() for n in ns}
            expected = {}
            for length in (3, 4):
                for chars in itertools.product("ab ", repeat=length):
                    word = "".join(chars)
                    if word[:2] not in ip_costs or any(word[i:i + 3] not in cp_costs for i in range(length - 2)):
                        continue
                    cost = ln_costs[length] + ip_costs[word[:2]] + sum(cp_costs[word[i:i + 3]] for i in range(length - 2))
                    expected.setdefault(cost, set()).add(word)
            for level in range(max(expected) + 1):
                cracker = models.MarkovCracker(grammar, level, optimizer)
                emitted = []
                while (word := cracker.next_guess()) is not None:
                    emitted.append(word)
                self.assertEqual(len(emitted), len(set(emitted)))
                self.assertEqual(set(emitted), expected.get(level, set()))
                actual.extend(emitted)
            self.assertEqual(len(actual), sum(map(len, expected.values())))


if __name__ == "__main__":
    unittest.main()
