"""Synthetic exhaustive checks; no course test passwords are used."""
import copy
import itertools
import math
import unittest

import model


class ModelTests(unittest.TestCase):
    def test_normalization_and_backoff_unseen_in_context(self):
        prior = {"11": .75, "22": .25}
        context = {"22": 10}
        empirical = model.distribution(prior, context, model.METHODS[1])
        self.assertEqual(empirical, {"22": 1.0})
        smooth = model.distribution(prior, context, model.METHODS[2])
        self.assertAlmostEqual(sum(smooth.values()), 1)
        self.assertAlmostEqual(smooth["11"], 750 / 1010)
        self.assertGreater(smooth["11"], 0)
        self.assertEqual(model.distribution(prior, {}, model.METHODS[2]), prior)
        self.assertEqual(model.flatten(model.grouped_table(smooth)), smooth)

    def test_physical_positions_ignore_capitalization(self):
        grammar = {"D2": [{"prob": 1, "values": ["11"]}], "Y1": [{"prob": 1, "values": ["1990"]}]}
        rows = [{"prob": 1, "replacements": row} for row in (["A4", "C4", "D2"], ["D2", "A4", "C4"], ["A4", "C4", "Y1", "A2", "C2"], ["D2"])]
        model.augment_grammar(grammar, rows, {}, model.METHODS[2])
        self.assertEqual(rows[0]["replacements"], ["A4", "C4", "D2@suffix"])
        self.assertEqual(rows[1]["replacements"], ["D2@prefix", "A4", "C4"])
        self.assertEqual(rows[2]["replacements"][2], "Y1@middle")
        self.assertEqual(rows[3]["replacements"], ["D2"])

    def test_parser_preserves_case_spaces_and_year_type(self):
        detector = model.MultiWordDetector()
        for _ in range(6):
            detector.train("abcd")
        for word in (" 42Abcd99! ", "1990abcd", "abcDEF17"):
            sections = model.parse_sections(word, detector)
            self.assertEqual("".join(t for t, k in sections), word)
            rebuilt = model.restore_multiword(model.export_multiword(detector))
            self.assertEqual(model.parse_sections(word, rebuilt), sections)
        self.assertIn(("1990", "Y1"), model.parse_sections("1990abcd", detector))
        supported, _ = model.base_structure_creation(model.parse_sections("ABC.COM", detector))
        self.assertFalse(supported)

    def test_exhaustive_ordered_enumeration_with_context_keys(self):
        g = object.__new__(model.PositionGrammar)
        g.grammar = {"A2": [{"prob": .5, "values": ["ab", "xy"]}], "C2": [{"prob": .75, "values": ["LL"]}, {"prob": .25, "values": ["UL"]}], "D1@prefix": [{"prob": .75, "values": ["1"]}, {"prob": .25, "values": ["2"]}], "D1@suffix": [{"prob": .5, "values": ["3", "4"]}]}
        g.base = [{"prob": .6, "replacements": ["D1@prefix", "A2", "C2"]}, {"prob": .4, "replacements": ["A2", "C2", "D1@suffix"]}]
        expected = {}
        for word, mask, number in itertools.product(("ab", "xy"), ("LL", "UL"), ("1", "2")):
            rendered = word if mask == "LL" else word.capitalize()
            expected[number + rendered] = .6 * .5 * (.75 if mask == "LL" else .25) * (.75 if number == "1" else .25)
        for word, mask, number in itertools.product(("ab", "xy"), ("LL", "UL"), ("3", "4")):
            expected[(word if mask == "LL" else word.capitalize()) + number] = .4 * .5 * (.75 if mask == "LL" else .25) * .5
        actual = []
        queue = model.PcfgQueue(g)
        while (item := queue.next()) is not None:
            g.print_guess = lambda word: actual.append((word, item["prob"]))
            g.create_guesses(item["pt"])
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(set(word for word, p in actual), set(expected))
        self.assertTrue(all(math.isclose(p, expected[word], rel_tol=1e-12) for word, p in actual))
        self.assertTrue(all(a[1] + 1e-15 >= b[1] for a, b in zip(actual, actual[1:])))


if __name__ == "__main__":
    unittest.main()
