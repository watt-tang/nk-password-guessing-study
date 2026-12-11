import unittest
from features import common_features, frequency_bucket, compact_structure_groups, numeric_context_support


class FeatureTests(unittest.TestCase):
    def test_preserved_space_is_special(self):
        value = common_features(b" a1 ")
        self.assertEqual(value["length"], "1-4")
        self.assertEqual(value["composition"], "letters_digits_special")
        self.assertEqual(value["character_structure"], "S1A1D1S1")

    def test_repetition_definitions_overlap(self):
        self.assertEqual(common_features(b"abab12")["substring_repeat"], "yes")
        self.assertEqual(common_features(b"abab12")["adjacent_character_repeat"], "no")
        self.assertEqual(common_features(b"aaaa")["substring_repeat"], "yes")
        self.assertEqual(common_features(b"aaaa")["adjacent_character_repeat"], "yes")

    def test_length_and_frequency_edges(self):
        self.assertEqual(common_features(b"A" * 32)["length"], "25-32")
        self.assertEqual(common_features(b"AbC")["composition"], "mixed_case_letters")
        self.assertEqual([frequency_bucket(n) for n in (0, 1, 4, 5, 49, 50)], ["unseen", "1-4", "1-4", "5-49", "5-49", "50+"])

    def test_small_structure_pool_preserves_denominators_and_other_dimensions(self):
        labels = {b"a": (0, 2), b"b": (1, 2)}
        info = [(0, "character_structure", "A1"), (0, "character_structure", "D1"), (0, "length", "1-4")]
        compact, counts = compact_structure_groups(labels, info, {0: 1, 1: 1, 2: 2}, minimum=2)
        self.assertEqual(compact, [(0, "character_structure", "other_small_groups"), (0, "length", "1-4")])
        self.assertEqual(dict(counts), {0: 2, 1: 2})
        self.assertEqual(labels, {b"a": (0, 1), b"b": (0, 1)})

    def test_context_support_distinguishes_global_and_local_unseen(self):
        numeric = {"D2": {"11": 10, "22": 5}}
        contexts = {"D2@suffix": {"22": 5}}
        self.assertEqual(numeric_context_support([("aa", "A2"), ("11", "D2")], numeric, contexts), "globally_seen_missing_local")
        self.assertEqual(numeric_context_support([("aa", "A2"), ("22", "D2")], numeric, contexts), "local_observed")
        self.assertEqual(numeric_context_support([("11", "D2")], numeric, contexts), "whole_unchanged")
        self.assertEqual(numeric_context_support([("33", "D2")], numeric, contexts), "globally_unseen")
        self.assertEqual(numeric_context_support([("aa", "A2")], numeric, contexts), "no_numeric")


if __name__ == "__main__":
    unittest.main()
