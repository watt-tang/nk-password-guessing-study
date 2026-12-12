import math
import unittest
from collections import Counter
from itertools import product

from src.models.markov_pcfg.open_vocab import (
    CharacterNgramModel,
    StructureGrammar,
    _mixture_log_probability,
)


class OpenVocabularyModelTests(unittest.TestCase):
    def test_forward_and_reverse_character_models_normalize(self):
        counts = {
            (0, 1): Counter({"a": 3, "b": 2}),
            (0, 2): Counter({"ab": 4, "ba": 2, "aa": 1}),
        }
        for reverse in (False, True):
            model = CharacterNgramModel(counts, order=7, reverse=reverse)
            length_one = math.fsum(
                math.exp(model.log_probability((0, 1), char))
                for char in "abcdefghijklmnopqrstuvwxyz"
            )
            length_two = math.fsum(
                math.exp(model.log_probability((0, 2), "".join(chars)))
                for chars in product("abcdefghijklmnopqrstuvwxyz", repeat=2)
            )
            self.assertAlmostEqual(length_one, 1.0, places=12)
            self.assertAlmostEqual(length_two, 1.0, places=12)

    def test_beam_generates_fixed_length_strings_not_in_training(self):
        counts = {(0, 2): Counter({"ab": 4, "ba": 2})}
        model = CharacterNgramModel(counts, order=7)
        candidates = model.top_candidates((0, 2), width=20)
        self.assertEqual(len(candidates), 20)
        self.assertTrue(all(len(candidate) == 2 for candidate in candidates))
        self.assertTrue(any(candidate not in counts[(0, 2)] for candidate in candidates))

    def test_empirical_markov_mixture_normalizes_over_full_string_space(self):
        counts = {(0, 2): Counter({"ab": 4, "ba": 2})}
        model = CharacterNgramModel(counts, order=2)
        total = sum(counts[(0, 2)].values())
        mass = 0.2
        probabilities = []
        for chars in product("abcdefghijklmnopqrstuvwxyz", repeat=2):
            segment = "".join(chars)
            empirical = counts[(0, 2)].get(segment, 0) / total
            log_q = model.log_probability((0, 2), segment)
            probabilities.append(
                math.exp(_mixture_log_probability(empirical, log_q, mass))
            )
        self.assertAlmostEqual(math.fsum(probabilities), 1.0, places=12)

    def test_structure_grammar_returns_valid_descending_probability_prefix(self):
        counts = Counter(
            {
                ((0, 2), (2, 2)): 20,
                ((0, 3), (2, 2)): 10,
                ((2, 2), (0, 2)): 5,
            }
        )
        grammar = StructureGrammar(counts, sum(counts.values()))
        candidates = grammar.top_structures(50)
        self.assertEqual(len(candidates), 50)
        scores = [score for _structure, score in candidates]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for structure, score in candidates:
            self.assertTrue(structure)
            self.assertLessEqual(sum(length for _class_id, length in structure), 32)
            self.assertTrue(all(left[0] != right[0] for left, right in zip(structure, structure[1:])))
            self.assertTrue(math.isfinite(score))


if __name__ == "__main__":
    unittest.main()

