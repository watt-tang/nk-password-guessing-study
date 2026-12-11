import unittest
from math import exp, fsum

from src.models.markov_pcfg.markov import BinaryMarkov
from src.models.markov_pcfg.pcfg import BinaryPCFG
from src.models.markov_pcfg.probability import EVENTS, GROUPS, MarkovAdapter, PCFGAdapter, distributions


SPARSE = (12, 0, 0, 3, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 1)


class MarkovTests(unittest.TestCase):
    def test_orders_and_smoothing_produce_normalized_joint_and_contexts(self):
        for order in range(1, 5):
            for backoff in (0.0, 5.0):
                with self.subTest(order=order, backoff=backoff):
                    markov = BinaryMarkov(SPARSE, order, gamma=0.5, backoff=backoff)
                    self.assertAlmostEqual(fsum(map(markov.sequence_probability, EVENTS)), 1.0)
                    for event in EVENTS:
                        for stop in range(4):
                            p0 = markov.conditional_probability(event[:stop], 0)
                            p1 = markov.conditional_probability(event[:stop], 1)
                            self.assertAlmostEqual(p0 + p1, 1.0)
                        self.assertAlmostEqual(
                            markov.sequence_probability(event), exp(markov.sequence_log_probability(event))
                        )

    def test_backoff_inherits_unobserved_suffix_and_interpolates_observed_suffix(self):
        counts = (8,) + (0,) * 15
        unigram = BinaryMarkov(counts, order=1)
        hard = BinaryMarkov(counts, order=3)
        interpolated = BinaryMarkov(counts, order=3, gamma=0.5, backoff=8)
        self.assertAlmostEqual(hard.conditional_probability((1, 1), 0), 9 / 10)
        self.assertAlmostEqual(hard.conditional_probability((0, 1), 0), 9 / 10)
        self.assertAlmostEqual(interpolated.conditional_probability((0, 0), 0), 8.5 / 9)
        self.assertAlmostEqual(unigram.conditional_probability((0, 0), 0), 9 / 10)

        differing = (8,) + (0,) * 11 + (8,) + (0,) * 3
        hard = BinaryMarkov(differing, order=2)
        interpolated = BinaryMarkov(differing, order=2, backoff=8)
        self.assertAlmostEqual(hard.conditional_probability((0,), 0), 9 / 10)
        self.assertAlmostEqual(interpolated.conditional_probability((0,), 0), 0.7)
        self.assertEqual([BinaryMarkov(counts, order=i).cached_contexts for i in range(1, 5)], [4, 10, 18, 26])


class PCFGTests(unittest.TestCase):
    def test_structure_extraction_lidstone_prior_and_terminal_pooling(self):
        counts = (8,) + (0,) * 15
        local = BinaryPCFG(counts)
        pooled = BinaryPCFG(counts, pooling=8)
        self.assertEqual(local.extract_structure((0, 1, 1, 1)), (0, 1))
        self.assertAlmostEqual(local.structure_probability((0, 0)), 9 / 12)
        self.assertAlmostEqual(local.structure_probability((0, 1)), 1 / 12)
        self.assertAlmostEqual(local.terminal_probability((0, 0, 0, 1)), 0.25)
        self.assertAlmostEqual(pooled.terminal_probability((0, 0, 0, 1)), 0.81)
        self.assertAlmostEqual(pooled.terminal_probability((0, 1, 1, 1)), 0.01)
        self.assertAlmostEqual(fsum(map(pooled.sequence_probability, EVENTS)), 1.0)


class ComponentAdapterTests(unittest.TestCase):
    def test_adapters_validate_and_accept_alternate_protocol_implementations(self):
        class Uniform:
            def sequence_probability(self, event):
                return 1 / 16

            def structure_probability(self, structure):
                return 1 / 4

            def terminal_probability(self, event):
                return 1 / 4

        markov = MarkovAdapter.from_model(Uniform())
        pcfg = PCFGAdapter.from_model(Uniform())
        for model in distributions(markov, pcfg, 0.37).values():
            self.assertEqual(model, dict.fromkeys(EVENTS, 1 / 16))

        markov = MarkovAdapter.from_model(BinaryMarkov(SPARSE, order=3, backoff=4))
        pcfg = PCFGAdapter.from_model(BinaryPCFG(SPARSE, pooling=4))
        product = distributions(markov, pcfg, 0.5)["product"]
        for structure, events in GROUPS.items():
            self.assertAlmostEqual(fsum(product[event] for event in events), pcfg.prior[structure])

    def test_rejects_invalid_counts_and_parameters(self):
        for counts in ((0,) * 15, (-1,) + SPARSE[1:], (0.5,) + SPARSE[1:]):
            for model in (BinaryMarkov, BinaryPCFG):
                with self.subTest(counts=counts, model=model), self.assertRaises(ValueError):
                    model(counts)
        for params in ({"order": 5}, {"gamma": 0}, {"backoff": -1}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                BinaryMarkov(SPARSE, **params)
        with self.assertRaises(ValueError):
            BinaryPCFG(SPARSE, pooling=float("inf"))
