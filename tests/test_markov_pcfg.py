import unittest
from math import fsum, inf, nan
from unittest.mock import patch

from src.models.markov_pcfg import fixture
from src.models.markov_pcfg.probability import (
    EVENTS,
    GROUPS,
    MarkovAdapter,
    PCFGAdapter,
    distributions,
    log_linear,
)


class HybridProbabilityTests(unittest.TestCase):
    def test_all_models_are_normalized(self):
        for source, counts in fixture.TRAIN.items():
            markov, pcfg = fixture.fit_local_baselines(counts)
            for weight in fixture.WEIGHTS:
                for model, probabilities in distributions(markov, pcfg, weight).items():
                    with self.subTest(source=source, weight=weight, model=model):
                        self.assertEqual(probabilities.keys(), set(EVENTS))
                        self.assertTrue(all(value >= 0 for value in probabilities.values()))
                        self.assertAlmostEqual(fsum(probabilities.values()), 1.0, places=12)

    def test_product_and_ablations_use_expected_factors(self):
        markov, pcfg = fixture.fit_local_baselines(fixture.TRAIN["synthetic_a"])
        models = distributions(markov, pcfg, 0.6)
        for structure, group in GROUPS.items():
            self.assertAlmostEqual(fsum(markov.conditional[event] for event in group), 1.0)
            self.assertAlmostEqual(fsum(models["product"][event] for event in group), pcfg.prior[structure])
            for event in group:
                self.assertAlmostEqual(models["without_pcfg"][event], markov.conditional[event] / len(GROUPS))
                self.assertAlmostEqual(models["without_markov"][event], pcfg.prior[structure] / len(group))
                self.assertAlmostEqual(models["local_pcfg"][event], pcfg.prior[structure] * pcfg.terminals[event])
        self.assertEqual(models["local_markov"], markov.marginal)
        self.assertNotEqual(models["local_markov"], models["without_pcfg"])
        self.assertNotEqual(models["local_pcfg"], models["without_markov"])

    def test_equal_weight_is_normalized_square_root_of_product(self):
        markov, pcfg = fixture.fit_local_baselines(fixture.TRAIN["synthetic_b"])
        models = distributions(markov, pcfg, 0.5)
        square_roots = {event: value**0.5 for event, value in models["product"].items()}
        normalizer = fsum(square_roots.values())
        for event in EVENTS:
            self.assertAlmostEqual(models["log_linear"][event], square_roots[event] / normalizer, places=12)

    def test_zero_mass_and_weight_endpoints(self):
        zero_structure = (0, 0)
        zero_event = (0, 0, 0, 1)
        markov = MarkovAdapter({event: 0 if event == zero_event else 1 / 15 for event in EVENTS})
        pcfg = PCFGAdapter(
            {structure: 0 if structure == zero_structure else 1 / 3 for structure in GROUPS},
            dict.fromkeys(EVENTS, 1 / 4),
        )
        interior = log_linear(pcfg, markov, 0.6)
        self.assertEqual(interior[zero_event], 0)
        self.assertTrue(all(interior[event] == 0 for event in GROUPS[zero_structure]))
        self.assertGreater(log_linear(pcfg, markov, 0)[GROUPS[zero_structure][0]], 0)
        self.assertGreater(log_linear(pcfg, markov, 1)[zero_event], 0)

    def test_adapters_and_fusion_reject_invalid_inputs(self):
        markov, pcfg = fixture.fit_local_baselines(fixture.TRAIN["synthetic_a"])
        with self.assertRaises(ValueError):
            MarkovAdapter(dict.fromkeys(EVENTS[:-1], 1 / 15))
        outside_group = set(EVENTS) - set(GROUPS[(0, 0)])
        with self.assertRaises(ValueError):
            MarkovAdapter({event: 1 / 12 if event in outside_group else 0 for event in EVENTS})
        for bad_value in (-1, inf, nan):
            with self.subTest(bad_value=bad_value), self.assertRaises(ValueError):
                MarkovAdapter(dict.fromkeys(EVENTS, bad_value))
        with self.assertRaises(ValueError):
            PCFGAdapter(pcfg.prior, dict.fromkeys(EVENTS, 1 / 16))
        for bad_weight in (-0.01, 1.01, nan):
            with self.subTest(bad_weight=bad_weight), self.assertRaises(ValueError):
                log_linear(pcfg, markov, bad_weight)

    def test_weight_selection_uses_only_validation_counts(self):
        original = fixture.run_fixture()["sources"]
        with patch.object(fixture, "EVALUATION", {"replacement": (1,) * len(EVENTS)}):
            changed = fixture.run_fixture()["sources"]
        for source, records in original.items():
            self.assertEqual(records["selected_weight"], changed[source]["selected_weight"])
            self.assertEqual(records["validation_loss_by_weight"], changed[source]["validation_loss_by_weight"])
            self.assertNotEqual(records["evaluation_log_loss"], changed[source]["evaluation_log_loss"])
        self.assertEqual(original["synthetic_a"]["selected_weight"], 0.0)
        self.assertEqual(original["synthetic_b"]["selected_weight"], 0.6)


if __name__ == "__main__":
    unittest.main()
