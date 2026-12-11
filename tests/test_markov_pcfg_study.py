import unittest
from math import fsum, inf, nan
from unittest.mock import patch

from src.models.markov_pcfg import study
from src.models.markov_pcfg.probability import EVENTS


class CalibrationTests(unittest.TestCase):
    def test_temperature_formula_and_zero_support(self):
        probs = dict(zip(EVENTS, (0.75, 0.25) + (0,) * 14, strict=True))
        half = study.temperature_scale(probs, 0.5)
        double = study.temperature_scale(probs, 2.0)
        self.assertEqual(study.temperature_scale(probs, 1.0), probs)
        self.assertAlmostEqual(half[EVENTS[0]], 0.9)
        self.assertLess(double[EVENTS[0]], probs[EVENTS[0]])
        for scaled in (half, double):
            self.assertAlmostEqual(fsum(scaled.values()), 1.0)
            self.assertTrue(all(scaled[event] == 0 for event in EVENTS[2:]))
        for temperature in (0, -1, inf, nan):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                study.temperature_scale(probs, temperature)

    def test_multiclass_brier_limiting_cases(self):
        counts = (3,) + (0,) * 15
        for probabilities, expected in (
            (dict(zip(EVENTS, (1,) + (0,) * 15, strict=True)), 0),
            (dict(zip(EVENTS, (0, 1) + (0,) * 14, strict=True)), 2),
            (dict.fromkeys(EVENTS, 1 / 16), 15 / 16),
        ):
            self.assertAlmostEqual(study.brier_score(probabilities, counts), expected)


class StudyTests(unittest.TestCase):
    def test_evaluation_is_separate_from_all_model_selection(self):
        original = study.run_study()
        with patch.object(study, "EVALUATION", {"new_evaluation": (0,) * 15 + (1,)}):
            changed = study.run_study()

        self.assertEqual(original["scope"], "synthetic_binary_symbol_study")
        for name, source in original["sources"].items():
            updated = changed["sources"][name]
            self.assertEqual(source["selected"], updated["selected"])
            self.assertEqual(source["validation"], updated["validation"])
            self.assertNotEqual(source["evaluation"], updated["evaluation"])
            selected, validation = source["selected"], source["validation"]
            for component in ("markov", "pcfg"):
                chosen = next(row for row in validation[component] if row["parameters"] == selected[component])
                self.assertEqual(chosen["log_loss"], min(row["log_loss"] for row in validation[component]))
            for score, parameter in (("weight_log_loss", "weight"), ("temperature_log_loss", "temperature")):
                self.assertEqual(validation[score][str(selected[parameter])], min(validation[score].values()))
            self.assertEqual(len(source["evaluation"]), 4)
            self.assertTrue(all(len(split) == 7 for split in source["evaluation"].values()))
