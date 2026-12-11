import math
import unittest

from src.models.markov_pcfg.real_model import (
    build_component_logs,
    build_ngram_counts,
    build_stats,
    fuse_component_logs,
    parse_password,
)


class RealPasswordModelTests(unittest.TestCase):
    def test_password_is_split_into_maximal_character_class_runs(self):
        keys, segments = parse_password(" abc123!!x")
        self.assertEqual(
            keys,
            ((3, 1), (0, 3), (2, 3), (3, 2), (0, 1)),
        )
        self.assertEqual(segments, (" ", "abc", "123", "!!", "x"))

    def test_component_and_fused_terminal_distributions_are_normalized(self):
        records = [
            "abc123",
            "abc124",
            "abc125",
            "def123",
            "def124",
            "ABC123",
            "ABC124",
            "123abc",
            "123def",
            "abc!!",
        ]
        stats = build_stats(records)
        counts, totals = build_ngram_counts(stats["segment_counts"])
        components = build_component_logs(stats, 3, counts, totals)
        fused = fuse_component_logs(components, 0.4)

        for key, component in components.items():
            self.assertAlmostEqual(
                math.fsum(math.exp(value) for value in component["pcfg"].values()),
                1.0,
                places=12,
            )
            self.assertAlmostEqual(
                math.fsum(math.exp(value) for value in component["markov"].values()),
                1.0,
                places=12,
            )
            self.assertAlmostEqual(
                math.fsum(math.exp(value) for value in fused[key].values()),
                1.0,
                places=12,
            )

    def test_markov_beam_adds_unseen_terminals_without_breaking_normalization(self):
        records = [
            "abc123",
            "abc124",
            "abc125",
            "def123",
            "def124",
            "ABC123",
            "ABC124",
            "123abc",
            "123def",
            "abc!!",
        ]
        stats = build_stats(records)
        counts, totals = build_ngram_counts(stats["segment_counts"])
        components = build_component_logs(
            stats, 2, counts, totals, beam_width=8
        )
        for key, component in components.items():
            self.assertGreaterEqual(
                len(component["markov"]), len(stats["segment_counts"][key])
            )
            self.assertAlmostEqual(
                math.fsum(math.exp(value) for value in component["markov"].values()),
                1.0,
                places=12,
            )

    def test_invalid_passwords_are_rejected(self):
        for password in ("", "a" * 33, "abc\n", "密码"):
            with self.subTest(password=password):
                with self.assertRaises(ValueError):
                    parse_password(password)


if __name__ == "__main__":
    unittest.main()
