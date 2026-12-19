import tempfile
import unittest
from pathlib import Path

from src.models.rfg_ucem.calibration import calibrate_rank_density
from src.models.rfg_ucem.fusion import score_candidate
from src.models.rfg_ucem.merge import full_pool_merge, streaming_merge
from src.models.rfg_ucem.types import FusionParameters, stream_from_records


class RfgUcemTests(unittest.TestCase):
    def setUp(self):
        self.rf = stream_from_records(((x, None) for x in ("a", "b", "c", "d")), "RFGuess", "s")
        self.alt = stream_from_records(((x, None) for x in ("c", "d", "e", "a")), "Alt", "s")
        self.streams = {"RFGuess": self.rf, "Alt": self.alt}
        proxy = {"a", "c", "e"}
        self.cal = {name: calibrate_rank_density(stream, proxy, bins=4, min_bucket_size=1) for name, stream in self.streams.items()}
        self.params = FusionParameters(complement_weights={"Alt": 1.0})

    def test_calibration_is_monotone(self):
        values = self.cal["RFGuess"].values
        self.assertEqual(list(values), sorted(values, reverse=True))

    def test_calibration_preserves_model_rank_universe(self):
        calibration = calibrate_rank_density(self.rf, {"a"}, bins=4, min_bucket_size=1, rank_universe_size=100)
        self.assertGreaterEqual(calibration.edges[-1], 100)

    def test_constraints_and_score(self):
        self.assertGreaterEqual(score_candidate("a", self.streams, self.cal, self.params), 0.0)
        with self.assertRaises(ValueError):
            FusionParameters(w_rf=0.4).validate()

    def test_global_dedup(self):
        result = full_pool_merge(self.streams, self.cal, self.params, 5)
        self.assertEqual(len(result.sequence), len(set(result.sequence)))
        self.assertEqual(set(result.sequence), {"a", "b", "c", "d", "e"})

    def test_streaming_counts_duplicates(self):
        result = streaming_merge(self.streams, self.cal, self.params, 5)
        self.assertEqual(len(result.sequence), 5)
        self.assertGreaterEqual(result.candidates_checked, len(result.sequence))


if __name__ == "__main__":
    unittest.main()
