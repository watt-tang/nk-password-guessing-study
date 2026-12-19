import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.models.rfg_ucem.rfguess_sequence import RFGuessEnumerator, generate_sequence, validate_sequence_file


class FakeRfGuess:
    END_LABEL = 0

    @staticmethod
    def prefix_features(prefix, index):
        return [len(prefix), index]

    @staticmethod
    def char_of(label):
        return chr(96 + label)

    @staticmethod
    def smooth_proba(_classifier, features, _delta):
        # END=.4, a=.3, b=.2, c=.1; deterministic fake backend only for
        # traversal/format tests, never used as a result source.
        return np.tile(np.asarray([0.4, 0.3, 0.2, 0.1]), (len(features), 1))


class GenerateRfGuessSequenceTests(unittest.TestCase):
    def test_batch_traversal_matches_single_step(self):
        one = list(RFGuessEnumerator(FakeRfGuess, object(), branch=3, max_len=3, batch_size=1))[:30]
        many = list(RFGuessEnumerator(FakeRfGuess, object(), branch=3, max_len=3, batch_size=4))[:30]
        self.assertEqual(one, many)
        self.assertEqual(len(one), len(set(one)))

    def test_generation_metadata_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "sequence.txt"
            metadata = root / "sequence.metadata.json"
            result = generate_sequence(
                module=FakeRfGuess,
                classifier=object(),
                model_sha256="test-model",
                config={
                    "source": "fake",
                    "model_path": "fake.joblib",
                    "branch": 3,
                    "max_len": 3,
                    "delta": 0.001,
                    "batch_size": 4,
                    "processes": 1,
                    "max_guesses": 10,
                    "flush_every": 2,
                    "checkpoint_interval_seconds": 3600,
                    "log_interval_seconds": 3600,
                    "seed": 1,
                },
                output_path=output,
                checkpoint_path=root / "checkpoint.pkl",
                metadata_path=metadata,
                resume=False,
            )
            self.assertEqual(result["actual_output_count"], 10)
            self.assertFalse(result["truncated"])
            self.assertEqual(validate_sequence_file(output)["rows"], 10)
            self.assertTrue(metadata.is_file())


if __name__ == "__main__":
    unittest.main()
