import subprocess
import types
import unittest

import numpy as np

from src.models.rfg_ucem.rfguess_proposal import (
    RFGuessProposalModule, score_sampled_candidates,
)


def branch_module():
    source = subprocess.check_output(
        ["git", "show", "origin/zhanglutong:src/models/rfguess/rfguess.py"],
        text=True, encoding="utf-8")
    module = types.ModuleType("rfguess_synthetic_audit")
    exec(source, module.__dict__)
    return module


class FakeClassifier:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, features):
        stop = np.where(features[:, -2] == 0, 0.35, 0.85)
        return np.column_stack((stop, 1.0 - stop))


class RFGuessProposalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = branch_module()
        cls.classifier = FakeClassifier()

    def test_branch_return_is_not_candidate_aligned_probability(self):
        candidates, raw = self.module.sample_batch(
            self.classifier, 64, rng_seed=20261106)
        complete = score_sampled_candidates(self.module, self.classifier,
                                            candidates, chunk_size=16)
        end_features = np.asarray([
            self.module.prefix_features(candidate, len(candidate))
            for candidate in candidates], dtype=np.int8)
        end_logps = np.log(self.module.smooth_proba(
            self.classifier, end_features)[:, self.module.END_LABEL])
        character_only = complete - end_logps
        self.assertGreater(np.count_nonzero(~np.isclose(raw, character_only)), 0)
        self.assertGreater(np.count_nonzero(~np.isclose(raw, complete)), 0)

    def test_adapter_recomputes_aligned_and_forced_length_density(self):
        adapter = RFGuessProposalModule(self.module, max_len=2, chunk_size=8)
        candidates, aligned = adapter.sample_batch(
            self.classifier, 64, rng_seed=20261106)
        self.assertEqual(len(candidates), len(aligned))
        for candidate, logp in zip(candidates, aligned):
            if len(candidate) < 2:
                expected = self.module.password_logprob(
                    self.classifier, candidate)
            else:
                features = np.asarray([
                    self.module.prefix_features(candidate, 2)], dtype=np.int8)
                stop = self.module.smooth_proba(
                    self.classifier, features)[0, self.module.END_LABEL]
                expected = self.module.password_logprob(
                    self.classifier, candidate) - np.log(stop)
            self.assertAlmostEqual(float(logp), float(expected), places=12)


if __name__ == "__main__":
    unittest.main()
