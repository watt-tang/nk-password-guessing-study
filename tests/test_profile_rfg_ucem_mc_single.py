import unittest

import numpy as np

from scripts.profile_rfg_ucem_mc_single import _fast_rates
from src.models.rfg_ucem import mc_fusion as M
from src.models.rfg_ucem.lookup import ExpertLookup
from src.models.rfg_ucem.types import FusionParameters, stream_from_records


class _Calibration:
    def q(self, rank):
        return 1.0 / max(1, rank)


class ProfileSingleTests(unittest.TestCase):
    def test_contribution_ess_uses_only_active_score_region(self):
        proposal = M.Proposal("RFGuess", np.asarray([0.9, 0.1]),
                              np.asarray([1.0, 1000.0]), 2, 0.0, 1.0)
        active = M.contribution_ess([proposal], {"RFGuess": 1.0},
                                    np.asarray([0.5, 0.95, 0.0]))
        self.assertAlmostEqual(active[0], 1.0)
        self.assertEqual(active[1], 0.0)
        self.assertGreater(active[2], 1.0)

    def test_vectorized_reweight_matches_original(self):
        streams = {
            "Open-Vocab Markov-PCFG": stream_from_records(
                [("a", None), ("b", None)], "Open-Vocab Markov-PCFG", "rockyou"),
            "LearnedAffix": stream_from_records(
                [("b", None), ("c", None)], "LearnedAffix", "rockyou"),
        }
        calibrations = {name: _Calibration() for name in ("RFGuess", *streams)}
        lookup = ExpertLookup("rockyou", rf_module=None, rf_classifier=None,
                              streams=streams, calibrations=calibrations)
        names = ["RFGuess", *streams]
        params = FusionParameters(proposal_weights={"RFGuess": 0.7,
                             "Open-Vocab Markov-PCFG": 0.15, "LearnedAffix": 0.15})
        proposals = [M.Proposal(name, np.asarray(scores), np.asarray(weights), 3, 0.0, 3.0)
                     for name, scores, weights in (
                        ("RFGuess", [0.6, 0.4, 0.2], [2.0, 3.0, 5.0]),
                        ("Open-Vocab Markov-PCFG", [0.5, 0.1, 0.5], [4.0, 6.0, 8.0]),
                        ("LearnedAffix", [0.3, 0.7, 0.2], [3.0, 1.0, 9.0]),
                     )]
        candidates = ["a", "b", "c", "d"]
        ranks = np.asarray([1.0, 2.0, 3.0, 4.0])
        slow = M._estimate_test_rates(candidates, ranks, lookup, calibrations,
                                      names, params, proposals, 3, 20261106)
        tables = [(p, M._ranked_weight_table(p.scores, p.weights)) for p in proposals]
        fast = _fast_rates(candidates, ranks, lookup, calibrations, names, params, tables)
        np.testing.assert_allclose(slow[1], fast[1], rtol=1e-14, atol=1e-14)
        self.assertEqual(slow[0], fast[0])
        self.assertEqual(slow[2], fast[2])


if __name__ == "__main__":
    unittest.main()
