import tempfile
import unittest
from pathlib import Path

from src.models.rfg_ucem.mc import evaluate_mc
from src.models.rfg_ucem.lookup import ExpertLookup


class RfgUcemMcTests(unittest.TestCase):
    def test_missing_experts_have_explicit_adapters(self):
        class RF:
            def password_logprob(self, clf, value):
                return -1.0

        lookup = ExpertLookup(
            "rockyou", rf_module=RF(), rf_classifier=None,
            missing={"PassLLM": "forward entry not bound", "OMEN4": "source stream missing"},
        )
        result = lookup.query_all("opaque-test-value", ["RFGuess", "PassLLM", "OMEN4"])
        self.assertFalse(result["PassLLM"].available)
        self.assertEqual(result["PassLLM"].status, "missing_expert")
        self.assertIsNone(result["PassLLM"].rank)
        self.assertFalse(result["OMEN4"].candidate_found)
        self.assertEqual(lookup.availability_report()["OMEN4"]["mode"], "missing_expert")

    def test_mc_outputs_are_estimates_and_use_both_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            output = root / "out"
            (data / "test").mkdir(parents=True)
            for name in ("rockyou", "000webhost", "taobao", "libero"):
                (data / "test" / f"{name}_test.txt").write_text("a\nb\nc\n", encoding="utf-8")
            for source in ("rockyou", "000webhost"):
                source_dir = output / source
                source_dir.mkdir(parents=True)
                (source_dir / "rfguess_sequence.txt").write_text("a\nb\na\n", encoding="utf-8")
                (source_dir / "rfg_ucem_sequence.txt").write_text("b\nc\nb\n", encoding="utf-8")
            result = evaluate_mc(data_dir=data, output_dir=output, sample_size=20, seeds=(1, 2, 3))
            self.assertEqual(result["metrics_rows"], 24)
            self.assertIn("method,model", (output / "metrics_mc.csv").read_text(encoding="utf-8-sig"))
            self.assertIn("MC_estimate", (output / "analysis_mc.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
