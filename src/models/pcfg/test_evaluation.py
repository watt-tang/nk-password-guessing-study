"""Hand-computed checks for the course's streaming evaluation rules."""
import copy
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("evaluation", ROOT / "src/models/pcfg/evaluate_guesses.py")
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "tmp")
        self.directory = Path(self.temporary.name)
        self.test_dir = self.directory / "test"
        self.test_dir.mkdir()
        self.words = {
            "rockyou": [b"a", b" lead "],
            "000webhost": [b"B", b"tail "],
            "taobao": [b"c", b" spaced "],
            "libero": [b"d", b"z"],
        }
        for name, words in self.words.items():
            (self.test_dir / f"{name}.txt").write_bytes(b"\n".join(words) + b"\n")
        self.targets = evaluation.load_targets(self.test_dir, profile="custom")

    def tearDown(self):
        self.temporary.cleanup()

    def run_stream(self, data, source="rockyou", maximum=10, checkpoints=(1, 2, 4, 8, 10)):
        return evaluation.evaluate_stream(io.BytesIO(data), self.targets, method="fixture", training_source=source, max_guesses=maximum, checkpoints=checkpoints, curve_step=2, progress_every=0)

    def test_duplicates_spaces_invalid_lines_and_eof(self):
        data = b"a\na\n lead \r\nB\n\n\xff\n" + b"x" * 10_000 + b"\ntail "
        result = self.run_stream(data)
        self.assertEqual(result["input"]["guesses_evaluated"], 8)
        self.assertEqual(result["input"]["invalid_guesses"], 3)
        self.assertEqual(result["input"]["stop_reason"], "eof")
        self.assertEqual(result["input"]["prefix_sha256"], hashlib.sha256(data).hexdigest())
        points = {point["guesses"]: point for point in result["checkpoints"]}
        self.assertEqual([s["hits"] for s in points[2]["scenarios"]], [1, 0, 0, 0])
        self.assertEqual([s["hits"] for s in points[8]["scenarios"]], [2, 2, 0, 0])
        self.assertFalse(points[10]["reached"])
        self.assertTrue(all(s["success_rate_pct"] is None for s in points[10]["scenarios"]))
        self.assertEqual(result["curve"][-1]["guesses"], 8)

    def test_exact_budget_never_reads_the_next_guess(self):
        stream = io.BytesIO(b"a\nB\nd\n")
        result = evaluation.evaluate_stream(stream, self.targets, method="fixture", training_source="rockyou", max_guesses=2, checkpoints=(1, 2, 3), curve_step=1, progress_every=0)
        self.assertEqual(stream.tell(), len(b"a\nB\n"))
        self.assertEqual(result["input"]["prefix_sha256"], hashlib.sha256(b"a\nB\n").hexdigest())
        self.assertEqual(result["input"]["stop_reason"], "budget")
        self.assertEqual(result["curve"][-1]["hits"], [1, 1, 0, 0])
        self.assertFalse(result["checkpoints"][-1]["reached"])

    def test_empty_stream_and_trailing_lf_do_not_invent_guesses(self):
        empty = self.run_stream(b"")
        self.assertEqual(empty["input"]["guesses_evaluated"], 0)
        self.assertTrue(all(not p["reached"] for p in empty["checkpoints"]))
        single = self.run_stream(b"a\n")
        self.assertEqual(single["input"]["guesses_evaluated"], 1)
        case_sensitive = self.run_stream(b"b\nlead\ntail\n")
        self.assertEqual(case_sensitive["curve"][-1]["hits"], [0, 0, 0, 0])

    def test_target_validation_and_manifest_mismatch(self):
        (self.test_dir / "libero.txt").write_bytes(b"a\nz\n")
        with self.assertRaises(ValueError):
            evaluation.load_targets(self.test_dir, profile="custom")
        (self.test_dir / "libero.txt").write_bytes(b"d\nd\n")
        with self.assertRaises(ValueError):
            evaluation.load_targets(self.test_dir, profile="custom")
        (self.test_dir / "libero.txt").write_bytes(b"d\nz\n")
        manifest = {"files": {f"test/{name}": {"rows": 2, "sha256": "0" * 64} for name in self.words}}
        manifest_path = self.directory / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            evaluation.load_targets(self.test_dir, profile="custom", manifest_path=manifest_path)
        with self.assertRaises(ValueError):
            evaluation.load_targets(self.test_dir, profile="course", manifest_path=manifest_path)

    def test_eight_scenario_macro_averages_and_incomplete_points(self):
        left = self.run_stream(b"a\nB\nc\nd\n", maximum=8, checkpoints=(2, 4, 8))
        right = self.run_stream(b"B\nB\na\nz\n", source="000webhost", maximum=8, checkpoints=(2, 4, 8))
        summary = evaluation.combine_results(right, left)
        points = {point["guesses"]: point for point in summary["checkpoints"]}
        self.assertEqual([s["scenario_id"] for s in points[2]["scenarios"]], list(range(1, 9)))
        self.assertAlmostEqual(points[2]["averages"]["overall_pct"], 18.75)
        self.assertAlmostEqual(points[2]["averages"]["same_site_pct"], 50)
        self.assertAlmostEqual(points[2]["averages"]["cross_site_pct"], 50 / 6)
        self.assertAlmostEqual(points[4]["averages"]["overall_pct"], 43.75)
        self.assertFalse(points[8]["complete"])
        self.assertIsNone(points[8]["averages"]["overall_pct"])
        self.assertFalse(summary["ranking_ready"])
        self.assertIsNone(summary["ranking_key"])
        self.assertEqual([p["guesses"] for p in summary["average_curve"]], [0, 1, 2, 4])

    def test_refuses_incompatible_results(self):
        left = self.run_stream(b"a\n")
        right = self.run_stream(b"B\n", source="000webhost")
        for field, replacement in (("method", "other"), ("data_fingerprint", "other"), ("training_source", "rockyou"), ("profile", "course"), ("evaluator_sha256", "other")):
            changed = copy.deepcopy(right)
            changed[field] = replacement
            with self.assertRaises(ValueError, msg=field):
                evaluation.combine_results(left, changed)
        changed = copy.deepcopy(right)
        changed["checkpoints"] = changed["checkpoints"][:-1]
        with self.assertRaises(ValueError):
            evaluation.combine_results(left, changed)

    def test_macro_average_is_not_a_pooled_average_for_custom_sizes(self):
        words = {"rockyou": [b"a"], "000webhost": [b"B", b"tail "], "taobao": [b"c", b"t2", b"t3"], "libero": [b"d", b"l2", b"l3", b"l4"]}
        for name, values in words.items():
            (self.test_dir / f"{name}.txt").write_bytes(b"\n".join(values) + b"\n")
        self.targets = evaluation.load_targets(self.test_dir, profile="custom")
        left = self.run_stream(b"a\n", maximum=1, checkpoints=(1,))
        right = self.run_stream(b"B\n", source="000webhost", maximum=1, checkpoints=(1,))
        point = evaluation.combine_results(left, right)["checkpoints"][0]
        self.assertEqual(point["averages"]["overall_pct"], 18.75)
        self.assertEqual(point["averages"]["same_site_pct"], 75)
        self.assertEqual(point["averages"]["cross_site_pct"], 0)

    def test_official_ranking_priority_requires_all_three_budgets(self):
        def fixture(source):
            result = self.run_stream(b"", source=source)
            result["profile"] = "course"
            result["manifest_checked"] = True
            for meta in result["test_sets"].values():
                meta["rows"] = 100_000
            result["data_fingerprint"] = evaluation.fingerprint(result["test_sets"])
            result["input"]["requested_budget"] = 100_000_000
            result["input"]["guesses_evaluated"] = 100_000_000
            result["curve"] = [{"guesses": 0, "hits": [0] * 4, "success_rates_pct": [0.0] * 4, "mean_success_rate_pct": 0.0}]
            result["checkpoints"] = []
            for hits, budget in enumerate(evaluation.CHECKPOINTS, 1):
                values = [hits] * 4
                success = [hits / 1000] * 4
                result["curve"].append({"guesses": budget, "hits": values, "success_rates_pct": success, "mean_success_rate_pct": hits / 1000})
                result["checkpoints"].append({"guesses": budget, "reached": True, "scenarios": evaluation.scenarios(source, values, result["test_sets"]), "mean_success_rate_pct": hits / 1000})
            return result
        left, right = fixture("rockyou"), fixture("000webhost")
        complete = evaluation.combine_results(left, right)
        self.assertTrue(complete["ranking_ready"])
        for actual, expected in zip(complete["ranking_key"], (0.002, 0.001, 0.003)):
            self.assertAlmostEqual(actual, expected)
        right["input"]["guesses_evaluated"] = 10_000_000
        right["curve"].pop()
        right["checkpoints"][-1] = {"guesses": 100_000_000, "reached": False, "scenarios": evaluation.scenarios("000webhost", None, right["test_sets"]), "mean_success_rate_pct": None}
        incomplete = evaluation.combine_results(left, right)
        self.assertFalse(incomplete["ranking_ready"])
        self.assertIsNone(incomplete["ranking_key"])

    def test_writers_escape_svg_and_refuse_overwrite(self):
        left = self.run_stream(b"a\nB\nc\nd\n")
        right = self.run_stream(b"B\n", source="000webhost")
        left["method"] = right["method"] = "fixture <&>"
        output = self.directory / "run"
        evaluation.write_run(left, output)
        ET.parse(output / "curves.svg")
        with self.assertRaises(FileExistsError):
            evaluation.write_run(left, output)
        summary_dir = self.directory / "summary"
        evaluation.write_summary(evaluation.combine_results(left, right), summary_dir)
        ET.parse(summary_dir / "scenarios.svg")
        ET.parse(summary_dir / "averages.svg")
        loaded = json.loads((summary_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(loaded["ranking_ready"])

    def test_cli_file_gzip_and_stdin_agree(self):
        raw = b"a\na\n lead \r\nB\ntail "
        plain = self.directory / "guesses.txt"
        compressed = self.directory / "guesses.txt.gz"
        plain.write_bytes(raw)
        compressed.write_bytes(gzip.compress(raw))
        results = []
        for number, source in enumerate((str(plain), str(compressed), "-")):
            output = self.directory / f"cli{number}"
            command = [sys.executable, str(ROOT / "src/models/pcfg/evaluate_guesses.py"), "evaluate", "--profile", "custom", "--test-dir", str(self.test_dir), "--method", "fixture", "--train-source", "rockyou", "--guesses", source, "--max-guesses", "10", "--checkpoints", "2", "4", "8", "--progress-every", "0", "--output", str(output)]
            completed = subprocess.run(command, input=raw if source == "-" else None, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", errors="replace"))
            results.append(json.loads((output / "result.json").read_text(encoding="utf-8")))
        for result in results:
            self.assertEqual(result["input"]["prefix_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(result["input"]["guesses_evaluated"], 5)
            self.assertEqual(result["checkpoints"], results[0]["checkpoints"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
