import io
import time
import unittest

from src.models.rfg_ucem.progress import NullProgressReporter, ProgressReporter


class ProgressTests(unittest.TestCase):
    def test_stage_heartbeat_and_completion(self):
        output = io.StringIO()
        reporter = ProgressReporter(interval_seconds=0.01, stream=output)
        with reporter.stage("synthetic stage"):
            time.sleep(0.035)
        text = output.getvalue()
        self.assertIn("START synthetic stage", text)
        self.assertIn("RUNNING synthetic stage elapsed=", text)
        self.assertIn("DONE synthetic stage elapsed=", text)
        self.assertNotIn("candidate=", text)

    def test_failure_is_visible_and_propagated(self):
        output = io.StringIO()
        reporter = ProgressReporter(interval_seconds=1.0, stream=output)
        with self.assertRaisesRegex(RuntimeError, "sample failure"):
            with reporter.stage("synthetic stage"):
                raise RuntimeError("sample failure")
        self.assertIn("FAILED synthetic stage elapsed=", output.getvalue())

    def test_no_progress_is_silent(self):
        silent = NullProgressReporter()
        silent.message("ignored")
        with silent.stage("ignored"):
            pass


if __name__ == "__main__":
    unittest.main()
