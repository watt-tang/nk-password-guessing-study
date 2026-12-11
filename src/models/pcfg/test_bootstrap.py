from pathlib import Path
import tempfile
import unittest

import bootstrap


class BootstrapTests(unittest.TestCase):
    def test_pinned_offline_archive_extracts_only_declared_source(self):
        archive = bootstrap.REPO.parent / ".tools/pcfg_cracker-b04bbdadfe8928fd1287fa73ad1aa46a297ff83a.zip"
        if not archive.exists():
            self.skipTest("Optional already downloaded upstream archive not present")
        temporary_root = bootstrap.HERE / "artifacts/test_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        old = bootstrap.VENDOR
        with tempfile.TemporaryDirectory(dir=temporary_root) as temp:
            try:
                bootstrap.VENDOR = Path(temp) / "vendor"
                bootstrap.sources(archive)
                self.assertTrue((bootstrap.VENDOR / "trainer.py").exists())
                self.assertFalse((bootstrap.VENDOR / "Rules").exists())
                original = bootstrap.VENDOR / "trainer.py"
                original.write_text("modified", encoding="utf-8")
                with self.assertRaises(FileExistsError):
                    bootstrap.sources(archive)
            finally:
                bootstrap.VENDOR = old


if __name__ == "__main__":
    unittest.main()
