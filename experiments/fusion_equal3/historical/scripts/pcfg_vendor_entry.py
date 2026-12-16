"""Run the pinned upstream CLI with local imports and exact UTF-8/LF output."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/pcfg_cracker"

if len(sys.argv) < 2 or sys.argv[1] not in ("trainer", "guesser", "tests"):
    raise SystemExit("Usage: pcfg_vendor_entry.py trainer|guesser|tests [upstream arguments]")
mode = sys.argv[1]
sys.path.insert(0, str(VENDOR))
sys.stdout.reconfigure(encoding="utf-8", newline="\n")
sys.stderr.reconfigure(encoding="utf-8", newline="\n")
if mode == "guesser":
    # Upstream prints one banner newline to stdout. Route the entire banner
    # to stderr before generation rather than filtering any candidate lines.
    import contextlib
    from lib_guesser import banner_info
    original_banner = banner_info.print_banner
    def banner_to_stderr():
        with contextlib.redirect_stdout(sys.stderr):
            original_banner()
    banner_info.print_banner = banner_to_stderr
if mode == "tests":
    import importlib.util
    import unittest
    if importlib.util.find_spec("chardet") is None:
        from lib_trainer.unit_tests.test_trainer_file_input import Test_File_Input_Checks
        for name in ("test_detect_file_encoding_ascii", "test_detect_file_encoding_utf16"):
            method = getattr(Test_File_Input_Checks, name)
            setattr(Test_File_Input_Checks, name, unittest.skip("Optional chardet is absent; course training explicitly uses UTF-8")(method))
    suite = unittest.defaultTestLoader.discover(str(VENDOR / "lib_trainer/unit_tests"), top_level_dir=str(VENDOR))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    raise SystemExit(not result.wasSuccessful())
filename = "trainer.py" if mode == "trainer" else "pcfg_guesser.py"
sys.argv = [str(VENDOR / filename), *sys.argv[2:]]
runpy.run_path(str(VENDOR / filename), run_name="__main__")
