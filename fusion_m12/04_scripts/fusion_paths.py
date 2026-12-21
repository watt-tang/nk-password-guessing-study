"""Path bindings only; M12 sampling, scoring and gate logic stays unchanged."""
from __future__ import annotations

import os
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_ROOT.parent


def _path(name, default):
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


PASS_ROOT = _path("PASSLLM_ROOT", PROJECT_ROOT / "src/models/passllm")
RF_ROOT = _path("RFGUESS_ROOT", PROJECT_ROOT / "src/models/rfguess")
BASE = _path("PASSLLM_BASE_MODEL", PROJECT_ROOT / "external_assets/mistral-7b-v0.1")
UPSTREAM = _path("PASSLLM_UPSTREAM", PROJECT_ROOT / "external_assets/passllm_upstream")
TEST_ROOT = _path("PASSLLM_TEST_ROOT", PROJECT_ROOT / "data/processed/test")
DEV_ROOT = _path("PASSLLM_DEV_ROOT", PROJECT_ROOT / "external_assets/m12/dev")
DATA_ROOT = _path("PASSLLM_DATA_ROOT", PROJECT_ROOT / "external_assets/m12/data")
ADAPTERS = {
    source: _path(f"PASSLLM_{source.upper()}_ADAPTER", PROJECT_ROOT / "external_assets/passllm" / source)
    for source in ("rockyou", "000webhost")
}
RUNS = _path("FUSION_RUNS_DIR", PACKAGE_ROOT / "04_scripts/runs")
GATE_ROOT = _path("M12_GATE_ROOT", PROJECT_ROOT / "external_assets/m12/gates")
RF_COMPAT_LIBS = os.environ.get("RF_COMPAT_LIBS", "").strip()


def test_path(source):
    return TEST_ROOT / f"{source}_test.txt"


def rf_model_path(source):
    return _path(f"RFGUESS_{source.upper()}_MODEL", PROJECT_ROOT / f"rfguess_{source}.joblib")


def gate_path(source):
    return GATE_ROOT / f"official_gate_{source}_mlp16x8_tanh.pt"


def configure_rfguess_imports():
    candidates = [RF_ROOT]
    if RF_COMPAT_LIBS:
        candidates.extend(Path(p).resolve() for p in RF_COMPAT_LIBS.split(os.pathsep) if p.strip())
    for path in reversed(candidates):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def portable_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name
