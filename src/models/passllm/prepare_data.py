"""Validate the existing official course split; never resample or rewrite it.

The historical PassLLM train-file hashes match these official files byte for byte.
"""
from pathlib import Path
import hashlib

REPO = Path(__file__).resolve().parents[3]
EXPECTED = {
    "train/rockyou_train.txt": "bd3938b7d9b8845ab6371d14a7a98de02b9d9c0c6fbb21412ee083147a500b18",
    "train/000webhost_train.txt": "b814f35a1a8edd67659796115d96c32748e7338490655009df032c51e9ace161",
    "test/rockyou_test.txt": "a20e735775aaf893e5fb9eec9ae3b360f185103f478e25cbd51b667c94179210",
    "test/000webhost_test.txt": "646011ed2a54f73a33e22cb470cc37317aedec48d01b119abccff006843c4711",
    "test/taobao_test.txt": "eb809c2765ea9e78a2e9064956eafaa259d236aa0199bf0b41b4292d946bf6d0",
    "test/libero_test.txt": "9e46867540830b5c5283e827ac0cfd8bdedb741a6b72b27576c38db13b904c8a",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify():
    root = REPO / "data" / "processed"
    for relative, expected in EXPECTED.items():
        path = root / relative
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"Official split missing or hash mismatch: {relative}")
    return root
