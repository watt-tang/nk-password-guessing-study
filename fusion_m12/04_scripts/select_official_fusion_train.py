"""Select a strict-compliant gate training subset from an official 1M train file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import hashlib
from fusion_paths import DATA_ROOT, PROJECT_ROOT


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("rockyou", "000webhost"), required=True)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    source_path = PROJECT_ROOT / "data/processed/train" / f"{args.source}_train.txt"
    output_dir = DATA_ROOT / "fusion_official_train"
    expected = {"rockyou": "bd3938b7d9b8845ab6371d14a7a98de02b9d9c0c6fbb21412ee083147a500b18", "000webhost": "b814f35a1a8edd67659796115d96c32748e7338490655009df032c51e9ace161"}
    if sha256(source_path) != expected[args.source]:
        raise RuntimeError("Official source hash mismatch")
    output_path = output_dir / f"{args.source}_100k.txt"
    manifest_path = output_dir / f"{args.source}_100k_manifest.json"
    if output_path.exists() or manifest_path.exists():
        raise RuntimeError("Official fusion subset already exists")
    rows = source_path.read_text(encoding="ascii").splitlines()
    if len(rows) != 1_000_000:
        raise RuntimeError("Official train file must contain 1,000,000 records")
    if not 0 < args.count <= len(rows):
        raise ValueError("Invalid selection count")
    rng = np.random.RandomState(args.seed)
    indices = np.sort(rng.choice(len(rows), args.count, replace=False))
    selected = [rows[int(index)] for index in indices]
    output_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="ascii", newline="\n") as handle:
        for password in selected:
            handle.write(password + "\n")
    manifest = {
        "source": args.source,
        "source_file": str(source_path),
        "source_sha256": sha256(source_path),
        "source_records": len(rows),
        "selected_records": len(selected),
        "sampling": "NumPy RandomState.choice without replacement, indices sorted",
        "seed": args.seed,
        "selected_sha256": sha256(output_path),
        "strictly_from_official_million_train_file": True,
    }
    write_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
