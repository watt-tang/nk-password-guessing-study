"""Strict M12 entry: inspect external assets, or run unchanged direct-sample MC path."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "train/rockyou_train.txt": "bd3938b7d9b8845ab6371d14a7a98de02b9d9c0c6fbb21412ee083147a500b18",
    "train/000webhost_train.txt": "b814f35a1a8edd67659796115d96c32748e7338490655009df032c51e9ace161",
    "test/rockyou_test.txt": "a20e735775aaf893e5fb9eec9ae3b360f185103f478e25cbd51b667c94179210",
    "test/000webhost_test.txt": "646011ed2a54f73a33e22cb470cc37317aedec48d01b119abccff006843c4711",
    "test/taobao_test.txt": "eb809c2765ea9e78a2e9064956eafaa259d236aa0199bf0b41b4292d946bf6d0",
    "test/libero_test.txt": "9e46867540830b5c5283e827ac0cfd8bdedb741a6b72b27576c38db13b904c8a",
}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def resolve(config, key):
    return (ROOT / config["external_assets_not_in_git"][key]).resolve()


def check(config):
    problems = []
    for relative, expected in EXPECTED.items():
        path = ROOT / "data/processed" / relative
        if not path.is_file() or sha256(path) != expected:
            problems.append(f"official split missing or changed: {relative}")
    expected_assets = {
        "mistral_base": "config.json",
        "passllm_upstream": "src/search/search.py",
        "passllm_rockyou_final_2930_for_M12": "adapter_model.safetensors",
        "passllm_000webhost_best_loss_2175_for_M12": "adapter_model.safetensors",
        "rfguess_rockyou": None,
        "rfguess_000webhost": None,
        "m12_gate_rockyou": None,
        "m12_gate_000webhost": None,
    }
    for key, child in expected_assets.items():
        path = resolve(config, key)
        if not (path / child if child else path).is_file():
            problems.append(f"external asset missing: {key} -> {path}")
    base = resolve(config, "mistral_base")
    if not (base / "model.safetensors.index.json").is_file():
        problems.append(f"base model shards/index missing: {base}")
    upstream = resolve(config, "passllm_upstream")
    if not (upstream / "src/utils/tokenize.py").is_file():
        problems.append(f"upstream tokenizer missing: {upstream}")
    for key in ("passllm_rockyou_final_2930_for_M12", "passllm_000webhost_best_loss_2175_for_M12"):
        adapter = resolve(config, key)
        if not (adapter / "adapter_config.json").is_file():
            problems.append(f"adapter config missing: {key}")
        weights = adapter / "adapter_model.safetensors"
        if weights.is_file() and sha256(weights) != config["expected_adapter_sha256"][key]:
            problems.append(f"adapter SHA-256 mismatch: {key}")
    scripts = ROOT / "fusion_m12/04_scripts"
    for name in ("generate_gated_fusion_actual100k.py", "evaluate_gated_fusion_direct_mc.py",
                 "e_value_guard.py", "fusion_paths.py", "gate_model.py"):
        if not (scripts / name).is_file():
            problems.append(f"M12 code missing: {name}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/final_m12.json")
    parser.add_argument("--check", action="store_true", help="check paths and official file hashes only; no model load")
    parser.add_argument("--source", choices=("rockyou", "000webhost"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    problems = check(config)
    if problems:
        print("Configuration check incomplete:")
        for problem in problems:
            print("-", problem)
        return 2
    print("Configuration check passed: official splits and external asset paths.")
    if args.check:
        return 0
    if args.source is None:
        parser.error("--source is required unless --check is used")
    source = args.source
    scripts = ROOT / "fusion_m12/04_scripts"
    output_dir = (ROOT / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f"strict_m12_{source}"
    env = os.environ.copy()
    env.update({
        "PASSLLM_BASE_MODEL": str(resolve(config, "mistral_base")),
        "PASSLLM_UPSTREAM": str(resolve(config, "passllm_upstream")),
        "PASSLLM_TEST_ROOT": str(ROOT / "data/processed/test"),
        "PASSLLM_ROCKYOU_ADAPTER": str(resolve(config, "passllm_rockyou_final_2930_for_M12")),
        "PASSLLM_000WEBHOST_ADAPTER": str(resolve(config, "passllm_000webhost_best_loss_2175_for_M12")),
        "RFGUESS_ROCKYOU_MODEL": str(resolve(config, "rfguess_rockyou")),
        "RFGUESS_000WEBHOST_MODEL": str(resolve(config, "rfguess_000webhost")),
        "M12_GATE_ROOT": str(resolve(config, "m12_gate_rockyou").parent),
    })
    gate = resolve(config, f"m12_gate_{source}")
    subprocess.run([sys.executable, str(scripts / "generate_gated_fusion_actual100k.py"),
                    "--source", source, "--sample-size", str(config["m12_sample_size"]),
                    "--seed", str(config["m12_sample_seeds"][source]), "--gate-model", str(gate),
                    "--output-prefix", str(prefix)], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, str(scripts / "evaluate_gated_fusion_direct_mc.py"),
                    "--source", source, "--gate-model", str(gate),
                    "--sample-stream", str(prefix.with_suffix(".jsonl.gz")),
                    "--output", str(output_dir / f"strict_m12_{source}_direct_mc8.json")],
                   cwd=ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
