"""Check the user-supplied model/project dependencies before fusion inference."""

from __future__ import annotations

from pathlib import Path
import sys

from fusion_paths import (
    rf_model_path,
    test_path,
    ADAPTERS,
    BASE,
    gate_path,
    RF_ROOT,
    RUNS,
    UPSTREAM,
)


def require(label: str, path: Path, missing: list[str]) -> None:
    if not path.exists():
        missing.append(f"{label}: missing ({path.name})")


def main() -> int:
    missing: list[str] = []
    require("PassLLM base model", BASE / "config.json", missing)
    require("PassLLM upstream code", UPSTREAM / "src" / "search" / "search.py", missing)
    for source, adapter in ADAPTERS.items():
        require(f"{source} PassLLM LoRA", adapter / "adapter_config.json", missing)
        require(
            f"{source} PassLLM adapter weights",
            adapter / "adapter_model.safetensors",
            missing,
        )
        require(
            f"{source} RFGuess joblib",
            rf_model_path(source),
            missing,
        )
    require("RFGuess module", RF_ROOT / "rfguess.py", missing)
    for source in ("rockyou", "000webhost", "taobao", "libero"):
        require(f"{source} official test", test_path(source), missing)
    for source in ("rockyou", "000webhost"):
        require(
            f"{source} gate feature configuration",
            RUNS / f"gated_fusion_{source}.json",
            missing,
        )
        require(
            f"{source} strict MLP gate",
            gate_path(source),
            missing,
        )
    if missing:
        print("Environment check failed:")
        for item in missing:
            print(f"- {item}")
        return 1
    print("Environment check passed: model, data and auxiliary paths are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
