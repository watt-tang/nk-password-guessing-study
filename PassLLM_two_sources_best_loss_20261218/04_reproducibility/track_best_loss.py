"""Keep hard-linked copies of the three lowest-loss complete checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time


REQUIRED = (
    "trainer_state.json",
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
)


def link_tree(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    destination.mkdir(parents=True)
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)


def checkpoint_loss(path: Path) -> float | None:
    if not all((path / name).is_file() for name in REQUIRED):
        return None
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    step = int(state.get("global_step", -1))
    for item in reversed(state.get("log_history", [])):
        if item.get("step") == step and "loss" in item:
            return float(item["loss"])
    return None


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--keep", type=int, default=3)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    best_root = run_dir / "best_loss"
    selected_root = best_root / "selected"
    replaced_root = best_root / "replaced"
    selected_root.mkdir(parents=True, exist_ok=True)
    replaced_root.mkdir(parents=True, exist_ok=True)
    index_path = best_root / "index.json"
    index = (
        json.loads(index_path.read_text(encoding="utf-8"))
        if index_path.exists()
        else {"keep": args.keep, "items": [], "observed": []}
    )
    observed = {int(value) for value in index.get("observed", [])}

    print(f"Tracking {run_dir}; keeping {args.keep} lowest-loss checkpoints", flush=True)
    while True:
        for checkpoint in sorted(
            run_dir.glob("checkpoint-*"),
            key=lambda path: int(path.name.rsplit("-", 1)[-1]),
        ):
            step = int(checkpoint.name.rsplit("-", 1)[-1])
            if step in observed:
                continue
            loss = checkpoint_loss(checkpoint)
            if loss is None:
                continue
            observed.add(step)
            candidate = {"step": step, "loss": loss, "source": str(checkpoint)}
            combined = index["items"] + [candidate]
            combined.sort(key=lambda item: (item["loss"], item["step"]))
            kept = combined[: args.keep]
            kept_steps = {int(item["step"]) for item in kept}
            if step in kept_steps:
                archive = selected_root / (
                    f"step-{step:05d}_loss-{loss:.6f}"
                )
                link_tree(checkpoint, archive)
                candidate["archive"] = str(archive)
                print(
                    f"KEEP step={step} loss={loss:.6f} archive={archive.name}",
                    flush=True,
                )
            for old in index["items"]:
                if int(old["step"]) not in kept_steps and old.get("archive"):
                    old_path = Path(old["archive"])
                    if old_path.exists():
                        replacement = replaced_root / old_path.name
                        if not replacement.exists():
                            old_path.rename(replacement)
                        print(
                            f"REPLACE step={old['step']} loss={old['loss']:.6f}",
                            flush=True,
                        )
            for item in kept:
                if int(item["step"]) == step:
                    item["archive"] = candidate.get("archive", item.get("archive"))
            index["items"] = kept
            index["observed"] = sorted(observed)
            write_json(index_path, index)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
