"""Fetch pinned source or train a clean baseline; all artifacts stay local."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
VENDOR = HERE / "vendor/pcfg_cracker"
ART = HERE / "artifacts"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources(archive=None):
    meta = json.loads((HERE / "upstream.json").read_text(encoding="utf-8"))
    VENDOR.mkdir(parents=True, exist_ok=True)
    if all((VENDOR / name).is_file() and digest(VENDOR / name) == expected for name, expected in meta["files"].items()):
        print("Pinned upstream source already verified")
    else:
        archive = Path(archive) if archive else ART / "upstream.zip"
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(meta["archive_url"], timeout=120) as incoming, archive.open("wb") as out:
                shutil.copyfileobj(incoming, out)
        if digest(archive) != meta["archive_sha256"]:
            raise ValueError("Pinned archive checksum mismatch")
        with zipfile.ZipFile(archive) as package:
            for name, expected in meta["files"].items():
                target = VENDOR / name
                assert target.resolve().is_relative_to(VENDOR.resolve())
                content = package.read(f"pcfg_cracker-{meta['commit']}/{name}")
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError("Upstream source checksum mismatch")
                if target.exists() and digest(target) != expected:
                    raise FileExistsError(f"Modified vendor source will not be overwritten: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
    (VENDOR / "upstream_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def baseline(source):
    sources()
    sys.path.insert(0, str(HERE))
    import model
    team = json.loads((REPO / "reports/dataset_manifest.json").read_text(encoding="utf-8"))
    if digest(model.training_path(source)) != team["outputs"][f"data/processed/train/{source}_train.txt"]["sha256"]:
        raise ValueError("Baseline training data hash mismatch")
    if model.rules_path(source).exists():
        raise FileExistsError("Existing baseline rules will not be overwritten")
    logs = ART / "baseline"
    logs.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    env = os.environ.copy(); env.update(PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    command = [sys.executable, str(HERE / "cli.py"), "upstream-trainer", "--training", str(model.training_path(source)), "--rule", model.rules_path(source).name, "--encoding", "utf-8", "--coverage", "1.0"]
    with (logs / f"{source}_trainer.log").open("wb") as log:
        subprocess.run(command, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    files = {p.relative_to(model.rules_path(source)).as_posix(): digest(p) for p in sorted(model.rules_path(source).rglob("*")) if p.is_file()}
    model.save_json(logs / f"{source}_original_training.json", {"source": source, "training_sha256": digest(model.training_path(source)), "rule_file_sha256": files, "elapsed_seconds": time.perf_counter() - start, "configuration": {"coverage": 1.0, "encoding": "utf-8"}, "command": command})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sources", "train-baseline"))
    parser.add_argument("--source", choices=("rockyou", "000webhost"))
    parser.add_argument("--archive")
    args = parser.parse_args()
    if args.action == "sources":
        sources(args.archive)
    else:
        if not args.source:
            parser.error("train-baseline requires --source")
        baseline(args.source)
