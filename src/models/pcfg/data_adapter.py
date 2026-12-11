"""Adapt team paths to the unchanged, hash-pinned course evaluator."""
from pathlib import Path
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model
import evaluate_guesses as evaluation


def load_targets():
    manifest = json.loads((model.REPO / "reports/dataset_manifest.json").read_text(encoding="utf-8"))
    view = model.ARTIFACTS / "evaluation_view"
    files = {}
    for site in evaluation.SITES:
        source = model.REPO / "data/processed/test" / f"{site}_test.txt"
        expected = manifest["outputs"][f"data/processed/test/{site}_test.txt"]
        if model.sha256(source) != expected["sha256"]:
            raise ValueError("Team target hash mismatch")
        target = view / "test" / f"{site}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if model.sha256(target) != expected["sha256"]:
                raise ValueError("Existing private evaluator view differs")
        else:
            shutil.copyfile(source, target)
        files[f"test/{site}"] = {"rows": expected["records"], "sha256": expected["sha256"]}
    model.save_json(view / "manifest.json", {"files": files})
    return evaluation.load_targets(view / "test")
