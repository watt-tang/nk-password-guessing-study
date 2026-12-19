"""Preflight RFG-UCEM assets without loading models or generating candidates."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve(value: str | None, root: Path) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rfg_ucem/config.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    missing: list[dict] = []
    checked: list[dict] = []
    for source, source_cfg in config["sources"].items():
        proxy = resolve(source_cfg.get("proxy_validation"), ROOT)
        checked.append({"kind": "proxy_validation", "source": source, "path": str(proxy), "exists": bool(proxy and proxy.is_file())})
        if not proxy or not proxy.is_file():
            missing.append({"source": source, "expert": "proxy_validation", "path": str(proxy)})
        for expert in source_cfg.get("experts", []):
            if not expert.get("enabled", True):
                missing.append({"source": source, "expert": expert["name"], "reason": expert.get("missing_reason", "disabled in config; no candidate stream bound")})
                continue
            if expert.get("kind") == "rfguess":
                model = resolve(expert.get("model_path"), ROOT)
                checked.append({"kind": "rfguess_weight", "source": source, "expert": expert["name"], "path": str(model), "exists": bool(model and model.is_file())})
                if not model or not model.is_file():
                    missing.append({"source": source, "expert": expert["name"], "path": str(model)})
                if str(expert.get("code_dir", "")).startswith("git:"):
                    try:
                        revision, relative = str(expert["code_dir"])[4:].split(":", 1)
                        subprocess.run(["git", "cat-file", "-e", f"{revision}:{relative}/rfguess.py"], cwd=ROOT, check=True, capture_output=True)
                    except (subprocess.CalledProcessError, ValueError):
                        missing.append({"source": source, "expert": expert["name"], "reason": "RFGuess code_dir git reference is unavailable", "code_dir": expert.get("code_dir")})
            elif expert.get("kind") == "file":
                path = resolve(expert.get("path"), ROOT)
                checked.append({"kind": "candidate_file", "source": source, "expert": expert["name"], "path": str(path), "exists": bool(path and path.is_file())})
                if not path or not path.is_file():
                    missing.append({"source": source, "expert": expert["name"], "path": str(path)})
            elif expert.get("kind") == "command" and not expert.get("command"):
                missing.append({"source": source, "expert": expert["name"], "reason": "command is empty"})
        for test in ("rockyou", "000webhost", "taobao", "libero"):
            path = ROOT / config.get("data_dir", "data/processed") / "test" / f"{test}_test.txt"
            checked.append({"kind": "test_set", "source": source, "path": str(path), "exists": path.is_file()})
            if not path.is_file():
                missing.append({"source": source, "expert": "evaluator", "path": str(path)})
    report = {"config": str(args.config), "checked": checked, "missing": missing, "ready_for_full_generation": not missing}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
