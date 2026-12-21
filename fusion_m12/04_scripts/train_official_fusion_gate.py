"""Train compliant fusion gates using only records selected from the official 1M train set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from gate_model import FEATURES, Gate
from fusion_paths import (
    rf_model_path,
    test_path,
    ADAPTERS,
    DATA_ROOT,
    RF_ROOT,
    RUNS,
    configure_rfguess_imports,
    portable_path,
)
from gate_feature_collection import collect_rows_grouped
from evaluate_7b_top3 import load_model

configure_rfguess_imports()
import rfguess as R


CONFIGS = {
    "linear": {
        "name": "linear",
        "hidden": None,
        "activation": "none",
        "lr": 0.03,
        "weight_decay": 1e-4,
        "epochs": 60,
    },
    "mlp16x8_tanh": {
        "name": "mlp16x8_tanh",
        "hidden": [16, 8],
        "activation": "tanh",
        "lr": 0.003,
        "weight_decay": 1e-3,
        "epochs": 60,
    },
}


def fit_full(
    x,
    pl,
    pr,
    config,
    checkpoint_dir,
    source,
    manifest,
    seed=20261106,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    xt = torch.from_numpy(((x - mean) / std).astype(np.float32))
    plt = torch.from_numpy(np.clip(pl, 1e-12, 1.0))
    prt = torch.from_numpy(np.clip(pr, 1e-12, 1.0))
    model = Gate(config["hidden"], config["activation"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    rng = torch.Generator().manual_seed(seed)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    index_path = checkpoint_dir / "best3_index.json"
    top3 = []
    started = time.time()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = torch.randperm(len(xt), generator=rng)
        total = 0.0
        for start in range(0, len(xt), 8192):
            idx = order[start : start + 8192]
            g = model(xt[idx])
            mixed = g * plt[idx] + (1 - g) * prt[idx]
            loss = -torch.log(mixed.clamp_min(1e-30)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(idx)
        epoch_loss = total / len(xt)
        payload = {
            "state_dict": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            },
            "feature_mean": mean.astype(np.float32),
            "feature_std": std.astype(np.float32),
            "config": config,
            "feature_order": FEATURES,
            "source": source,
            "epoch": epoch,
            "training_loss": epoch_loss,
            "gate_training_records_source": manifest["source_file"],
            "gate_training_manifest": manifest,
        }
        checkpoint_path = checkpoint_dir / f"epoch-{epoch:03d}_loss-{epoch_loss:.6f}.pt"
        torch.save(payload, checkpoint_path)
        top3.append(
            {
                "epoch": epoch,
                "training_loss": epoch_loss,
                "path": portable_path(checkpoint_path),
            }
        )
        top3.sort(key=lambda item: (item["training_loss"], item["epoch"]))
        top3 = top3[:3]
        index_path.write_text(
            json.dumps(
                {
                    "source": source,
                    "gate_config": config["name"],
                    "selection_metric": "lowest mean row-level next-token NLL on official gate training data",
                    "top3": top3,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if epoch in (1, 20, 40, config["epochs"]) or epoch in {x["epoch"] for x in top3}:
            print(
                config["name"],
                "epoch",
                epoch,
                "row_nll",
                epoch_loss,
                "best3",
                [(item["epoch"], item["training_loss"]) for item in top3],
                flush=True,
            )
    return (
        model,
        mean.astype(np.float32),
        std.astype(np.float32),
        time.time() - started,
        top3,
        portable_path(index_path),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("rockyou", "000webhost"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(12)
    selected_path = DATA_ROOT / f"fusion_official_train/{args.source}_100k.txt"
    manifest_path = (
        DATA_ROOT / f"fusion_official_train/{args.source}_100k_manifest.json"
    )
    if not selected_path.is_file() or not manifest_path.is_file():
        raise RuntimeError("Run select_official_fusion_train.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("strictly_from_official_million_train_file"):
        raise RuntimeError("Selection manifest does not certify official-only training")
    passwords = selected_path.read_text(encoding="ascii").splitlines()
    if len(passwords) != 100_000:
        raise RuntimeError("Expected 100,000 selected official training records")
    model_llm, tokenizer = load_model(
        {"step": "official-gate", "loss": None, "path": ADAPTERS[args.source]}
    )
    clf, meta_rf = R.load_model(rf_model_path(args.source))
    # Keep RF thread usage bounded: the full model has n_jobs=30, but repeated
    # inference in this long-running collector previously exhausted thread memory.
    clf.n_jobs = 4
    feature_path = RUNS / f"official_gate_{args.source}_features.npz"
    if feature_path.exists():
        partial = np.load(feature_path)
        x = partial["x"]
        pl = partial["pl"]
        pr = partial["pr"]
        ids = partial["ids"]
        processed = int(len(ids))
        print(
            f"resume features: processed_passwords={processed}/{len(passwords)}",
            flush=True,
        )
    else:
        x = np.empty((0, len(FEATURES)), dtype=np.float32)
        pl = np.empty((0,), dtype=np.float32)
        pr = np.empty((0,), dtype=np.float32)
        ids = np.empty((0,), dtype=np.int64)
        processed = 0
    chunk_size = 5_000
    while processed < len(passwords):
        end = min(processed + chunk_size, len(passwords))
        cx, _, cpl, cpr, cids = collect_rows_grouped(
            model_llm,
            tokenizer,
            clf,
            passwords[processed:end],
            batch_size=64,
        )
        x = np.concatenate([x, cx], axis=0)
        pl = np.concatenate([pl, cpl])
        pr = np.concatenate([pr, cpr])
        ids = np.concatenate([ids, cids.astype(np.int64) + processed])
        processed = end
        temp_path = feature_path.with_suffix(f".tmp.{processed}.npz")
        np.savez_compressed(temp_path, x=x, pl=pl, pr=pr, ids=ids)
        temp_path.replace(feature_path)
        print(
            f"feature checkpoint: passwords={processed}/{len(passwords)} "
            f"positions={len(x)}",
            flush=True,
        )
    del model_llm, clf
    torch.cuda.empty_cache()
    if len(ids) == 0:
        raise RuntimeError("No gate features collected")

    report = {
        "source": args.source,
        "method": "strict official-1M-only gate training",
        "gate_training_selection_manifest": manifest,
        "feature_order": FEATURES,
        "official_gate_train_records": len(passwords),
        "official_gate_train_positions": len(x),
        "models": {},
        "rf_meta": meta_rf,
    }
    for name, config in CONFIGS.items():
        checkpoint_dir = RUNS / f"official_gate_{args.source}_{name}_epochs"
        model, mean, std, elapsed, best3, best3_index = fit_full(
            x,
            pl,
            pr,
            config,
            checkpoint_dir,
            args.source,
            manifest,
        )
        model_path = RUNS / f"official_gate_{args.source}_{name}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "feature_mean": mean,
                "feature_std": std,
                "config": config,
                "feature_order": FEATURES,
                "gate_training_records_source": portable_path(selected_path),
                "gate_training_manifest": manifest,
            },
            model_path,
        )
        metrics = {
            "training_seconds": elapsed,
            "model_path": portable_path(model_path),
            "best3_training_loss": best3,
            "best3_index": best3_index,
        }
        report["models"][name] = metrics
        print(args.source, name, metrics, flush=True)
    output = RUNS / f"official_gate_{args.source}_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", output, flush=True)


if __name__ == "__main__":
    main()
