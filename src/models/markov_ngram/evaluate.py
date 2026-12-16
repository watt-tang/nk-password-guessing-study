# -*- coding: utf-8 -*-
"""训练基础版/改进版 Markov N-gram，完成八场景×三计分点评测，输出汇总文件。

输出（写入 --out-dir，默认 ../分工A/组内汇总，与 report.py 的输入完全对齐）：
- metrics.csv          八场景 × 三档 × 两版本 = 48 条总体记录（version,scene,budget,hits,total,status）
- feature_profile.csv  五维特征分组（version,scene,budget,dimension,category,hits,total）
- runtime.json         训练耗时、模型大小、峰值内存、三档生成耗时、运行环境
- config.json          本次运行实际采用的配置

说明：
- 模型对每个训练来源各训练一次；同一模型在四份测试集上使用**同一条猜测序列**，
  一次生成流式评测四个场景（保证口径一致、也省去重复生成）。
- 命中按“同一测试口令最多计一次”去重；累计命中数随预算单调不减。
- 数据真实：本程序只记录实际运行产生的计数，不注入任何人工数值。
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import platform
import sys
import time
import tracemalloc
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    from .features import DIMENSIONS, FragmentStats, classify_all
    from .ngram import MarkovNGram
except ImportError:  # 直接以脚本方式运行（python evaluate.py）
    from features import DIMENSIONS, FragmentStats, classify_all
    from ngram import MarkovNGram

TRAIN_SOURCES = ("rockyou", "000webhost")
TEST_SOURCES = ("rockyou", "000webhost", "taobao", "libero")


def scene_of(train_idx: int, test_idx: int) -> int:
    return 1 + train_idx * 4 + test_idx


def load_lines(path: Path):
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip("\r\n") for ln in f]


def resolve(p: str, base: Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (base / p)


def build_model(cfg: dict, min_len: int, max_len: int) -> MarkovNGram:
    return MarkovNGram(
        order=int(cfg["order"]),
        k=float(cfg.get("k", 1.0)),
        interp=cfg.get("interp"),
        min_len=min_len,
        max_len=max_len,
        branch=int(cfg.get("branch", 20)),
        band_width=float(cfg.get("band_width", 1.0)),
    )


def evaluate_model(model, test_sets, budgets, limit):
    """一次生成流式评测四个测试集。返回 (hits_at, generation_times)。"""
    t0 = time.perf_counter()
    seen = [set() for _ in test_sets]
    hits_at = [[] for _ in test_sets]           # 每个测试集：[ (guess_idx, pw) ]
    sorted_budgets = sorted(budgets)
    budget_times = {}
    bi = 0
    for idx, guess in enumerate(model.generate(limit), start=1):
        for ti in range(len(test_sets)):
            tset = test_sets[ti][1]
            if guess in tset and guess not in seen[ti]:
                seen[ti].add(guess)
                hits_at[ti].append((idx, guess))
        while bi < len(sorted_budgets) and idx >= sorted_budgets[bi]:
            budget_times[sorted_budgets[bi]] = time.perf_counter() - t0
            bi += 1
    return hits_at, budget_times


def load_checkpoint(path: Path) -> dict:
    if path.exists():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "models" in obj:
                return obj
        except Exception:
            pass
    return {"models": {}}


def save_checkpoint(path: Path, ckpt: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def evaluate_model_resumable(model, test_sets, budgets, limit, ckpt, key, ckpt_path):
    """按概率带流式评测四个测试集，每带保存断点，支持跨进程续跑。

    返回 (hits_at, budget_times)。断点记录 theta（当前带下界）、emitted（已生成数）、
    hits（每个测试集累计命中 (guess_idx, pw)）与 budget_times。
    """
    mstate = ckpt["models"].setdefault(key, {})
    sorted_budgets = sorted(budgets)
    t0 = time.perf_counter() - float(mstate.get("elapsed", 0.0))
    theta = mstate.get("theta")
    if theta is None:
        theta = model._max_possible_logprob()
    emitted = int(mstate.get("emitted", 0))
    hits_at = [[list(x) for x in h] for h in mstate.get("hits", [[] for _ in test_sets])]
    seen = [set(pw for _, pw in h) for h in hits_at]
    budget_times = {int(k): float(v) for k, v in mstate.get("budget_times", {}).items()}
    delta = model.band_width
    while emitted < limit and theta > -500.0:
        lo = theta - delta
        keys = model.collect_band_keys(lo, theta, limit - emitted)
        for k in keys:
            emitted += 1
            guess = k[8:].decode("ascii")
            for ti in range(len(test_sets)):
                if guess in test_sets[ti][1] and guess not in seen[ti]:
                    seen[ti].add(guess)
                    hits_at[ti].append((emitted, guess))
            for b in sorted_budgets:
                if b not in budget_times and emitted >= b:
                    budget_times[b] = time.perf_counter() - t0
        theta = lo
        mstate.update({
            "theta": theta,
            "emitted": emitted,
            "hits": [[list(x) for x in h] for h in hits_at],
            "budget_times": {str(b): v for b, v in budget_times.items()},
            "elapsed": time.perf_counter() - t0,
        })
        save_checkpoint(ckpt_path, ckpt)
    mstate["done"] = True
    save_checkpoint(ckpt_path, ckpt)
    return hits_at, budget_times


def build_denom(test_pws, frag_stats):
    denom = {dim: Counter() for dim in DIMENSIONS}
    for pw in test_pws:
        feats = classify_all(pw, frag_stats)
        for dim, cat in feats.items():
            denom[dim][cat] += 1
    return denom


def cumulative_feature_counts(hits_at, frag_stats, budget):
    n = sum(1 for idx, _ in hits_at if idx <= budget)
    counts = {dim: Counter() for dim in DIMENSIONS}
    for _, pw in hits_at[:n]:
        feats = classify_all(pw, frag_stats)
        for dim, cat in feats.items():
            counts[dim][cat] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="训练并评测 Markov N-gram（八场景三档）")
    ap.add_argument("--config", required=True, help="config.json 路径")
    ap.add_argument("--out-dir", default=None, help="输出目录（默认 分工A/组内汇总）")
    ap.add_argument("--limit", type=int, default=None, help="每个模型生成猜测数上限（默认取最大预算）")
    ap.add_argument("--budgets", default=None, help="逗号分隔预算，覆盖 config 中的 budgets")
    args = ap.parse_args()

    tracemalloc.start()

    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    versions = cfg["versions"]
    ev = cfg.get("evaluation", {})
    min_len = int(ev.get("min_len", 1))
    max_len = int(ev.get("max_len", 32))
    fragment_top_k = int(ev.get("fragment_top_k", 2000))
    budgets = [int(x) for x in (args.budgets.split(",") if args.budgets
                                else ev.get("budgets", [1_000_000, 10_000_000, 100_000_000]))]
    budgets = sorted(set(budgets))
    limit = args.limit if args.limit is not None else max(budgets)

    # 数据路径（相对 config 所在目录解析）
    data = cfg.get("data", {})
    train_files = {s: resolve(data["train"][s], base) for s in TRAIN_SOURCES}
    test_files = {s: resolve(data["test"][s], base) for s in TEST_SOURCES}

    out_dir = Path(args.out_dir) if args.out_dir else (base.parent / "分工A" / "组内汇总")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_pws = {s: load_lines(train_files[s]) for s in TRAIN_SOURCES}
    test_pws = {s: load_lines(test_files[s]) for s in TEST_SOURCES}

    # 片段统计：每个训练来源一套（片段“高频”相对该来源训练集）
    frag_stats = {s: FragmentStats(top_k=fragment_top_k).build(train_pws[s]) for s in TRAIN_SOURCES}

    metrics_rows = []
    feature_rows = []
    runtime = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
        },
        "note": "本人实测资源记录，随真实数据运行生成；模型大小按序列化模型计数统计。",
        "models": {},
    }

    ckpt_path = out_dir / "_checkpoint.json"
    ckpt = load_checkpoint(ckpt_path)

    for train_idx, ts in enumerate(TRAIN_SOURCES):
        frag = frag_stats[ts]
        # 特征分组分母只依赖 (训练来源, 测试来源)，与版本无关，先算一次复用
        denoms = {tt: build_denom(test_pws[tt], frag) for tt in TEST_SOURCES}
        for vname, vcfg in versions.items():
            key = f"{vname}@{ts}"
            mstate = ckpt["models"].setdefault(key, {})
            # 预算/版本参数变化时旧断点失效，重新开始
            if mstate.get("limit") not in (None, limit):
                mstate.clear()
            mstate["limit"] = limit
            if not mstate.get("done"):
                model = build_model(vcfg, min_len, max_len)
                t0 = time.perf_counter()
                model.train(train_pws[ts])
                train_sec = time.perf_counter() - t0
                if "train_seconds" not in mstate:
                    mstate["train_seconds"] = round(train_sec, 3)
                    mstate["model_size_bytes"] = len(pickle.dumps(model.counts, protocol=pickle.HIGHEST_PROTOCOL))
                    mstate["param_count"] = model.param_count()
                    save_checkpoint(ckpt_path, ckpt)
                # 每份测试集的 (test_source, 口令集合)；同一条猜测序列流式评测
                test_sets = [(tt, set(test_pws[tt])) for tt in TEST_SOURCES]
                hits_at, budget_times = evaluate_model_resumable(
                    model, test_sets, budgets, limit, ckpt, key, ckpt_path)
                del model
            else:
                hits_at = [[tuple(x) for x in h] for h in mstate["hits"]]
                budget_times = {int(k): float(v) for k, v in mstate["budget_times"].items()}

            runtime["models"][key] = {
                "train_source": ts,
                "version": vname,
                "train_seconds": mstate["train_seconds"],
                "model_size_bytes": mstate["model_size_bytes"],
                "param_count": mstate["param_count"],
                "guesses_generated": limit,
                "generation_seconds": {str(b): round(budget_times.get(b, 0.0), 3) for b in budgets},
            }

            for test_idx, tt in enumerate(TEST_SOURCES):
                scene = scene_of(train_idx, test_idx)
                hits = hits_at[test_idx]
                cum = {b: sum(1 for i, _ in hits if i <= b) for b in budgets}
                denom = denoms[tt]

                for b in budgets:
                    if b <= limit:
                        metrics_rows.append({
                            "version": vname, "scene": scene, "budget": b,
                            "hits": cum[b], "total": len(test_pws[tt]), "status": "done",
                        })
                    else:
                        metrics_rows.append({
                            "version": vname, "scene": scene, "budget": b,
                            "hits": "", "total": len(test_pws[tt]), "status": "short",
                        })

                for b in budgets:
                    if b > limit:
                        continue
                    counts = cumulative_feature_counts(hits, frag, b)
                    for dim in DIMENSIONS:
                        for cat, dtotal in sorted(denom[dim].items()):
                            if dtotal <= 0:
                                continue
                            feature_rows.append({
                                "version": vname, "scene": scene, "budget": b,
                                "dimension": dim, "category": cat,
                                "hits": counts[dim].get(cat, 0), "total": dtotal,
                            })

    # ---- 写出 ----
    with open(out_dir / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["version", "scene", "budget", "hits", "total", "status"])
        w.writeheader()
        for r in metrics_rows:
            w.writerow(r)

    with open(out_dir / "feature_profile.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["version", "scene", "budget", "dimension", "category", "hits", "total"])
        w.writeheader()
        for r in feature_rows:
            w.writerow(r)

    runtime["peak_memory_bytes_approx"] = tracemalloc.get_traced_memory()[1]
    with open(out_dir / "runtime.json", "w", encoding="utf-8") as f:
        json.dump(runtime, f, ensure_ascii=False, indent=2)

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    # ---- 控制台摘要 ----
    print(f"输出目录：{out_dir}")
    print(f"每个模型生成 {limit} 次猜测；预算：{budgets}")
    for vname in versions:
        for ts in TRAIN_SOURCES:
            key = f"{vname}@{ts}"
            info = runtime["models"][key]
            print(f"  {key}: 训练 {info['train_seconds']}s，"
                  f"参数 {info['param_count']}，模型 {info['model_size_bytes']} B")
    print("八场景三档成功率（%）：")
    by = {}
    for r in metrics_rows:
        by[(r["version"], r["scene"], r["budget"])] = r["hits"]
    for vname in versions:
        line = [vname]
        for scene in range(1, 9):
            for b in budgets:
                h = by.get((vname, scene, b), "")
                total = test_pws[TEST_SOURCES[(scene - 1) % 4]]
                line.append(f"{h}" if h == "" else f"{100.0 * h / len(total):.4f}")
        print("  " + " | ".join(line))


if __name__ == "__main__":
    main()
