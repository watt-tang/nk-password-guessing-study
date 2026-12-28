"""训练 RFGuess（trawling）模型。

按频次加权抽样口令（等价于论文「从 RockYou 随机选 N 条」），构建 26 维前缀
特征 + 96 类标签，训练随机森林。记录训练耗时、峰值内存、模型体积。

用法：
    python train.py --source rockyou --max-passwords 250000
    python train.py --source 000webhost --max-passwords 250000
"""
import argparse
import json
try:
    import resource
except ImportError:  # Windows has no resource module; training logic is unchanged.
    resource = None
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfguess as R

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data/processed/train"

# 论文参数：n_estimators=30, criterion=gini, min_samples_leaf=10, max_features=0.8。
# 因沙箱内存约束（3.9GB）做两处适配并如实记录：
#  - max_features 用 sklearn 分类默认 'sqrt'（每节点约 5 个特征）；
#  - min_samples_leaf 提到 50（论文为 10），显著减小模型体积（约 1/5），
#    否则 30 棵树模型约 2.16GB，加载评测时超出沙箱内存。
PARAMS = dict(n_estimators=30, criterion="gini", min_samples_leaf=50,
              max_features="sqrt", n_jobs=2, random_state=20261106)


def load_sample(source, max_passwords, seed=20261106):
    """读训练文件并按频次加权抽样 max_passwords 条（保留重复频次）。"""
    path = DATA / f"{source}_train.txt"
    lines = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            lines.append(line.rstrip("\n"))
    n = len(lines)
    if max_passwords is None or n <= max_passwords:
        return lines
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, max_passwords, replace=False)
    return [lines[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=("rockyou", "000webhost"))
    ap.add_argument("--max-passwords", type=int, default=250000)
    ap.add_argument("--min-samples-leaf", type=int, default=50)
    ap.add_argument("--max-features", default="sqrt")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--out-dir", default="models")
    args = ap.parse_args()
    PARAMS["min_samples_leaf"] = args.min_samples_leaf
    mf = args.max_features
    try:
        mf = float(mf)
    except ValueError:
        pass
    PARAMS["max_features"] = mf
    PARAMS["n_jobs"] = args.n_jobs

    t0 = time.time()
    pws = load_sample(args.source, args.max_passwords)
    t_load = time.time() - t0
    print(f"训练口令数: {len(pws)}  (load {t_load:.1f}s)", flush=True)

    t0 = time.time()
    X, y = R.build_dataset(pws)
    t_build = time.time() - t0
    print(f"样本数: {X.shape[0]}, X={X.nbytes/1e6:.1f}MB  (build {t_build:.1f}s)", flush=True)

    t0 = time.time()
    clf, t_train = R.train_model(X, y, **PARAMS)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"rfguess_{args.source}.joblib"
    meta = dict(source=args.source, n_passwords=len(pws), n_samples=int(X.shape[0]),
                params=PARAMS, seed=20261106)
    R.save_model(clf, model_path, meta)
    model_bytes = model_path.stat().st_size

    result = dict(
        source=args.source, n_passwords=len(pws), n_samples=int(X.shape[0]),
        load_seconds=round(t_load, 1), build_seconds=round(t_build, 1),
                train_seconds=round(t_train, 1), peak_rss_mb=round(peak_mb, 0) if peak_mb is not None else None,
        model_bytes=model_bytes, model_mb=round(model_bytes / 1e6, 1),
        model_path=str(model_path), params=PARAMS,
        max_features_note="论文 max_features=0.8，因内存约束改用 sklearn 默认 sqrt",
    )
    (out_dir / f"rfguess_{args.source}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
