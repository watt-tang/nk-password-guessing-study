"""复现团队课程数据划分（与 prepare_dataset.py / course_data.py 逻辑一致）。

- 只用 Python 标准库，无需 sklearn。
- 在 CPython 3.10 上运行；正确性通过与 dataset_manifest.json 中
  已知的 6 份划分文件 SHA-256 逐一比对来证明（字节级一致）。
- 内存做了原地过滤，避免在 32.6M 条 RockYou 记录上产生第二份大列表。

用法：
    python prepare_splits.py --raw datasets/raw --out rfguess_e/data
"""
import argparse
import hashlib
import pickle
import random
from pathlib import Path

SOURCES = ("rockyou", "000webhost", "taobao", "libero")
TRAIN_SOURCES = ("rockyou", "000webhost")
SEED = 20261106
TEST_COUNT = 100_000
TRAIN_COUNT = 1_000_000

# 团队 dataset_manifest.json 中记录的 6 份划分文件的 SHA-256（字节级目标）。
EXPECTED_SHA256 = {
    "test_rockyou.txt": "a20e735775aaf893e5fb9eec9ae3b360f185103f478e25cbd51b667c94179210",
    "test_000webhost.txt": "646011ed2a54f73a33e22cb470cc37317aedec48d01b119abccff006843c4711",
    "test_taobao.txt": "eb809c2765ea9e78a2e9064956eafaa259d236aa0199bf0b41b4292d946bf6d0",
    "test_libero.txt": "9e46867540830b5c5283e827ac0cfd8bdedb741a6b72b27576c38db13b904c8a",
    "train_rockyou.txt": "bd3938b7d9b8845ab6371d14a7a98de02b9d9c0c6fbb21412ee083147a500b18",
    "train_000webhost.txt": "b814f35a1a8edd67659796115d96c32748e7338490655009df032c51e9ace161",
}


class SafeUnpickler(pickle.Unpickler):
    """只允许内置容器与字符串，禁止从 pickle 加载类或函数。"""

    def find_class(self, module, name):
        raise pickle.UnpicklingError("global objects forbidden")


def clean(record):
    """只去掉行尾 CR/LF，保留大小写与普通空格，长度 1..32 且均为可打印 ASCII。"""
    if not isinstance(record, str):
        raise TypeError("record must be str")
    value = record.rstrip("\r\n")
    if 1 <= len(value) <= 32 and all(32 <= ord(c) <= 126 for c in value):
        return value
    return None


def load_cleaned(path):
    """读取 pickle 并原地清洗（复用列表内存，避免第二份大列表）。"""
    with open(path, "rb") as stream:
        records = SafeUnpickler(stream).load()
    w = 0
    for r in records:
        v = clean(r)
        if v is not None:
            records[w] = v
            w += 1
    del records[w:]
    return records


def select(pool, count):
    """按团队口径：ASCII 升序排序 -> random.Random(SEED).shuffle -> 取前 count。"""
    pool.sort()
    random.Random(SEED).shuffle(pool)
    return pool[:count]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_lines(path, values):
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        for v in values:
            stream.write(v + "\n")


def main(raw_dir, out_dir):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 先取 4 份互斥测试集
    previous = set()
    all_tests = set()
    for name in SOURCES:
        cleaned = load_cleaned(raw_dir / f"{name}.pickle")
        distinct = set(cleaned)
        del cleaned
        distinct.difference_update(previous)
        selected = select(list(distinct), TEST_COUNT)
        del distinct
        previous.update(selected)
        all_tests.update(selected)
        write_lines(out_dir / f"test_{name}.txt", selected)
        print(f"test_{name}.txt: {len(selected)} 条", flush=True)
        del selected

    # 再取 2 份训练集（保留重复频次，排除全部测试集）
    for name in TRAIN_SOURCES:
        cleaned = load_cleaned(raw_dir / f"{name}.pickle")
        # 原地过滤，避免第二份 31M 级别列表
        w = 0
        for v in cleaned:
            if v not in all_tests:
                cleaned[w] = v
                w += 1
        del cleaned[w:]
        selected = select(cleaned, TRAIN_COUNT)
        del cleaned
        write_lines(out_dir / f"train_{name}.txt", selected)
        print(f"train_{name}.txt: {len(selected)} 条", flush=True)
        del selected

    # 与团队已知 SHA-256 逐一比对
    print("\n===== SHA-256 比对 =====")
    all_ok = True
    for fn, expected in EXPECTED_SHA256.items():
        got = sha256_file(out_dir / fn)
        ok = got == expected
        all_ok = all_ok and ok
        print(f"{fn}: {'MATCH' if ok else 'MISMATCH'}  {got[:16]}...")
    print("\n结果：" + ("全部字节级一致，划分正确" if all_ok else "存在不一致，请检查"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="datasets/raw")
    ap.add_argument("--out", default="rfguess_e/data")
    args = ap.parse_args()
    main(args.raw, args.out)
