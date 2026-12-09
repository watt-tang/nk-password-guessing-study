"""按课程材料第 3、4 页生成和验证 MAYA 课程数据集。"""

import argparse
import hashlib
import json
import pickle
import platform
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MANIFEST = ROOT / "reports" / "dataset_manifest.json"
SOURCES = {
    "rockyou": "en/gaming",
    "000webhost": "en/forum",
    "taobao": "zh/e-commerce",
    "libero": "it/mail",
}
TRAIN_SOURCES = ("rockyou", "000webhost")
SEED = 20261106
TEST_COUNT = 100_000
TRAIN_COUNT = 1_000_000
PRINTABLE_ASCII = re.compile(r"[ -~]*")
OUTPUT_LINE = re.compile(rb"[ -~]{1,32}\n")


class DatasetError(Exception):
    """仅包含来源名称、计数或检查项的错误。"""


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # 官方数据只需要内置容器和字符串，禁止从 pickle 加载类或函数。
        raise pickle.UnpicklingError("unexpected global")


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory():
    result = {}
    for name, directory in SOURCES.items():
        path = RAW / f"{name}.pickle"
        result[name] = {
            "upstream_path": f"datasets/{directory}/{name}.pickle",
            "raw_path": path.relative_to(ROOT).as_posix(),
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
        }
    return result


def load_and_clean(name, stats):
    path = RAW / f"{name}.pickle"
    with path.open("rb") as stream:
        try:
            # Python 2 的旧字节串也先按 bytes 读取，避免隐式解码。
            records = DataOnlyUnpickler(stream, encoding="bytes").load()
        except (pickle.UnpicklingError, EOFError, ValueError, OverflowError, IndexError) as exc:
            raise DatasetError(f"{name} pickle 无法完整读取（{type(exc).__name__}）") from None
        if stream.read(1):
            raise DatasetError(f"{name} pickle 对象后仍有数据")

    stats["container_type"] = type(records).__name__
    if type(records) not in (list, tuple):
        raise DatasetError(f"{name} pickle 不是逐记录列表或元组")
    stats["raw_records"] = len(records)

    cleaned = []
    types = Counter()
    bad_length = bad_ascii = rejected = 0
    for index, record in enumerate(records, 1):
        record_type = type(record)
        types[record_type.__name__] += 1
        if record_type is not str:
            raise DatasetError(
                f"{name} 第 {index} 条记录类型异常（{record_type.__name__}），"
                "若为 bytes 须先确认来源编码"
            )
        password = record.rstrip("\r\n")
        length_ok = 1 <= len(password) <= 32
        ascii_ok = PRINTABLE_ASCII.fullmatch(password) is not None
        bad_length += not length_ok
        bad_ascii += not ascii_ok
        if length_ok and ascii_ok:
            cleaned.append(password)
        else:
            rejected += 1

    # 长度和字符集分别计数，单条记录可同时违反两项。
    stats.update(
        record_types=dict(types),
        cleaned_records=len(cleaned),
        rejected_records=rejected,
        invalid_length_records=bad_length,
        non_printable_ascii_records=bad_ascii,
    )
    return cleaned


def select_passwords(passwords, count, name, split):
    if len(passwords) < count:
        raise DatasetError(f"{name} {split} 候选只有 {len(passwords)} 条，要求 {count} 条")
    passwords.sort()
    # 各份文件均从同一种子重新初始化。
    rng = random.Random(SEED)
    rng.shuffle(passwords)
    return passwords[:count]


def split_test(name, cleaned, previous, stats):
    distinct = set(cleaned)
    before_exclusion = len(distinct)
    distinct.difference_update(previous)
    stats.update(
        before_deduplication=len(cleaned),
        after_deduplication=before_exclusion,
        excluded_preceding_test_overlap=before_exclusion - len(distinct),
        candidates=len(distinct),
    )
    return select_passwords(list(distinct), TEST_COUNT, name, "test")


def split_train(name, cleaned, all_tests, stats):
    # 逐条筛选，保留候选列表中每种口令的全部出现次数。
    eligible = [password for password in cleaned if password not in all_tests]
    stats.update(
        before_test_exclusion=len(cleaned),
        excluded_all_test_overlap=len(cleaned) - len(eligible),
        candidates=len(eligible),
        deduplicated=False,
    )
    return select_passwords(eligible, TRAIN_COUNT, name, "train")


def expected_splits(report):
    sources = report["sources"]
    missing = [name for name, stats in sources.items() if not stats["exists"]]
    if missing:
        raise DatasetError("缺少原始 pickle：" + "、".join(missing))

    all_tests = set()
    for name, stats in sources.items():
        stats["sha256"] = sha256_file(RAW / f"{name}.pickle")
        test_stats = stats["test"] = {}
        selected = split_test(name, load_and_clean(name, stats), all_tests, test_stats)
        all_tests.update(selected)
        test_stats["output_records"] = len(selected)
        print(
            f"{name} test：原始 {stats['raw_records']}，清洗后 {stats['cleaned_records']}，"
            f"去重后 {test_stats['after_deduplication']}，"
            f"排除重叠 {test_stats['excluded_preceding_test_overlap']}，输出 {len(selected)}",
            flush=True,
        )
        yield f"test/{name}_test.txt", selected
        del selected

    for name in TRAIN_SOURCES:
        stats = sources[name]
        train_stats = stats["train"] = {}
        selected = split_train(name, load_and_clean(name, stats), all_tests, train_stats)
        train_stats["output_records"] = len(selected)
        print(
            f"{name} train：清洗后 {stats['cleaned_records']}，"
            f"排除重叠 {train_stats['excluded_all_test_overlap']}，"
            f"候选 {train_stats['candidates']}，输出 {len(selected)}",
            flush=True,
        )
        yield f"train/{name}_train.txt", selected
        del selected


def encoded_lines(passwords):
    for password in passwords:
        yield (password + "\n").encode("utf-8")


def write_outputs(destination, report):
    for relative, passwords in expected_splits(report):
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            stream.writelines(encoded_lines(passwords))
        del passwords


def validate_outputs(destination):
    all_tests = set()
    results = {}
    groups = (("test", SOURCES, TEST_COUNT), ("train", TRAIN_SOURCES, TRAIN_COUNT))
    for split, names, count in groups:
        for name in names:
            relative = f"{split}/{name}_{split}.txt"
            seen = set()
            digest = hashlib.sha256()
            records = space_records = 0
            with (destination / relative).open("rb") as stream:
                for records, line in enumerate(stream, 1):
                    # 可打印 ASCII 是 UTF-8 的子集。逐行检查也覆盖末行 LF。
                    if OUTPUT_LINE.fullmatch(line) is None:
                        raise DatasetError(f"{relative} 第 {records} 行格式错误")
                    digest.update(line)
                    password = line[:-1]
                    space_records += password.startswith(b" ") or password.endswith(b" ")
                    if password in all_tests:
                        raise DatasetError(f"{relative} 第 {records} 行与测试集重叠")
                    seen.add(password)
            if records != count:
                raise DatasetError(f"{relative} 有 {records} 条，要求 {count} 条")
            if split == "test":
                if len(seen) != count:
                    raise DatasetError(f"{relative} 测试集内部存在重复")
                all_tests.update(seen)
            results[f"data/processed/{relative}"] = {
                "records": records,
                "unique_passwords": len(seen),
                "duplicate_records": records - len(seen),
                "records_with_boundary_spaces": space_records,
                "sha256": digest.hexdigest(),
            }
    return results


def verify_replay(destination, report, outputs):
    # 重读四份原始数据，从原始重复记录重放划分，再逐字节比较。
    for relative, passwords in expected_splits(report):
        with (destination / relative).open("rb") as stream:
            for index, expected in enumerate(encoded_lines(passwords), 1):
                if stream.readline() != expected:
                    raise DatasetError(f"{relative} 第 {index} 行与原始数据复算不一致")
            if stream.read(1):
                raise DatasetError(f"{relative} 末尾多出数据")
        if sha256_file(destination / relative) != outputs[f"data/processed/{relative}"]["sha256"]:
            raise DatasetError(f"{relative} 验证期间发生变化")
        del passwords


def verify_raw_hashes(report):
    for name, stats in report["sources"].items():
        if sha256_file(RAW / f"{name}.pickle") != stats["sha256"]:
            raise DatasetError(f"{name} 原始文件在处理期间发生变化")


def write_manifest(report):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=MANIFEST.parent,
        prefix=".dataset_manifest-", suffix=".tmp", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    try:
        temporary.replace(MANIFEST)
    finally:
        temporary.unlink(missing_ok=True)


def run(verify):
    report = {
        "random_seed": SEED,
        "python_version": platform.python_version(),
        "sources": inventory(),
        "outputs": {},
        "validation": {"status": "incomplete"},
    }
    try:
        if verify:
            outputs = validate_outputs(PROCESSED)
            verify_replay(PROCESSED, report, outputs)
            verify_raw_hashes(report)
        else:
            # 先验证临时输出，所有来源满足数量要求后才替换成品。
            PROCESSED.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".prepare-", dir=PROCESSED.parent) as folder:
                stage = Path(folder)
                write_outputs(stage, report)
                outputs = validate_outputs(stage)
                verify_raw_hashes(report)
                for output in outputs:
                    target = ROOT / output
                    target.parent.mkdir(parents=True, exist_ok=True)
                    (stage / target.relative_to(PROCESSED)).replace(target)
        report["outputs"] = outputs
        report["validation"] = {
            "status": "passed",
            "record_counts": "passed",
            "test_uniqueness": "passed",
            "pairwise_test_disjointness": "passed",
            "train_test_disjointness": "passed",
            "utf8_printable_ascii_length_and_lf": "passed",
            "train_frequency_and_boundary_spaces_replay": "passed" if verify else "pending",
            "reproducibility": "passed" if verify else "pending",
        }
    except DatasetError as exc:
        report["validation"] = {"status": "failed", "reason": str(exc)}
        write_manifest(report)
        raise
    except OSError as exc:
        # 路径来自输入清单或输出文件，日志只需要类型和系统错误编号。
        message = f"文件操作失败（{type(exc).__name__}，errno={exc.errno}）"
        report["validation"] = {"status": "failed", "reason": message}
        write_manifest(report)
        raise DatasetError(message) from None
    write_manifest(report)
    print("复算、格式、数量和交集验证通过。" if verify else "六份数据已生成，文件验证通过。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="读取成品并从原始数据复算验证")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.exit(2, "请使用 py -3.12 运行本脚本。\n")
    try:
        run(args.verify)
    except DatasetError as exc:
        parser.exit(1, f"失败：{exc}\n")


if __name__ == "__main__":
    main()
