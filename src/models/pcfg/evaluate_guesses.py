"""Streaming, reproducible evaluation for the eight course guessing scenarios.

Python standard library only. Every input line consumes one guess; only the
first occurrence of a target contributes a hit. Passwords never enter reports.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
from html import escape
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SITES = ("rockyou", "000webhost", "taobao", "libero")
TRAIN_SITES = SITES[:2]
CHECKPOINTS = (1_000_000, 10_000_000, 100_000_000)
MAX_BUDGET = 100_000_000
VALID = re.compile(rb"[ -~]{1,32}\Z")
SCHEMA = 1


def fingerprint(test_sets):
    identity = [[name, test_sets[name]["rows"], test_sets[name]["sha256"]] for name in SITES]
    return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode("ascii")).hexdigest()


def evaluator_hash():
    with Path(__file__).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_targets(test_dir, profile="course", manifest_path=None):
    if profile not in ("course", "custom"):
        raise ValueError("Unknown evaluation profile")
    test_dir = Path(test_dir).resolve()
    if manifest_path is None and profile == "course":
        manifest_path = test_dir.parent / "manifest.json"
    manifest = None
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    lookup, metadata = {}, {}
    for site_index, name in enumerate(SITES):
        path = test_dir / f"{name}.txt"
        digest, rows = hashlib.sha256(), 0
        with path.open("rb") as stream:
            while line := stream.readline(64):
                rows += 1
                digest.update(line)
                if not line.endswith(b"\n") or b"\r" in line or not VALID.fullmatch(line[:-1]):
                    raise ValueError(f"Invalid target format: {name}, line {rows}; expected printable ASCII, length 1..32 and LF")
                word = line[:-1]
                if word in lookup:
                    raise ValueError(f"Duplicate or overlapping test target: {name}, line {rows}")
                lookup[word] = site_index
        if not rows or (profile == "course" and rows != 100_000):
            raise ValueError(f"Unexpected test cardinality: {name} has {rows} rows")
        actual_hash = digest.hexdigest()
        if manifest is not None:
            declared = manifest["files"][f"test/{name}"]
            if declared["rows"] != rows or declared["sha256"] != actual_hash:
                raise ValueError(f"Test manifest mismatch: {name}")
        metadata[name] = {"path": str(path), "rows": rows, "sha256": actual_hash}
    return {"profile": profile, "test_sets": metadata, "lookup": lookup, "data_fingerprint": fingerprint(metadata), "manifest_checked": manifest is not None}


def rates(hits, test_sets):
    return [hits[i] * 100.0 / test_sets[name]["rows"] for i, name in enumerate(SITES)]


def scenarios(training_source, hits, test_sets):
    offset = TRAIN_SITES.index(training_source) * 4
    return [{"scenario_id": offset + i + 1, "train_source": training_source, "test_source": name, "setting": "same_site" if name == training_source else "cross_site", "hits": None if hits is None else hits[i], "targets": test_sets[name]["rows"], "success_rate_pct": None if hits is None else hits[i] * 100.0 / test_sets[name]["rows"]} for i, name in enumerate(SITES)]


def curve_schedule(maximum, checkpoints, step):
    if step <= 0 or maximum // step > 10_000:
        raise ValueError("curve-step must be positive and produce at most 10,000 regular points")
    points = {maximum, *(n for n in checkpoints if n <= maximum)}
    points.update(range(step, maximum + 1, step))
    power = 1
    while power <= maximum:
        points.update(multiplier * power for multiplier in (1, 2, 5) if multiplier * power <= maximum)
        power *= 10
    return sorted(points)


def evaluate_stream(stream, targets, *, method, training_source, max_guesses=MAX_BUDGET, checkpoints=CHECKPOINTS, curve_step=100_000, progress_every=1_000_000, input_info=None):
    if training_source not in TRAIN_SITES:
        raise ValueError("Training source must be rockyou or 000webhost")
    if not isinstance(method, str) or not method.strip() or len(method) > 80 or "\n" in method or "\r" in method:
        raise ValueError("Method must be a nonempty, single-line name of at most 80 characters")
    if not 1 <= max_guesses <= MAX_BUDGET or progress_every < 0:
        raise ValueError("Budget must be 1..100,000,000; progress-every must be nonnegative")
    checkpoints = tuple(checkpoints)
    if not checkpoints or list(checkpoints) != sorted(set(checkpoints)) or any(not 1 <= p <= MAX_BUDGET for p in checkpoints):
        raise ValueError("Checkpoints must be unique, ascending integers in 1..100,000,000")
    if targets["profile"] == "course" and checkpoints != CHECKPOINTS:
        raise ValueError("Course profile requires checkpoints 1M, 10M and 100M")
    schedule = curve_schedule(max_guesses, checkpoints, curve_step)
    remaining = dict(targets["lookup"])
    hits = [0, 0, 0, 0]
    curve, at_checkpoint = [], {}

    def snapshot(number):
        success_rates = rates(hits, targets["test_sets"])
        return {"guesses": number, "hits": hits[:], "success_rates_pct": success_rates, "mean_success_rate_pct": sum(success_rates) / 4}

    curve.append(snapshot(0))
    consumed = invalid = byte_count = schedule_index = 0
    digest = hashlib.sha256()
    stop_reason = "budget"
    next_progress = progress_every
    start = time.perf_counter()
    while consumed < max_guesses:
        line = stream.readline(64)
        if not line:
            stop_reason = "eof"
            break
        digest.update(line)
        byte_count += len(line)
        # An oversized physical line is still exactly one guess. Drain it in
        # bounded chunks instead of materializing an arbitrarily large line.
        oversized = len(line) == 64 and not line.endswith(b"\n")
        if oversized:
            while chunk := stream.readline(64 * 1024):
                digest.update(chunk)
                byte_count += len(chunk)
                if chunk.endswith(b"\n"):
                    break
            candidate = None
        else:
            candidate = line.removesuffix(b"\n").removesuffix(b"\r")
        consumed += 1
        if candidate is None or not VALID.fullmatch(candidate):
            invalid += 1
        else:
            site = remaining.pop(candidate, None)
            if site is not None:
                hits[site] += 1
        if consumed == schedule[schedule_index]:
            point = snapshot(consumed)
            curve.append(point)
            if consumed in checkpoints:
                at_checkpoint[consumed] = hits[:]
            schedule_index += 1
        if progress_every and consumed >= next_progress:
            elapsed = max(time.perf_counter() - start, 1e-9)
            print(f"{training_source}: {consumed:,} guesses, {consumed / elapsed:,.0f} guesses/s", file=sys.stderr, flush=True)
            next_progress += progress_every
    elapsed = time.perf_counter() - start
    if curve[-1]["guesses"] != consumed:
        curve.append(snapshot(consumed))
    point_results = []
    for number in checkpoints:
        counts = at_checkpoint.get(number)
        rows = scenarios(training_source, counts, targets["test_sets"])
        point_results.append({"guesses": number, "reached": counts is not None, "scenarios": rows, "mean_success_rate_pct": None if counts is None else sum(row["success_rate_pct"] for row in rows) / 4})
    metadata = dict(input_info or {"source": "memory", "compression": "none"})
    metadata.update({"requested_budget": max_guesses, "guesses_evaluated": consumed, "invalid_guesses": invalid, "evaluated_bytes": byte_count, "prefix_sha256": digest.hexdigest(), "hash_scope": "exact decompressed bytes of evaluated physical lines, including line endings", "stop_reason": stop_reason, "elapsed_seconds": elapsed, "guesses_per_second": consumed / elapsed if elapsed else 0})
    return {"schema": SCHEMA, "kind": "course_guess_run", "method": method, "training_source": training_source, "profile": targets["profile"], "test_sets": targets["test_sets"], "data_fingerprint": targets["data_fingerprint"], "manifest_checked": targets["manifest_checked"], "course_complete": targets["profile"] == "course" and all(number in at_checkpoint for number in CHECKPOINTS), "python_version": sys.version.split()[0], "evaluator_sha256": evaluator_hash(), "input": metadata, "counting_rule": "Every physical line consumes one guess; duplicates count; a test target contributes at most one hit; ordinary spaces and case are preserved", "curve_step": curve_step, "checkpoints": point_results, "curve": curve}


def validate_result(result):
    if result.get("schema") != SCHEMA or result.get("kind") != "course_guess_run":
        raise ValueError("Unsupported evaluation result schema")
    if result["profile"] not in ("course", "custom") or result["training_source"] not in TRAIN_SITES:
        raise ValueError("Invalid profile or training source")
    test_sets = result["test_sets"]
    if set(test_sets) != set(SITES) or any(not isinstance(test_sets[n]["rows"], int) or test_sets[n]["rows"] <= 0 for n in SITES):
        raise ValueError("Invalid test-set metadata")
    if result["data_fingerprint"] != fingerprint(test_sets):
        raise ValueError("Result data fingerprint does not match its test metadata")
    if result["profile"] == "course" and (not result["manifest_checked"] or any(test_sets[n]["rows"] != 100_000 for n in SITES)):
        raise ValueError("Course results require manifest-checked 100,000-value tests")
    count = result["input"]["guesses_evaluated"]
    maximum = result["input"]["requested_budget"]
    if not 0 <= count <= maximum <= MAX_BUDGET:
        raise ValueError("Invalid evaluated guess count")
    budgets = [point["guesses"] for point in result["checkpoints"]]
    if not budgets or budgets != sorted(set(budgets)) or any(not 1 <= n <= MAX_BUDGET for n in budgets):
        raise ValueError("Invalid checkpoint definitions")
    if result["profile"] == "course" and tuple(budgets) != CHECKPOINTS:
        raise ValueError("Course checkpoint definitions were changed")
    previous_x, previous_hits = -1, [0] * 4
    curve_by_x = {}
    for point in result["curve"]:
        number, values = point["guesses"], point["hits"]
        if not previous_x < number <= count or len(values) != 4 or any(not isinstance(v, int) or not previous_hits[i] <= v <= test_sets[name]["rows"] for i, (name, v) in enumerate(zip(SITES, values))) or sum(values) > number:
            raise ValueError("Invalid or nonmonotone curve data")
        expected_rates = rates(values, test_sets)
        if point["success_rates_pct"] != expected_rates or point["mean_success_rate_pct"] != sum(expected_rates) / 4:
            raise ValueError("Curve rates disagree with hit counts")
        curve_by_x[number] = values
        previous_x, previous_hits = number, values
    if not result["curve"] or result["curve"][0]["guesses"] != 0 or previous_x != count:
        raise ValueError("Curve must cover zero through the actual evaluated prefix")
    for point in result["checkpoints"]:
        reached = count >= point["guesses"]
        if point["reached"] != reached or (reached and point["guesses"] not in curve_by_x):
            raise ValueError("Checkpoint reachability disagrees with evaluated prefix")
        values = curve_by_x[point["guesses"]] if reached else None
        if point["scenarios"] != scenarios(result["training_source"], values, test_sets):
            raise ValueError("Checkpoint scenario data disagree with hit counts")
        expected_mean = sum(rates(values, test_sets)) / 4 if reached else None
        if point["mean_success_rate_pct"] != expected_mean:
            raise ValueError("Checkpoint mean disagrees with hit counts")


def averages(rows):
    if any(row["success_rate_pct"] is None for row in rows):
        return {"overall_pct": None, "same_site_pct": None, "cross_site_pct": None}
    same = [row["success_rate_pct"] for row in rows if row["setting"] == "same_site"]
    cross = [row["success_rate_pct"] for row in rows if row["setting"] == "cross_site"]
    return {"overall_pct": sum(row["success_rate_pct"] for row in rows) / 8, "same_site_pct": sum(same) / 2, "cross_site_pct": sum(cross) / 6}


def combine_results(first, second):
    validate_result(first)
    validate_result(second)
    if {first["training_source"], second["training_source"]} != set(TRAIN_SITES):
        raise ValueError("Summary needs one result for each of the two training sources")
    for field in ("method", "profile", "data_fingerprint"):
        if first[field] != second[field]:
            raise ValueError(f"Cannot combine different {field} values")
    if first["evaluator_sha256"] != second["evaluator_sha256"]:
        raise ValueError("Cannot combine results from different evaluator versions")
    runs = {first["training_source"]: first, second["training_source"]: second}
    left, right = (runs[name] for name in TRAIN_SITES)
    budgets = [p["guesses"] for p in left["checkpoints"]]
    if budgets != [p["guesses"] for p in right["checkpoints"]]:
        raise ValueError("Cannot combine different checkpoint definitions")
    checkpoints = []
    for a, b in zip(left["checkpoints"], right["checkpoints"]):
        rows = a["scenarios"] + b["scenarios"]
        checkpoints.append({"guesses": a["guesses"], "complete": a["reached"] and b["reached"], "scenarios": rows, "averages": averages(rows)})
    curves = [{p["guesses"]: p for p in run["curve"]} for run in (left, right)]
    average_curve = []
    # Only exact shared sample positions are combined. Never extrapolate or
    # silently interpolate the shorter stream's missing data.
    for number in sorted(set(curves[0]).intersection(curves[1])):
        rows = scenarios("rockyou", curves[0][number]["hits"], left["test_sets"]) + scenarios("000webhost", curves[1][number]["hits"], right["test_sets"])
        average_curve.append({"guesses": number, **averages(rows)})
    official = {p["guesses"]: p for p in checkpoints}
    ranking_ready = left["profile"] == "course" and all(n in official and official[n]["complete"] for n in CHECKPOINTS)
    return {"schema": SCHEMA, "kind": "course_guess_summary", "method": left["method"], "profile": left["profile"], "data_fingerprint": left["data_fingerprint"], "test_sets": left["test_sets"], "runs": runs, "checkpoints": checkpoints, "average_curve": average_curve, "average_curve_rule": "exact shared curve positions only", "ranking_ready": ranking_ready, "ranking_priority_guesses": [10_000_000, 1_000_000, 100_000_000], "ranking_key": [official[n]["averages"]["overall_pct"] for n in (10_000_000, 1_000_000, 100_000_000)] if ranking_ready else None}


def new_output_directory(path):
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Output must be a new or empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_svg(path, title, series):
    """Write a portable sampled success curve; x-axis is log10(guesses)."""
    width, height = 1120, 610
    left, right, top, bottom = 82, 1082, 128, 535
    points = [point for item in series for point in item["points"]]
    maximum_x = max(10, max((p[0] for p in points), default=0))
    maximum_y = min(100, max(5, math.ceil(max((p[1] for p in points), default=0) / 5) * 5))
    log_max = math.log10(maximum_x)
    x = lambda value: left + math.log10(max(1, value)) / log_max * (right - left)
    y = lambda value: bottom - value / maximum_y * (bottom - top)
    palette = ["#1565c0", "#d95f02", "#16834b", "#8e44ad", "#c0392b", "#007f8b", "#785548", "#52606d", "#111111"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">', f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="white"/>', '<g font-family="Arial, sans-serif" fill="#243344">', f'<text x="{left}" y="30" font-size="19">{escape(title)}</text>', '<text x="82" y="52" font-size="12">Sampled cumulative success; duplicate and invalid lines consume guesses</text>']
    for i, item in enumerate(series):
        lx, ly = left + (i % 4) * 255, 76 + (i // 4) * 20
        parts.append(f'<line x1="{lx}" x2="{lx + 20}" y1="{ly}" y2="{ly}" stroke="{palette[i % len(palette)]}" stroke-width="3"/><text x="{lx + 26}" y="{ly + 4}" font-size="11">{escape(item["name"])}</text>')
    for i in range(6):
        value = maximum_y * i / 5
        py = y(value)
        parts.append(f'<line x1="{left}" x2="{right}" y1="{py:.2f}" y2="{py:.2f}" stroke="#e3e8ee"/><text x="{left - 12}" y="{py + 4:.2f}" text-anchor="end" font-size="12">{value:g}%</text>')
    for exponent in range(math.floor(log_max) + 1):
        value = 10 ** exponent
        px = x(value)
        parts.append(f'<line x1="{px:.2f}" x2="{px:.2f}" y1="{top}" y2="{bottom}" stroke="#e3e8ee"/><text x="{px:.2f}" y="{bottom + 24}" text-anchor="middle" font-size="12">1e{exponent}</text>')
    parts.append(f'<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#8190a1"/>')
    for i, item in enumerate(series):
        coordinates = " ".join(f"{x(n):.2f},{y(rate):.2f}" for n, rate in item["points"])
        parts.append(f'<polyline points="{coordinates}" fill="none" stroke="{palette[i % len(palette)]}" stroke-width="2"/>')
    parts += [f'<text x="{(left + right) / 2}" y="592" text-anchor="middle" font-size="13">Guesses (logarithmic scale)</text>', '<text x="22" y="330" transform="rotate(-90 22 330)" text-anchor="middle" font-size="13">Success rate</text>', '</g></svg>']
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def checkpoint_csv(path, points):
    header = ["guesses", "scenario_id", "train_source", "test_source", "setting", "reached", "hits", "targets", "success_rate_pct"]
    # User-provided method names stay in JSON/SVG, not spreadsheet cells.
    rows = ([point["guesses"], row["scenario_id"], row["train_source"], row["test_source"], row["setting"], row["hits"] is not None, row["hits"], row["targets"], row["success_rate_pct"]] for point in points for row in point["scenarios"])
    write_csv(path, header, rows)


def write_run(result, output):
    validate_result(result)
    output = new_output_directory(output)
    write_json(output / "result.json", result)
    checkpoint_csv(output / "checkpoints.csv", result["checkpoints"])
    write_csv(output / "curves.csv", ["guesses"] + [f"{n}_hits" for n in SITES] + [f"{n}_success_pct" for n in SITES] + ["four_scenario_mean_pct"], ([p["guesses"], *p["hits"], *p["success_rates_pct"], p["mean_success_rate_pct"]] for p in result["curve"]))
    series = [{"name": name, "points": [(p["guesses"], p["success_rates_pct"][i]) for p in result["curve"]]} for i, name in enumerate(SITES)]
    series.append({"name": "four-scenario mean", "points": [(p["guesses"], p["mean_success_rate_pct"]) for p in result["curve"]]})
    write_svg(output / "curves.svg", f'{result["method"]}: trained on {result["training_source"]} [{result["profile"]}]', series)


def write_summary(summary, output):
    output = new_output_directory(output)
    write_json(output / "summary.json", summary)
    checkpoint_csv(output / "scenarios.csv", summary["checkpoints"])
    columns = ["overall_pct", "same_site_pct", "cross_site_pct"]
    write_csv(output / "averages.csv", ["guesses", "complete", *columns], ([p["guesses"], p["complete"], *(p["averages"][name] for name in columns)] for p in summary["checkpoints"]))
    write_csv(output / "average_curves.csv", ["guesses", *columns], ([p["guesses"], *(p[name] for name in columns)] for p in summary["average_curve"]))
    series = []
    for source in TRAIN_SITES:
        run = summary["runs"][source]
        for i, name in enumerate(SITES):
            series.append({"name": f'{TRAIN_SITES.index(source) * 4 + i + 1}: {source} -> {name}', "points": [(p["guesses"], p["success_rates_pct"][i]) for p in run["curve"]]})
    write_svg(output / "scenarios.svg", f'{summary["method"]}: eight scenarios [{summary["profile"]}]', series)
    averages_series = [{"name": label, "points": [(p["guesses"], p[name]) for p in summary["average_curve"]]} for name, label in zip(columns, ("eight-scenario mean", "same-site mean", "cross-site mean"))]
    write_svg(output / "averages.svg", f'{summary["method"]}: means [{summary["profile"]}]', averages_series)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate one ordered stream on all four test sets")
    evaluate.add_argument("--method", required=True)
    evaluate.add_argument("--train-source", required=True, choices=TRAIN_SITES)
    evaluate.add_argument("--guesses", required=True, help="Plaintext or .gz file; '-' for binary stdin")
    evaluate.add_argument("--test-dir", type=Path, default=ROOT / "data/ready/test")
    evaluate.add_argument("--manifest", type=Path)
    evaluate.add_argument("--profile", choices=("course", "custom"), default="course")
    evaluate.add_argument("--max-guesses", type=int, default=MAX_BUDGET)
    evaluate.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    evaluate.add_argument("--curve-step", type=int, default=100_000)
    evaluate.add_argument("--progress-every", type=int, default=1_000_000)
    evaluate.add_argument("--output", type=Path, required=True)
    summarize = commands.add_parser("summarize", help="Combine the two training-source results into eight scenarios")
    summarize.add_argument("--results", type=Path, nargs=2, required=True, metavar=("ROCKYOU_JSON", "WEBHOST_JSON"))
    summarize.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            if args.output.exists() and any(args.output.iterdir()):
                raise FileExistsError(f"Output directory is not empty: {args.output}")
            targets = load_targets(args.test_dir, args.profile, args.manifest)
            is_stdin = args.guesses == "-"
            compressed = not is_stdin and args.guesses.lower().endswith(".gz")
            source = "stdin" if is_stdin else str(Path(args.guesses).resolve())
            manager = contextlib.nullcontext(sys.stdin.buffer) if is_stdin else (gzip.open(args.guesses, "rb") if compressed else open(args.guesses, "rb"))
            with manager as stream:
                result = evaluate_stream(stream, targets, method=args.method, training_source=args.train_source, max_guesses=args.max_guesses, checkpoints=args.checkpoints, curve_step=args.curve_step, progress_every=args.progress_every, input_info={"source": source, "compression": "gzip" if compressed else "none"})
            write_run(result, args.output)
            print(json.dumps({"output": str(args.output.resolve()), "guesses_evaluated": result["input"]["guesses_evaluated"], "invalid_guesses": result["input"]["invalid_guesses"], "course_complete": result["course_complete"], "guesses_per_second": round(result["input"]["guesses_per_second"])}, ensure_ascii=False))
        else:
            runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
            summary = combine_results(*runs)
            summary["result_files"] = [str(path.resolve()) for path in args.results]
            write_summary(summary, args.output)
            print(json.dumps({"output": str(args.output.resolve()), "ranking_ready": summary["ranking_ready"], "ranking_key": summary["ranking_key"]}, ensure_ascii=False))
    except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Evaluation error: {error}\n")


if __name__ == "__main__":
    main()
