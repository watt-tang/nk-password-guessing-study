from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .adapters import load_rfguess_backend
from .calibration import calibrate_rank_density
from .lookup import ExpertLookup, load_candidate_streams
from .progress import NullProgressReporter, ProgressReporter
from .rfguess_proposal import RFGuessProposalModule
from .types import Candidate, ExpertStream, FusionParameters, stream_from_records


TESTS = ("rockyou", "000webhost", "taobao", "libero")
SOURCES = ("rockyou", "000webhost")
BUDGETS = (1_000_000, 10_000_000, 100_000_000)
SCENARIOS = {(source, test): index + 1 for index, (source, test) in enumerate((
    (source, test) for source in SOURCES for test in TESTS
))}


@dataclass
class Proposal:
    name: str
    scores: np.ndarray
    weights: np.ndarray
    sample_count: int
    repeat_rate_pct: float
    ess: float


def load_tests(data_dir: Path, limit: int | None = None) -> dict[str, list[str]]:
    return {name: (data_dir / "test" / f"{name}_test.txt").read_text(encoding="utf-8").splitlines()[:limit] if limit else (data_dir / "test" / f"{name}_test.txt").read_text(encoding="utf-8").splitlines() for name in TESTS}


def rank_from_logprobs(sample_logps: np.ndarray, query_logps: np.ndarray) -> np.ndarray:
    ordered = np.sort(sample_logps)[::-1]
    inverse = np.exp(-ordered)
    cumulative = np.concatenate(([0.0], np.cumsum(inverse)))
    positions = np.searchsorted(-ordered, -query_logps, side="left")
    return 1.0 + cumulative[positions] / max(1, len(sample_logps))


def _repeat_rate(values: list[str]) -> float:
    if not values:
        return 0.0
    return 100.0 * (1.0 - len(set(values)) / len(values))


def _proposal_stats(weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    return total * total / max(1e-300, float(np.sum(weights * weights)))


def _ranked_weight_table(scores: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    prefix = np.concatenate(([0.0], np.cumsum(weights[order])))
    return sorted_scores, prefix


def _mass_above(table: tuple[np.ndarray, np.ndarray], threshold: float) -> float:
    scores, prefix = table
    position = int(np.searchsorted(-scores, -threshold, side="left"))
    return float(prefix[position])


def contribution_ess(proposals: list[Proposal], proposal_weights: dict[str, float],
                     thresholds: np.ndarray) -> np.ndarray:
    """ESS of the *rank-count contributions* for each query threshold.

    Unconditional ESS of 1/Q over the entire password universe is often near
    one even when the high-score rank region is well sampled. Conversely,
    zero active contributions must not be reported as a confident estimate.
    This diagnostic does not clip weights or change the estimator.
    """
    thresholds = np.asarray(thresholds, dtype=np.float64)
    sums = np.zeros(len(thresholds), dtype=np.float64)
    squares = np.zeros(len(thresholds), dtype=np.float64)
    for proposal in proposals:
        factor = proposal_weights.get(proposal.name, 0.0) / max(1, proposal.sample_count)
        order = np.argsort(-proposal.scores, kind="mergesort")
        ordered = proposal.scores[order]
        weighted = factor * proposal.weights[order]
        prefix = np.concatenate(([0.0], np.cumsum(weighted)))
        prefix_sq = np.concatenate(([0.0], np.cumsum(weighted * weighted)))
        positions = np.searchsorted(-ordered, -thresholds, side="left")
        sums += prefix[positions]
        squares += prefix_sq[positions]
    return np.divide(sums * sums, squares, out=np.zeros_like(sums),
                     where=squares > 0)


def _calibration_for_rf(module, classifier, proxy: list[str], sample_logps: np.ndarray, *, source: str, bins: int, min_bucket_size: int):
    proxy_logps = np.asarray(module.batch_password_logprobs(classifier, proxy), dtype=np.float64)
    proxy_ranks = rank_from_logprobs(sample_logps, proxy_logps)
    # ``stream_from_records`` intentionally renumbers a stream after sorting.
    # RFGuess proxy ranks are already measured in the full MC rank universe,
    # so preserve those numerical ranks instead of collapsing them to 1..N.
    records = [Candidate(candidate, float(rank), "RFGuess", source, max(1, int(round(rank)))) for candidate, rank in zip(proxy, proxy_ranks)]
    pseudo = ExpertStream("RFGuess", source, records)
    return calibrate_rank_density(pseudo, proxy, bins=bins, min_bucket_size=min_bucket_size, rank_universe_size=len(sample_logps))


def _score_candidate(candidate: str, lookup: ExpertLookup, calibrations: dict, expert_names: list[str], params: FusionParameters, rf_rank: float, rf_logp: float | None = None) -> tuple[float, str, list[str]]:
    q_rf = calibrations["RFGuess"].q(int(max(1, round(rf_rank))))
    complement_values: list[tuple[str, float]] = []
    statuses: list[str] = []
    for name in expert_names:
        if name == "RFGuess":
            continue
        result = lookup.query(name, candidate)
        if not result.available:
            statuses.append(f"{name}:missing_expert")
        elif not result.candidate_found:
            statuses.append(f"{name}:not_in_candidate_prefix")
        else:
            complement_values.append((name, calibrations[name].q(int(result.rank))))
    if complement_values:
        weights = {name: params.complement_weights.get(name, 1.0) for name, _ in complement_values}
        total = sum(weights.values())
        q_comp = sum(weights[name] * value for name, value in complement_values) / max(total, 1e-12)
        mode = "partial_available_experts" if statuses else "complete_available_experts"
    else:
        q_comp = None
        mode = "rf_only_fallback"
        statuses.append("complement:unavailable_for_candidate")
    if q_comp is None:
        return q_rf, mode, statuses
    consensus = (max(q_rf, 0.0) ** params.beta) * (max(q_comp, 0.0) ** (1.0 - params.beta))
    return params.w_rf * q_rf + (1.0 - params.w_rf) * q_comp + params.lambda_ * consensus, mode, statuses


def _mixture_inverse_density(candidate: str, rf_logp: float, streams: dict, expert_names: list[str], proposal_weights: dict[str, float]) -> float:
    density = proposal_weights.get("RFGuess", 0.0) * math.exp(float(rf_logp))
    for name in expert_names:
        if name == "RFGuess" or name not in streams:
            continue
        if candidate in streams[name].rank:
            density += proposal_weights.get(name, 0.0) / max(1, len(streams[name].records))
    return 1.0 / max(density, 1e-300)


def _sample_stream_proposal(stream, streams, lookup, calibrations, expert_names, params, rf_module, classifier, rf_sample_logps, rng, sample_size, expert_name):
    count = len(stream.records)
    indices = rng.randint(0, count, size=sample_size)
    candidates = [stream.records[int(index)].candidate for index in indices]
    rf_logps = np.asarray(rf_module.batch_password_logprobs(classifier, candidates), dtype=np.float64)
    rf_ranks = rank_from_logprobs(rf_sample_logps, rf_logps)
    scores = np.empty(sample_size, dtype=np.float64)
    for index, (candidate, rank, logp) in enumerate(zip(candidates, rf_ranks, rf_logps)):
        lookup.set_rf_rank(candidate, float(rank))
        scores[index] = _score_candidate(candidate, lookup, calibrations, expert_names, params, float(rank), float(logp))[0]
    weights = np.asarray([_mixture_inverse_density(candidate, float(logp), streams, expert_names, params.proposal_weights) for candidate, logp in zip(candidates, rf_logps)], dtype=np.float64)
    return Proposal(expert_name, scores, weights, sample_size, _repeat_rate(candidates), _proposal_stats(weights))


def _sample_rf_proposal(samples, sample_logps, streams, lookup, calibrations, expert_names, params):
    ranks = rank_from_logprobs(np.asarray(sample_logps), np.asarray(sample_logps))
    scores = np.empty(len(samples), dtype=np.float64)
    modes: dict[str, int] = {}
    for index, (candidate, rank, logp) in enumerate(zip(samples, ranks, sample_logps)):
        lookup.set_rf_rank(candidate, float(rank))
        score, mode, _statuses = _score_candidate(candidate, lookup, calibrations, expert_names, params, float(rank), float(logp))
        scores[index] = score
        modes[mode] = modes.get(mode, 0) + 1
    weights = np.asarray([_mixture_inverse_density(candidate, float(logp), streams, expert_names, params.proposal_weights) for candidate, logp in zip(samples, sample_logps)], dtype=np.float64)
    return Proposal("RFGuess", scores, weights, len(samples), _repeat_rate(samples), _proposal_stats(weights)), modes


def _estimate_test_rates(test_candidates, test_rf_ranks, lookup, calibrations, expert_names, params, proposals, sample_size, seed, *, with_ess=False):
    thresholds = np.empty(len(test_candidates), dtype=np.float64)
    query_modes: dict[str, int] = {}
    for index, (candidate, rank) in enumerate(zip(test_candidates, test_rf_ranks)):
        score, mode, _statuses = _score_candidate(candidate, lookup, calibrations, expert_names, params, float(rank))
        thresholds[index] = score
        query_modes[mode] = query_modes.get(mode, 0) + 1
    tables = [(proposal, _ranked_weight_table(proposal.scores, proposal.weights)) for proposal in proposals]
    estimated_ranks = np.ones(len(test_candidates), dtype=np.float64)
    for index, threshold in enumerate(thresholds):
        estimated_ranks[index] += sum(params.proposal_weights.get(proposal.name, 0.0) * _mass_above(table, float(threshold)) / max(1, proposal.sample_count) for proposal, table in tables)
    rates = {budget: float(np.mean(estimated_ranks <= budget) * 100.0) for budget in BUDGETS}
    if with_ess:
        ess = contribution_ess(proposals, params.proposal_weights, thresholds)
        diagnostics = {"rank_contribution_ess_median": float(np.median(ess)),
                       "rank_contribution_ess_p10": float(np.percentile(ess, 10)),
                       "rank_contribution_ess_min": float(np.min(ess)),
                       "zero_contribution_queries": int(np.count_nonzero(ess == 0))}
        return rates, estimated_ranks, query_modes, diagnostics
    return rates, estimated_ranks, query_modes


def run_source_seed(source: str, config: dict, source_cfg: dict, data_dir: Path, seed: int, sample_size: int, expert_names: list[str], streams: dict, missing: dict, proxy_limit: int, test_limit: int | None, backend=None, progress=None) -> tuple[list[dict], dict]:
    started = time.perf_counter()
    progress = progress or NullProgressReporter()
    scope = f"{source} seed={seed}"
    rf_spec = next(spec for spec in source_cfg.get("experts", []) if spec.get("name") == "RFGuess")
    model_path = Path(rf_spec["model_path"])
    if backend is None:
        with progress.stage(f"{scope} load RFGuess model"):
            backend = load_rfguess_backend(model_path, rf_spec["code_dir"])
    raw_module, classifier, _meta = backend
    module = RFGuessProposalModule(raw_module, max_len=int(rf_spec.get("max_len", 32)),
        chunk_size=int(config.get("mc", {}).get("rf_logp_candidate_chunk", 2048)))
    if hasattr(classifier, "n_jobs"):
        classifier.n_jobs = int(config.get("mc", {}).get("rf_predict_n_jobs", 4))
    with progress.stage(f"{scope} load test/proxy records"):
        tests = load_tests(data_dir, test_limit)
        proxy_path = data_dir / "train" / f"{source}_train.txt"
        proxy = proxy_path.read_text(encoding="utf-8").splitlines()[:proxy_limit]
    rng = np.random.RandomState(seed)
    with progress.stage(f"{scope} RFGuess sample+aligned logQ n={sample_size}"):
        samples, sample_logps = module.sample_batch(classifier, sample_size, rng_seed=seed)
    calibration_cfg = config.get("calibration", {})
    with progress.stage(f"{scope} proxy rank calibration"):
        calibrations = {"RFGuess": _calibration_for_rf(module, classifier, proxy, np.asarray(sample_logps), source=source, bins=int(calibration_cfg.get("bins", 32)), min_bucket_size=int(calibration_cfg.get("min_bucket_size", 25)))}
        for name, stream in streams.items():
            calibrations[name] = calibrate_rank_density(stream, proxy, bins=int(calibration_cfg.get("bins", 32)), min_bucket_size=int(calibration_cfg.get("min_bucket_size", 25)))
    test_ranks = {}
    for test_name, candidates in tests.items():
        with progress.stage(f"{scope} RFGuess test logQ/ranks test={test_name} n={len(candidates)}"):
            test_logps = np.asarray(module.batch_password_logprobs(classifier, candidates), dtype=np.float64)
            test_ranks[test_name] = rank_from_logprobs(np.asarray(sample_logps), test_logps)
    params_raw = config.get("fusion", {})
    params = FusionParameters(float(params_raw.get("w_rf", 0.8)), float(params_raw.get("lambda", 0.1)), float(params_raw.get("beta", 0.7)), {name: float(params_raw.get("complement_weights", {}).get(name, 1.0)) for name in streams}, float(params_raw.get("ema_alpha", 0.05)))
    params.validate()
    rows: list[dict] = []
    overlap_rows: list[dict] = []
    diagnostics: dict = {"source": source, "seed": seed, "sample_count": sample_size, "missing_experts": missing, "configs": {}}
    config_sets = [("RFGuess+Open-Vocab", ["RFGuess", "Open-Vocab Markov-PCFG"]), ("RFGuess+Open-Vocab+LearnedAffix", ["RFGuess", "Open-Vocab Markov-PCFG", "LearnedAffix"])]
    for config_name, names in config_sets:
        available_names = [name for name in names if name == "RFGuess" or name in streams]
        config_missing = {name: missing[name] for name in names if name != "RFGuess" and name not in streams}
        rf_proposal_weight = float(config.get("mc", {}).get("rf_proposal_weight", 0.7))
        proposal_weights = {"RFGuess": rf_proposal_weight}
        complement = [name for name in available_names if name != "RFGuess"]
        for name in complement:
            proposal_weights[name] = (1.0 - rf_proposal_weight) / len(complement)
        params_config = FusionParameters(params.w_rf, params.lambda_, params.beta, params.complement_weights, params.ema_alpha, proposal_weights)
        lookup = ExpertLookup(source, rf_module=module, rf_classifier=classifier, streams=streams, missing=missing, calibrations=calibrations)
        with progress.stage(f"{scope} {config_name} score RFGuess proposal n={len(samples)}"):
            rf_proposal, rf_modes = _sample_rf_proposal(samples, sample_logps, streams, lookup, calibrations, available_names, params_config)
        proposals = [rf_proposal]
        for name in complement:
            with progress.stage(f"{scope} {config_name} sample+score {name} n={sample_size}"):
                proposals.append(_sample_stream_proposal(streams[name], streams, lookup, calibrations, available_names, params_config, module, classifier, np.asarray(sample_logps), rng, sample_size, name))
        diagnostics["configs"][config_name] = {"missing": config_missing, "adapter_availability": lookup.availability_report(), "proposal_weights": proposal_weights, "rf_fallback_modes": rf_modes, "proposals": {p.name: {"repeat_rate_pct": p.repeat_rate_pct, "ess": p.ess} for p in proposals}}
        for test_name, candidates in tests.items():
            with progress.stage(f"{scope} {config_name} fused ranks test={test_name} n={len(candidates)}"):
                rates, estimated_ranks, query_modes, ess_diag = _estimate_test_rates(candidates, test_ranks[test_name], lookup, calibrations, available_names, params_config, proposals, sample_size, seed, with_ess=True)
            diagnostics["configs"][config_name].setdefault("query_modes", {})[test_name] = query_modes
            diagnostics["configs"][config_name].setdefault("rank_contribution_ess", {})[test_name] = ess_diag
            for budget, rate in rates.items():
                rows.append({"method": "MC_estimate", "row_type": "seed", "configuration": config_name, "model": "RFG-UCEM", "train_source": source, "test_source": test_name, "scenario": SCENARIOS[source, test_name], "budget": budget, "seed": seed, "mc_sample_size": sample_size, "success_rate_pct": rate, "mean_success_rate_pct": "", "sd_seed_pp": "", "mc_se_pp": "", "ci95_low_pct": "", "ci95_high_pct": "", "proposal_weights": json.dumps(proposal_weights, sort_keys=True), "missing_experts": json.dumps(config_missing, ensure_ascii=False, sort_keys=True), "query_mode": "candidate_stream_partial_with_rf_fallback", "effective_sample_size": min(p.ess for p in proposals), "rf_fallback_sample_pct": 100.0 * rf_modes.get("rf_only_fallback", 0) / max(1, sample_size), "test_query_partial_pct": 100.0 * (1.0 - query_modes.get("complete_available_experts", 0) / max(1, len(candidates)))})
                baseline_hit = np.asarray(test_ranks[test_name]) <= budget
                fusion_hit = np.asarray(estimated_ranks) <= budget
                both = int(np.count_nonzero(baseline_hit & fusion_hit))
                rf_only = int(np.count_nonzero(baseline_hit & ~fusion_hit))
                fusion_only = int(np.count_nonzero(~baseline_hit & fusion_hit))
                union = int(np.count_nonzero(baseline_hit | fusion_hit))
                total = max(1, len(candidates))
                overlap_rows.append({"method": "MC_estimate", "row_type": "seed", "configuration": config_name, "train_source": source, "test_source": test_name, "scenario": SCENARIOS[source, test_name], "budget": budget, "seed": seed, "mc_sample_size": sample_size, "rfguess_hit_pct": 100.0 * int(np.count_nonzero(baseline_hit)) / total, "fusion_hit_pct": 100.0 * int(np.count_nonzero(fusion_hit)) / total, "rf_only_pct": 100.0 * rf_only / total, "fusion_only_pct": 100.0 * fusion_only / total, "both_hit_pct": 100.0 * both / total, "union_hit_pct": 100.0 * union / total, "union_upper_bound_pct": min(100.0, 100.0 * (int(np.count_nonzero(baseline_hit)) + int(np.count_nonzero(fusion_hit))) / total), "repeat_hit_ratio_pct": 100.0 * both / max(1, union)})

    # The RFGuess-only baseline is evaluated from exactly the same sampled
    # log-probabilities and test queries.  The archived 15.148% point remains
    # a historical reference, but is not substituted for this matched MC run.
    baseline_ess = _proposal_stats(np.exp(-np.asarray(sample_logps, dtype=np.float64)))
    baseline_rows: list[dict] = []
    for test_name, candidates in tests.items():
        ranks = np.asarray(test_ranks[test_name])
        for budget in BUDGETS:
            baseline_rows.append({"method": "MC_estimate", "row_type": "seed", "configuration": "RFGuess", "model": "RFGuess", "train_source": source, "test_source": test_name, "scenario": SCENARIOS[source, test_name], "budget": budget, "seed": seed, "mc_sample_size": sample_size, "success_rate_pct": float(np.mean(ranks <= budget) * 100.0), "mean_success_rate_pct": "", "sd_seed_pp": "", "mc_se_pp": "", "ci95_low_pct": "", "ci95_high_pct": "", "proposal_weights": json.dumps({"RFGuess": 1.0}), "missing_experts": "{}", "query_mode": "model_query", "effective_sample_size": baseline_ess, "rf_fallback_sample_pct": 0.0, "test_query_partial_pct": 0.0})
    rows = baseline_rows + rows
    diagnostics["overlap_rows"] = overlap_rows
    diagnostics["baseline_ess"] = baseline_ess
    diagnostics["elapsed_seconds"] = time.perf_counter() - started
    return rows, diagnostics


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Different rows intentionally carry seed-level diagnostics and aggregate
    # diagnostics.  Use the union of their fields so a later aggregate row
    # cannot silently discard (or fail on) a diagnostic column.
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(config_path: Path, *, data_dir: Path, output_dir: Path, sample_size: int, seeds: tuple[int, ...], proxy_limit: int = 5000, test_limit: int | None = None, progress_interval: float = 30.0, show_progress: bool = True) -> dict:
    started = time.perf_counter()
    progress = ProgressReporter(progress_interval) if show_progress else NullProgressReporter()
    progress.message(f"MC_estimate START sources={len(SOURCES)} seeds={len(seeds)} samples_per_proposal={sample_size} test_limit={test_limit}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    all_rows: list[dict] = []
    all_overlap_rows: list[dict] = []
    runtime = {"method": "MC_estimate", "sample_size": sample_size, "seeds": list(seeds), "proxy_limit": proxy_limit, "test_limit": test_limit,
               "rf_proposal_density": "candidate_aligned_rescore; END for lengths <32, forced prefix at length 32",
               "ess_note": "Global inverse-density ESS can remain near one; rank-contribution ESS is query-threshold-specific and does not change estimator variance by itself.",
               "configs": {}, "sources": {}}
    completed_runs = 0
    total_runs = len(SOURCES) * len(seeds)
    for source_index, source in enumerate(SOURCES, 1):
        source_cfg = config["sources"][source]
        specs = source_cfg.get("experts", [])
        with progress.stage(f"source={source} [{source_index}/{len(SOURCES)}] load candidate streams/index"):
            streams, missing = load_candidate_streams(source, specs, config_path.parents[2], int(config.get("mc", {}).get("candidate_limit", 1_000_000)))
        source_rows = []
        source_diag = {"missing_experts": missing, "stream_sizes": {name: len(stream) for name, stream in streams.items()}}
        # Keep one frozen backend for the three seeds of a source.  This is a
        # cache only: the model is never updated and each seed still calls the
        # original sample_batch independently.
        rf_spec = next(spec for spec in source_cfg.get("experts", []) if spec.get("name") == "RFGuess")
        with progress.stage(f"source={source} [{source_index}/{len(SOURCES)}] load frozen RFGuess model"):
            backend = load_rfguess_backend(Path(rf_spec["model_path"]), rf_spec["code_dir"])
        for seed_index, seed in enumerate(seeds, 1):
            progress.message(f"RUN source={source} [{source_index}/{len(SOURCES)}] seed={seed} [{seed_index}/{len(seeds)}] completed={completed_runs}/{total_runs}")
            rows, diagnostics = run_source_seed(source, config, source_cfg, data_dir, seed, sample_size, ["RFGuess", *streams], streams, missing, proxy_limit, test_limit, backend=backend, progress=progress)
            source_rows.extend(rows)
            all_overlap_rows.extend(diagnostics.get("overlap_rows", []))
            source_diag.setdefault("seeds", {})[str(seed)] = diagnostics
            completed_runs += 1
            progress.message(f"DONE source={source} seed={seed} completed={completed_runs}/{total_runs} elapsed={diagnostics['elapsed_seconds']:.1f}s")
        all_rows.extend(source_rows)
        source_diag["elapsed_seconds"] = sum(float(item.get("elapsed_seconds", 0.0)) for item in source_diag.get("seeds", {}).values())
        runtime["sources"][source] = source_diag
    # Add seed aggregation explicitly.  The confidence interval below is the
    # across-seed interval; it is deliberately not presented as an exact
    # independent Bernoulli interval because the same test targets are reused.
    metric_seed_rows = [row for row in all_rows if row.get("row_type") == "seed"]
    metric_aggregate_rows: list[dict] = []
    metric_keys = sorted({(row["configuration"], row["train_source"], row["test_source"], row["budget"]) for row in metric_seed_rows})
    for configuration, source, test, budget in metric_keys:
        selected = [row for row in metric_seed_rows if row["configuration"] == configuration and row["train_source"] == source and row["test_source"] == test and row["budget"] == budget]
        values = np.asarray([float(row["success_rate_pct"]) for row in selected], dtype=np.float64)
        mean = float(np.mean(values)); sd = float(np.std(values, ddof=1)) if len(values) >= 2 else 0.0
        se = sd / math.sqrt(len(values)) if values.size else 0.0
        metric_aggregate_rows.append({"method": "MC_estimate", "row_type": "aggregate", "configuration": configuration, "model": selected[0].get("model", "RFG-UCEM"), "train_source": source, "test_source": test, "scenario": SCENARIOS[source, test], "budget": budget, "seed": "MEAN", "mc_sample_size": sample_size, "success_rate_pct": mean, "mean_success_rate_pct": mean, "sd_seed_pp": sd, "mc_se_pp": se, "ci95_low_pct": max(0.0, mean - 1.96 * se), "ci95_high_pct": min(100.0, mean + 1.96 * se), "proposal_weights": selected[0].get("proposal_weights", ""), "missing_experts": selected[0].get("missing_experts", "{}"), "query_mode": selected[0].get("query_mode", ""), "effective_sample_size": float(np.mean([float(row.get("effective_sample_size", 0.0)) for row in selected])), "rf_fallback_sample_pct": float(np.mean([float(row.get("rf_fallback_sample_pct", 0.0)) for row in selected])), "test_query_partial_pct": float(np.mean([float(row.get("test_query_partial_pct", 0.0)) for row in selected]))})
    with progress.stage("write metrics_mc.csv"):
        write_csv(output_dir / "metrics_mc.csv", all_rows + metric_aggregate_rows)
    comparison: list[dict] = []
    historical = config.get("historical_rfguess_metrics", "git:origin/zhanglutong:reports/member_E/metrics.csv")
    # Compare each configuration with the matched RFGuess MC baseline.  The
    # archived report is retained as a separate historical reference only.
    baseline: dict[tuple[str, str, int], float] = {}
    if str(historical).startswith("git:"):
        _prefix, revision, relative = str(historical).split(":", 2)
        text = __import__("subprocess").check_output(["git", "show", f"{revision}:{relative}"], cwd=config_path.parents[2]).decode("utf-8-sig")
        reader = csv.DictReader(text.splitlines())
        for row in reader:
            baseline[row["train_source"], row["test_source"], int(row["budget"])] = float(row["success_rate_pct"])
    config_names = sorted({row["configuration"] for row in metric_seed_rows})
    mc_baseline = {(row["train_source"], row["test_source"], int(row["budget"])): [] for row in metric_seed_rows if row["configuration"] == "RFGuess"}
    for row in metric_seed_rows:
        if row["configuration"] == "RFGuess":
            mc_baseline.setdefault((row["train_source"], row["test_source"], int(row["budget"])), []).append(float(row["success_rate_pct"]))
    comparison_seed_rows: list[dict] = []
    for name in config_names:
        for source in SOURCES:
            for test in TESTS:
                for budget in BUDGETS:
                    selected = [float(row["success_rate_pct"]) for row in metric_seed_rows if row["configuration"] == name and row["train_source"] == source and row["test_source"] == test and row["budget"] == budget]
                    if not selected:
                        continue
                    avg = float(np.mean(selected)); sd = float(np.std(selected, ddof=1)) if len(selected) >= 2 else 0.0
                    reference_values = mc_baseline.get((source, test, budget), [baseline[source, test, budget]])
                    reference = float(np.mean(reference_values))
                    comparison_seed_rows.append({"method": "MC_estimate", "row_type": "aggregate", "configuration": name, "train_source": source, "test_source": test, "scenario": SCENARIOS[source, test], "budget": budget, "rfguess_reference_pct": reference, "rfguess_historical_pct": baseline.get((source, test, budget), ""), "rfg_ucem_mean_pct": avg, "delta_pp": avg - reference, "seed_sd_pp": sd, "mc_se_pp": sd / math.sqrt(len(selected)), "ci95_low_delta_pp": (avg - reference) - 1.96 * sd / math.sqrt(len(selected)), "ci95_high_delta_pp": (avg - reference) + 1.96 * sd / math.sqrt(len(selected)), "seed_count": len(selected)})
    comparison.extend(comparison_seed_rows)
    for name in config_names:
        for budget in BUDGETS:
            for metric, scenarios in (("eight_scenario_mean", range(1, 9)), ("same_site_mean", (1, 6)), ("cross_site_mean", (2, 3, 4, 5, 7, 8))):
                selected = [row for row in comparison_seed_rows if row["configuration"] == name and row["budget"] == budget and row["scenario"] in scenarios]
                if not selected:
                    continue
                rf_mean = float(np.mean([row["rfguess_reference_pct"] for row in selected]))
                uc_mean = float(np.mean([row["rfg_ucem_mean_pct"] for row in selected]))
                deltas = np.asarray([row["delta_pp"] for row in selected], dtype=np.float64)
                comparison.append({"method": "MC_estimate", "row_type": "aggregate", "configuration": name, "train_source": "ALL", "test_source": "ALL", "scenario": metric, "budget": budget, "rfguess_reference_pct": rf_mean, "rfguess_historical_pct": "", "rfg_ucem_mean_pct": uc_mean, "delta_pp": uc_mean - rf_mean, "seed_sd_pp": float(np.mean([row["seed_sd_pp"] for row in selected])), "mc_se_pp": float(np.std(deltas, ddof=1) / math.sqrt(len(deltas))) if len(deltas) >= 2 else 0.0, "ci95_low_delta_pp": uc_mean - rf_mean - 1.96 * (float(np.std(deltas, ddof=1)) / math.sqrt(len(deltas)) if len(deltas) >= 2 else 0.0), "ci95_high_delta_pp": uc_mean - rf_mean + 1.96 * (float(np.std(deltas, ddof=1)) / math.sqrt(len(deltas)) if len(deltas) >= 2 else 0.0), "seed_count": len(seeds)})
    with progress.stage("write comparison_mc.csv"):
        write_csv(output_dir / "comparison_mc.csv", comparison)

    # Overlap is computed from the same MC-derived rank thresholds.  It is
    # not a physical-set intersection: every percentage is explicitly an
    # MC_estimate and the union upper bound is min(100, rf + fusion).
    overlap_aggregate_rows: list[dict] = []
    overlap_keys = sorted({(row["configuration"], row["train_source"], row["test_source"], row["budget"]) for row in all_overlap_rows})
    overlap_fields = ("rfguess_hit_pct", "fusion_hit_pct", "rf_only_pct", "fusion_only_pct", "both_hit_pct", "union_hit_pct", "union_upper_bound_pct", "repeat_hit_ratio_pct")
    for configuration, source, test, budget in overlap_keys:
        selected = [row for row in all_overlap_rows if row["configuration"] == configuration and row["train_source"] == source and row["test_source"] == test and row["budget"] == budget]
        aggregate = {"method": "MC_estimate", "row_type": "aggregate", "configuration": configuration, "train_source": source, "test_source": test, "scenario": SCENARIOS[source, test], "budget": budget, "seed": "MEAN", "mc_sample_size": sample_size}
        for field in overlap_fields:
            values = np.asarray([float(row[field]) for row in selected], dtype=np.float64)
            mean = float(np.mean(values)); sd = float(np.std(values, ddof=1)) if len(values) >= 2 else 0.0
            aggregate[field] = mean
            aggregate[field + "_sd_seed_pp"] = sd
        overlap_aggregate_rows.append(aggregate)
    with progress.stage("write overlap_mc.csv"):
        write_csv(output_dir / "overlap_mc.csv", all_overlap_rows + overlap_aggregate_rows)
    runtime["output_note"] = "MC importance reweighting with candidate-stream partial queries; not direct enumeration."
    runtime["elapsed_seconds"] = time.perf_counter() - started
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "runtime_mc.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    ten = [row for row in comparison if row["budget"] == 10_000_000 and row["scenario"] == "eight_scenario_mean"]
    lines = ["# RFG-UCEM MC 融合估计", "", f"所有结果标记为 `MC_estimate`，不是物理序列直接枚举。本次运行 sample_size={sample_size}、seeds={list(seeds)}、proxy_limit={proxy_limit}、test_limit={test_limit!r}。RFGuess proposal、重要性权重和原始 MC 核心复用 zhanglutong 实现；补充专家使用已绑定候选流的均匀 rank proposal。", "", "## 10M 八场景平均"]
    for name in config_names:
        selected = [row for row in ten if row["configuration"] == name]
        if not selected:
            continue
        row = selected[0]
        lines.append(f"- {name}: 平均相对匹配 RFGuess MC 基线差值 {float(row['delta_pp']):+.6f} pp；seed SD {float(row['seed_sd_pp']):.6f} pp；95% seed CI [{float(row['ci95_low_delta_pp']):+.6f}, {float(row['ci95_high_delta_pp']):+.6f}] pp")
    matched_baseline = [row for row in ten if row["configuration"] == "RFGuess"]
    matched_text = f"{matched_baseline[0]['rfg_ucem_mean_pct']:.6f}%" if matched_baseline else "未运行"
    lines += ["", "## 历史基线", "", f"- origin/zhanglutong `member_E/metrics.csv` 的旧 RFGuess 10M 八场景平均为 15.148%；该历史值使用未对齐的 sample_batch logP，不可与修正后的 {matched_text} 直接作同口径显著性比较。", "- 所有当前输出均为 MC 估计；测试子集和训练来源请见 runtime_mc.json。"]
    lines += ["", "## 有效样本量", "", "- 重要性权重使用按候选重新批量查分的对齐 logQ；长度 32 的强制结束样本采用前缀概率。", "- runtime_mc.json 同时记录全空间逆密度权重 ESS 和逐测试阈值的排名贡献 ESS。全空间 ESS 接近 1 时，不得以单次运行宣称稳定优势；重新标注 ESS 不等于提高它。"]
    lines += ["", "## 缺失与局限", "", "- PassLLM、Improved Markov、PCFG-Weir/Struct10/BPE、OMEN4 当前标记为 missing，不参与补充 proposal。", "- Open-Vocab 和 LearnedAffix 只能对候选流内口令查 rank；未出现在已加载前缀时使用显式 RF-only fallback，不把未查到当作 q=0。", "- 该估计依赖候选流 proposal 支持，不能宣称等价于完整融合物理序列。", "- 最终提交仍需真实去重物理序列直接枚举。"]
    (output_dir / "analysis_mc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    progress.message(f"MC_estimate DONE completed={completed_runs}/{total_runs} elapsed={time.perf_counter() - started:.1f}s output={output_dir}")
    return {"method": "MC_estimate", "metrics_rows": len(all_rows), "comparison_rows": len(comparison), "configs": config_names}
