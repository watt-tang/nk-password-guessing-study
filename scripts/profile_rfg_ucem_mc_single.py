"""Profile the existing single-config partial RFG-UCEM MC pipeline.

This is a smoke profiler, not a real enumeration or a replacement for the
original evaluator.  No RFGuess-only or Open-Vocab-only run is performed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.rfg_ucem import mc_fusion as M
from models.rfg_ucem.adapters import load_rfguess_backend
from models.rfg_ucem.calibration import calibrate_rank_density
from models.rfg_ucem.lookup import ExpertLookup, load_candidate_streams
from models.rfg_ucem.rfguess_proposal import RFGuessProposalModule
from models.rfg_ucem.types import FusionParameters

CONFIG_NAME = "RFGuess+Open-Vocab+LearnedAffix"
EXPERTS = ("Open-Vocab Markov-PCFG", "LearnedAffix")


class TimedModule:
    def __init__(self, module, substage):
        self.module = module
        self.substage = substage

    def sample_batch(self, *args, **kwargs):
        return self.module.sample_batch(*args, **kwargs)

    def batch_password_logprobs(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self.module.batch_password_logprobs(*args, **kwargs)
        finally:
            self.substage["rf_logp_batch"] += time.perf_counter() - start

    def __getattr__(self, key):
        return getattr(self.module, key)


def _timed_lookup(lookup, substage):
    original = lookup.query

    def query(name, candidate):
        start = time.perf_counter()
        try:
            return original(name, candidate)
        finally:
            if name in EXPERTS:
                substage[name + "_lookup"] += time.perf_counter() - start
            else:
                substage["missing_adapter"] += time.perf_counter() - start

    lookup.query = query
    return lookup


def _fast_rates(candidates, ranks, lookup, calibrations, names, params, tables):
    # Identical strict '>' comparison and identical component weighting to the
    # original _mass_above loop. Tables are built once per source, not once
    # per test set. No proposal or importance weight is changed.
    thresholds = np.empty(len(candidates), dtype=np.float64)
    modes = {}
    for i, (candidate, rank) in enumerate(zip(candidates, ranks)):
        score, mode, _ = M._score_candidate(candidate, lookup, calibrations, names, params, float(rank))
        thresholds[i] = score
        modes[mode] = modes.get(mode, 0) + 1
    estimated = np.ones(len(candidates), dtype=np.float64)
    for proposal, (ordered, prefix) in tables:
        indices = np.searchsorted(-ordered, -thresholds, side="left")
        estimated += params.proposal_weights[proposal.name] * prefix[indices] / proposal.sample_count
    return {b: float(np.mean(estimated <= b) * 100) for b in M.BUDGETS}, estimated, modes


def run(args):
    cfg_path = args.config.resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    all_rows, profiles = [], {}
    total_start = time.perf_counter()
    for source in M.SOURCES:
        stage, sub = {}, {"rf_logp_batch": 0.0, "Open-Vocab Markov-PCFG_lookup": 0.0,
                          "LearnedAffix_lookup": 0.0, "missing_adapter": 0.0}
        def measure(label, function, *a, **kw):
            start = time.perf_counter()
            result = function(*a, **kw)
            stage[label] = stage.get(label, 0.0) + time.perf_counter() - start
            return result

        specs = cfg["sources"][source]["experts"]
        streams, missing = measure("candidate_stream_load", load_candidate_streams, source, specs,
                                   cfg_path.parents[2], int(cfg["mc"].get("candidate_limit", 1_000_000)))
        if any(name not in streams for name in EXPERTS):
            raise RuntimeError(f"{source}: required candidate stream missing: {missing}")
        rf_spec = next(s for s in specs if s["name"] == "RFGuess")
        raw_module, clf, _ = measure("rf_model_load", load_rfguess_backend,
                                     Path(rf_spec["model_path"]), rf_spec["code_dir"])
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = int(cfg["mc"].get("rf_predict_n_jobs", 4))
        scoring_module = RFGuessProposalModule(raw_module,
            max_len=int(rf_spec.get("max_len", 32)),
            chunk_size=int(cfg.get("mc", {}).get("rf_logp_candidate_chunk", 2048)))
        module = TimedModule(scoring_module, sub)
        tests = measure("file_read", M.load_tests, args.data_dir, args.test_limit)
        proxy = measure("file_read", lambda: (args.data_dir / "train" / f"{source}_train.txt").read_text(encoding="utf-8").splitlines()[:args.proxy_limit])
        samples, sample_logps = measure("rf_proposal_sample", module.sample_batch,
                                        clf, args.sample_size, rng_seed=args.seed)
        sample_logps = np.asarray(sample_logps, dtype=np.float64)
        cc = cfg["calibration"]
        calibrations = {"RFGuess": measure("calibration", M._calibration_for_rf, module, clf, proxy,
                 sample_logps, source=source, bins=int(cc["bins"]), min_bucket_size=int(cc["min_bucket_size"]))}
        for name in EXPERTS:
            calibrations[name] = measure("calibration", calibrate_rank_density,
                streams[name], proxy, bins=int(cc["bins"]), min_bucket_size=int(cc["min_bucket_size"]))
        test_ranks = {}
        for test, candidates in tests.items():
            logps = measure("test_rf_logp_and_rank", module.batch_password_logprobs, clf, candidates)
            test_ranks[test] = measure("test_rf_logp_and_rank", M.rank_from_logprobs, sample_logps, np.asarray(logps))
        f = cfg["fusion"]
        weights = {"RFGuess": float(cfg["mc"]["rf_proposal_weight"])}
        for name in EXPERTS:
            weights[name] = (1 - weights["RFGuess"]) / len(EXPERTS)
        params = FusionParameters(float(f["w_rf"]), float(f["lambda"]), float(f["beta"]),
            {name: float(f.get("complement_weights", {}).get(name, 1.0)) for name in EXPERTS},
            float(f.get("ema_alpha", 0.05)), weights)
        params.validate()
        lookup = _timed_lookup(ExpertLookup(source, rf_module=module, rf_classifier=clf,
                           streams=streams, missing=missing, calibrations=calibrations), sub)
        names = ["RFGuess", *EXPERTS]
        rf_prop, rf_modes = measure("rf_proposal_score_weight", M._sample_rf_proposal, samples,
                sample_logps, streams, lookup, calibrations, names, params)
        proposals = [rf_prop]
        rng = np.random.RandomState(args.seed)
        for name in EXPERTS:
            proposals.append(measure(name + "_proposal_score_weight", M._sample_stream_proposal,
               streams[name], streams, lookup, calibrations, names, params, module, clf,
               sample_logps, rng, args.sample_size, name))
        tables = None
        if args.optimized:
            tables = measure("reweight_precompute", lambda: [(p, M._ranked_weight_table(p.scores, p.weights)) for p in proposals])
        threshold_ess = {}
        for test, candidates in tests.items():
            if args.optimized:
                rates, _, modes = measure("test_fusion_and_reweight", _fast_rates,
                        candidates, test_ranks[test], lookup, calibrations, names, params, tables)
            else:
                rates, _, modes = measure("test_fusion_and_reweight", M._estimate_test_rates,
                        candidates, test_ranks[test], lookup, calibrations, names, params,
                        proposals, args.sample_size, args.seed)
            thresholds = np.asarray([M._score_candidate(candidate, lookup,
                calibrations, names, params, float(rank))[0]
                for candidate, rank in zip(candidates, test_ranks[test])])
            active_ess = M.contribution_ess(proposals, params.proposal_weights, thresholds)
            threshold_ess[test] = {"median": float(np.median(active_ess)),
                "p10": float(np.percentile(active_ess, 10)),
                "zero_contribution_queries": int(np.count_nonzero(active_ess == 0))}
            for budget, value in rates.items():
                all_rows.append({"method": "MC_estimate", "configuration": CONFIG_NAME,
                    "train_source": source, "test_source": test, "scenario": M.SCENARIOS[source, test],
                    "budget": budget, "seed": args.seed, "mc_sample_size": args.sample_size,
                    "test_limit": args.test_limit, "success_rate_pct": value})
        profiles[source] = {"stages_seconds": stage, "substage_seconds": sub,
            "ess_by_proposal": {p.name: p.ess for p in proposals},
            "repeat_rate_pct_by_proposal": {p.name: p.repeat_rate_pct for p in proposals},
            "rf_fallback_pct": 100 * rf_modes.get("rf_only_fallback", 0) / len(samples),
            "test_rank_contribution_ess": threshold_ess,
            "missing_experts": missing, "available_experts": list(streams),
            "test_query_partial_pct": 100 * sum(1 for test in tests for x in tests[test]
                 if any(x not in streams[name].rank for name in EXPERTS)) / sum(map(len, tests.values()))}
        del clf, raw_module, module
    write_start = time.perf_counter()
    M.write_csv(output / "metrics_mc.csv", all_rows)
    summary = []
    for budget in M.BUDGETS:
        values = [r["success_rate_pct"] for r in all_rows if r["budget"] == budget]
        summary.append({"method": "MC_estimate", "configuration": CONFIG_NAME, "budget": budget,
            "eight_scenario_mean_pct": float(np.mean(values)), "seed": args.seed,
            "sample_size": args.sample_size, "test_limit": args.test_limit})
    M.write_csv(output / "summary_mc.csv", summary)
    write_seconds = time.perf_counter() - write_start
    result = {"method": "MC_estimate", "configuration": CONFIG_NAME, "optimized": args.optimized,
              "seed": args.seed, "sample_size": args.sample_size, "test_limit": args.test_limit,
              "proxy_limit": args.proxy_limit, "sources": profiles,
              "summary": summary, "file_write_seconds": write_seconds,
              "total_seconds": time.perf_counter() - total_start}
    (output / "profile.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/rfg_ucem/config.json")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample-size", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=20261106)
    p.add_argument("--proxy-limit", type=int, default=100)
    p.add_argument("--test-limit", type=int, default=1000)
    p.add_argument("--optimized", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
