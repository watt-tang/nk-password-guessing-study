"""运行独立组件的固定符号概率研究，输出汇总指标。"""

import argparse
import json
from collections.abc import Mapping
from itertools import product
from math import exp, fsum, isfinite, log
from pathlib import Path

from .fixture import EVALUATION, TRAIN, VALIDATION, WEIGHTS, choose_weight, mean_log_loss
from .markov import BinaryMarkov
from .pcfg import BinaryPCFG
from .probability import EVENTS, Event, MarkovAdapter, PCFGAdapter, distributions, multiply


MARKOV_GRID = tuple(product(range(1, 5), (0.5, 1.0), (0.0, 8.0)))
PCFG_GRID = tuple(product((0.5, 1.0), (0.0, 8.0)))
TEMPERATURES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def temperature_scale(probabilities: Mapping[Event, float], temperature: float) -> dict[Event, float]:
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("温度必须为正且有限")
    if temperature == 1:
        return dict(probabilities)

    log_max = log(max(probabilities.values()))
    masses = {
        event: exp((log(value) - log_max) / temperature) if value else 0.0
        for event, value in probabilities.items()
    }
    total = fsum(masses.values())
    return {event: mass / total for event, mass in masses.items()}


def brier_score(probabilities: Mapping[Event, float], counts: tuple[int, ...]) -> float:
    sum_squares = fsum(value * value for value in probabilities.values())
    observed_mass = fsum(count * probabilities[event] for event, count in zip(EVENTS, counts, strict=True))
    return 1 + sum_squares - 2 * observed_mass / sum(counts)


def select_backends(counts: tuple[int, ...], validation: tuple[int, ...]) -> tuple[dict, dict, dict]:
    markov_trials = []
    for order, gamma, backoff in MARKOV_GRID:
        params = {"order": order, "gamma": gamma, "backoff": backoff}
        adapter = MarkovAdapter.from_model(BinaryMarkov(counts, **params))
        markov_trials.append({"parameters": params, "log_loss": mean_log_loss(adapter.marginal, validation)})

    pcfg_trials = []
    for gamma, pooling in PCFG_GRID:
        params = {"gamma": gamma, "pooling": pooling}
        adapter = PCFGAdapter.from_model(BinaryPCFG(counts, **params))
        model = multiply(adapter.prior, adapter.terminals)
        pcfg_trials.append({"parameters": params, "log_loss": mean_log_loss(model, validation)})

    best_markov = min(markov_trials, key=lambda row: row["log_loss"])["parameters"]
    best_pcfg = min(pcfg_trials, key=lambda row: row["log_loss"])["parameters"]
    return best_markov, best_pcfg, {"markov": markov_trials, "pcfg": pcfg_trials}


def select_temperature(
    probabilities: Mapping[Event, float], validation: tuple[int, ...]
) -> tuple[float, dict[float, float]]:
    losses = {
        temperature: mean_log_loss(temperature_scale(probabilities, temperature), validation)
        for temperature in TEMPERATURES
    }
    return min(TEMPERATURES, key=lambda temperature: (losses[temperature], abs(temperature - 1), temperature)), losses


def evaluate_source(counts: tuple[int, ...], validation: tuple[int, ...]) -> dict:
    markov_params, pcfg_params, trials = select_backends(counts, validation)
    markov = MarkovAdapter.from_model(BinaryMarkov(counts, **markov_params))
    pcfg = PCFGAdapter.from_model(BinaryPCFG(counts, **pcfg_params))
    weight, weight_losses = choose_weight(markov, pcfg, validation)
    models = distributions(markov, pcfg, weight)
    temperature, temperature_losses = select_temperature(models["log_linear"], validation)
    models["log_linear_calibrated"] = temperature_scale(models["log_linear"], temperature)

    log_prior = [log(value) for value in pcfg.prior.values()]
    log_conditional = [log(value) for value in markov.conditional.values()]
    return {
        "selected": {"markov": markov_params, "pcfg": pcfg_params, "weight": weight, "temperature": temperature},
        "validation": {
            **{
                name: [{**row, "log_loss": round(row["log_loss"], 9)} for row in rows]
                for name, rows in trials.items()
            },
            "weight_log_loss": dict(zip(map(str, WEIGHTS), (round(loss, 9) for loss in weight_losses), strict=True)),
            "temperature_log_loss": {str(t): round(loss, 9) for t, loss in temperature_losses.items()},
        },
        "log_probability_span": {
            "structure_prior": round(max(log_prior) - min(log_prior), 9),
            "within_structure_conditional": round(max(log_conditional) - min(log_conditional), 9),
        },
        "evaluation": {
            split: {
                name: {
                    "log_loss": round(mean_log_loss(probabilities, observations), 9),
                    "brier": round(brier_score(probabilities, observations), 9),
                }
                for name, probabilities in models.items()
            }
            for split, observations in EVALUATION.items()
        },
    }


def run_study() -> dict:
    return {
        "scope": "synthetic_binary_symbol_study",
        "sources": {source: evaluate_source(counts, VALIDATION[source]) for source, counts in TRAIN.items()},
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate replaceable models on the fixed binary-symbol fixture.")
    parser.add_argument("--output", type=Path, help="Write aggregate JSON metrics.")
    parser.add_argument("--benchmark-output", type=Path, help="Also measure and write local runtime metrics.")
    args = parser.parse_args()
    if args.output and args.benchmark_output and args.output.resolve() == args.benchmark_output.resolve():
        parser.error("study and benchmark output paths must be different")

    results = run_study()
    if args.output:
        write_json(args.output, results)
    else:
        print(json.dumps(results, indent=2, allow_nan=False))

    if args.benchmark_output:
        from .benchmark import benchmark

        write_json(args.benchmark_output, benchmark(results))


if __name__ == "__main__":
    main()
