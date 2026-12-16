"""Reconstruct fixed-fusion hits from component prefixes; never tune a generator."""
from itertools import islice
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alternative_models as models
import evaluate_guesses as evaluation


def main():
    root = models.ROOT
    dest = root / "results/alternatives/analysis/fusion_complementarity.json"
    if dest.exists():
        raise FileExistsError(dest)
    targets = evaluation.load_targets(root / "data/ready/test")
    rows = []
    for source in models.SOURCES:
        # bits 1,2,4 = within the fusion's allocated component prefixes;
        # bit 8 = within the standalone PCFG baseline's full 10M prefix.
        flags = {}
        with (root / "results/pcfg/guesses" / f"{source}_full.txt").open("rb") as stream:
            count = 0
            for count, line in enumerate(islice(stream, 10_000_000), start=1):
                word = line[:-1]
                if word in targets["lookup"]:
                    flags[word] = flags.get(word, 0) | 8 | (1 if count <= 3_333_334 else 0)
            if count != 10_000_000:
                raise ValueError("Incomplete baseline prefix")
        for method, bit in (("OMEN4", 2), ("LearnedAffix", 4)):
            path = root / "results/alternatives/guesses" / method / f"{source}_10000000.txt"
            with path.open("rb") as stream:
                count = 0
                for count, line in enumerate(islice(stream, 3_333_333), start=1):
                    word = line[:-1]
                    if word in targets["lookup"]:
                        flags[word] = flags.get(word, 0) | bit
                if count != 3_333_333:
                    raise ValueError("Incomplete component prefix")
        per_site = [{"training_source": source, "test_source": site, "fusion_hits": 0, "PCFG_10M_hits": 0, "gained_vs_PCFG_10M": 0, "lost_vs_PCFG_10M": 0, "component_hit_masks": {str(mask): 0 for mask in range(1, 8)}} for site in evaluation.SITES]
        for word, bits in flags.items():
            row = per_site[targets["lookup"][word]]
            fusion, old = bool(bits & 7), bool(bits & 8)
            row["fusion_hits"] += fusion
            row["PCFG_10M_hits"] += old
            row["gained_vs_PCFG_10M"] += fusion and not old
            row["lost_vs_PCFG_10M"] += old and not fusion
            if fusion:
                row["component_hit_masks"][str(bits & 7)] += 1
        formal = json.loads((root / "results/alternatives/10000000/FusionEqual3" / source / "result.json").read_text(encoding="utf-8"))
        baseline = json.loads((root / "results/pcfg/full" / source / "result.json").read_text(encoding="utf-8"))
        for i, row in enumerate(per_site):
            if row["fusion_hits"] != formal["checkpoints"][1]["scenarios"][i]["hits"] or row["PCFG_10M_hits"] != baseline["checkpoints"][1]["scenarios"][i]["hits"]:
                raise ValueError("Independent component reconstruction differs from formal evaluation")
            row["net_gain"] = row["gained_vs_PCFG_10M"] - row["lost_vs_PCFG_10M"]
            if row["net_gain"] != row["fusion_hits"] - row["PCFG_10M_hits"]:
                raise ValueError("Gain/loss identity failed")
        rows.extend(per_site)
    totals = {key: sum(row[key] for row in rows) for key in ("fusion_hits", "PCFG_10M_hits", "gained_vs_PCFG_10M", "lost_vs_PCFG_10M", "net_gain")}
    value = {"budget": 10_000_000, "component_allocations": {"PCFG": 3_333_334, "OMEN4": 3_333_333, "LearnedAffix": 3_333_333}, "mask_bits": {"1": "PCFG allocated prefix", "2": "OMEN4 allocated prefix", "4": "LearnedAffix allocated prefix"}, "all_eight_scores_independently_reconstructed": True, "analysis_only_no_model_changes": True, "data_fingerprint": targets["data_fingerprint"], "totals": totals, "scenarios": rows}
    models.save_json(dest, value)
    print(json.dumps({"totals": totals, "independent_eight_scenario_check": "passed", "output": str(dest)}), flush=True)


if __name__ == "__main__":
    main()
