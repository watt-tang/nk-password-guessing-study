"""Read-only audit of published aggregates and original algorithm bytes; no data needed."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[1] / 'reports/group_fusion_equal3'


def verify():
    original = json.loads((HERE/'provenance.json').read_text(encoding='utf-8'))
    for name, expected in original['historical_files_sha256'].items():
        assert hashlib.sha256((HERE/'historical'/name).read_bytes()).hexdigest() == expected, name
    with (REPORT/'scenario_comparison.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    scores = {}
    for row in rows:
        key = (row['method'], int(row['budget']), int(row['scenario_id']))
        assert key not in scores and int(row['targets']) == 100_000
        scores[key] = int(row['hits']) / int(row['targets']) * 100
    methods = ('A_Markov', 'B_PCFG', 'C_Open', 'FusionEqual3')
    budgets = (1_000_000, 10_000_000, 100_000_000)
    assert len(scores) == 96
    with (REPORT/'comparison.csv').open(encoding='utf-8-sig', newline='') as f:
        means = list(csv.DictReader(f))
    assert len(means) == 12
    for row in means:
        key = (row['method'], int(row['budget']))
        actual = sum(scores[*key, scene] for scene in range(1, 9)) / 8
        assert abs(actual-float(row['eight_scenario_mean_pct'])) < 1e-9
    wins = {}
    for budget in budgets:
        wins[str(budget)] = {method: sum(scores['FusionEqual3',budget,s] > scores[method,budget,s]
                            for s in range(1,9)) for method in methods[:-1]}
    assert wins['10000000'] == {'A_Markov':8, 'B_PCFG':6, 'C_Open':5}
    assert wins['100000000'] == {'A_Markov':8, 'B_PCFG':6, 'C_Open':6}
    with (REPORT/'metrics.csv').open(encoding='utf-8-sig', newline='') as f:
        fusion = list(csv.DictReader(f))
    assert len(fusion) == 24
    for row in fusion:
        score = int(row['hits']) / int(row['targets']) * 100
        assert score == scores['FusionEqual3',int(row['budget']),int(row['scenario_id'])]
    versions = json.loads((REPORT/'source_versions.json').read_text(encoding='utf-8'))
    for name, expected in versions['historical_files_sha256'].items():
        assert hashlib.sha256((REPORT/'historical'/name).read_bytes()).hexdigest() == expected, name
    return {'historical_source_hashes_equal':True, 'comparison_rows':len(scores),
            'fusion_metric_rows':len(fusion), 'means_and_scene_counts_equal':True,
            'tests_or_candidates_opened':False, 'scenarios_won_by_fusion':wins}


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
