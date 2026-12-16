"""Isolated replay of the historical fixed fusion; historical algorithms stay intact."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = HERE / 'artifacts'
WORK = ART / 'workspace'
SOURCES = ('rockyou', '000webhost')
METHODS = ('PCFG_Weir_pure_c1', 'OMEN4', 'LearnedAffix')
VALID = re.compile(rb'[ -~]{1,32}\n\Z')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def copy_verified(source, target, expected):
    source, target = Path(source), Path(target)
    if digest(source) != expected:
        raise ValueError(f'Unexpected source bytes: {source}')
    if target.exists():
        if digest(target) != expected:
            raise FileExistsError(f'Modified file will not be overwritten: {target}')
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def prepare(archive=None, with_tests=False):
    """Default staging reads training files only; no dependency on member B modules."""
    provenance = read_json(HERE / 'provenance.json')
    for name, expected in provenance['historical_files_sha256'].items():
        if name.startswith(('scripts/', 'docs/')):
            copy_verified(HERE / 'historical' / name, WORK / name, expected)
    meta = read_json(HERE / 'historical/upstream.json')
    vendor = WORK / 'vendor/pcfg_cracker'
    if not all((vendor / name).is_file() and digest(vendor / name) == expected
               for name, expected in meta['files'].items()):
        package_path = Path(archive).resolve() if archive else ART / 'upstream.zip'
        if not package_path.exists():
            package_path.parent.mkdir(parents=True, exist_ok=True)
            part = package_path.with_suffix('.zip.part')
            with urllib.request.urlopen(meta['archive_url'], timeout=60) as incoming, part.open('wb') as out:
                shutil.copyfileobj(incoming, out)
            if digest(part) != meta['archive_sha256']:
                raise ValueError('Pinned upstream archive checksum mismatch')
            part.replace(package_path)
        if digest(package_path) != meta['archive_sha256']:
            raise ValueError('Pinned upstream archive checksum mismatch')
        with zipfile.ZipFile(package_path) as package:
            for name, expected in meta['files'].items():
                target = (vendor / name).resolve()
                if not target.is_relative_to(vendor.resolve()):
                    raise ValueError('Invalid pinned archive path')
                data = package.read(f"pcfg_cracker-{meta['commit']}/{name}")
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f'Pinned source checksum mismatch: {name}')
                if target.exists() and digest(target) != expected:
                    raise FileExistsError(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    save(vendor / 'upstream_manifest.json', meta)
    config = read_json(HERE / 'config.json')
    manifest_path = WORK / 'data/ready/manifest.json'
    legacy = read_json(manifest_path) if manifest_path.exists() else {'schema': 1, 'files': {}}
    staged = []
    for relative, details in config['inputs'].items():
        source = REPO / relative
        kind = Path(relative).parent.name
        if kind == 'test' and not with_tests:
            continue
        site = source.stem.removesuffix('_' + kind)
        target = WORK / 'data/ready' / kind / (site + '.txt')
        copy_verified(source, target, details['sha256'])
        legacy['files'][f'{kind}/{site}'] = {'rows': details['records'], 'sha256': details['sha256']}
        staged.append(f'{kind}/{site}')
    save(manifest_path, legacy)
    (WORK / 'tmp').mkdir(parents=True, exist_ok=True)
    return {'staged': staged, 'tests_requested': with_tests, 'workspace': str(WORK)}


def environment():
    env = os.environ.copy()
    env.update(PYTHONHASHSEED='0', PYTHONIOENCODING='utf-8')
    env.pop('PYTHONUNBUFFERED', None)
    return env


def train(source):
    prepare()
    commands = [
        ['run_pcfg_baseline.py', 'train', '--source', source],
        ['alternative_models.py', 'train', '--method', 'OMEN4', '--source', source],
        ['alternative_models.py', 'train', '--method', 'LearnedAffix', '--source', source],
    ]
    for script, *args in commands:
        subprocess.run([sys.executable, str(WORK / 'scripts' / script), *args],
                       cwd=WORK, env=environment(), check=True)


def model_binding(method, source):
    if method == METHODS[0]:
        meta = read_json(WORK / 'results/pcfg/training' / (source + '.json'))
        directory = Path(meta['rules_directory'])
        for name, expected in meta['rule_file_sha256'].items():
            if digest(directory / name) != expected:
                raise ValueError('PCFG rules checksum mismatch')
        with (directory / 'Grammar/grammar.txt').open(encoding='utf-8') as f:
            if any('M' in line.partition('\t')[0] for line in f):
                raise ValueError('Pure PCFG must not contain OMEN bases')
        return meta['rules_sha256']
    meta = read_json(WORK / 'results/alternatives/models' / method / source / 'metadata.json')
    for name, expected in meta['model_files'].items():
        if digest(WORK / 'results/alternatives/models' / method / source / 'model' / name) != expected:
            raise ValueError('Component model checksum mismatch')
    return hashlib.sha256(json.dumps(meta['model_files'], sort_keys=True).encode()).hexdigest()


def pool(method, source, count):
    binding = model_binding(method, source)
    directory = WORK / 'results/fusion_equal3/pools' / source
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{method}_{count}.txt'
    status_path = target.with_suffix('.json')
    if status_path.exists():
        status = read_json(status_path)
        if status['rows'] == count and status['model_binding'] == binding and digest(target) == status['sha256']:
            return target
        raise ValueError('Existing component pool is not verified')
    if target.exists() or target.with_suffix('.txt.part').exists():
        raise FileExistsError(target)
    if method == METHODS[0]:
        command = [sys.executable, str(WORK / 'scripts/pcfg_vendor_entry.py'), 'guesser',
                   '--rule', f'Course_{source}_seed20261106_c1', '--session', f'fusion_{source}_{count}',
                   '--limit', str(count), '--mode', 'true_prob_order']
    else:
        command = [sys.executable, str(WORK / 'scripts/alternative_models.py'), 'generate',
                   '--method', method, '--source', source, '--limit', str(count)]
    part = target.with_suffix('.txt.part')
    process = None
    try:
        with target.with_suffix('.log').open('wb') as log, part.open('wb') as output:
            process = subprocess.Popen(command, cwd=WORK, env=environment(), stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=log)
            sha = hashlib.sha256()
            for _ in range(count):
                line = process.stdout.readline(64)
                if not VALID.fullmatch(line):
                    raise ValueError('Invalid component output or premature EOF')
                output.write(line)
                sha.update(line)
            if process.stdout.read(1) or process.wait(timeout=30):
                raise RuntimeError('Component emitted an unexpected count or exit status')
        part.replace(target)
        save(status_path, {'rows': count, 'sha256': sha.hexdigest(), 'model_binding': binding})
        return target
    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
            if process.stdin:
                process.stdin.close()
            if process.stdout:
                process.stdout.close()


class FixedCycleReader:
    """Shared physical-line budget. No deduplication or target-aware selection."""
    def __init__(self, files, budget):
        self.files, self.budget, self.count = files, budget, 0

    def readline(self, maximum=-1):
        if self.count >= self.budget:
            return b''
        line = self.files[self.count % 3].readline(maximum)
        if not line:
            raise ValueError('A component exhausted before its fixed allocation')
        self.count += 1
        return line


class TeeReader:
    def __init__(self, incoming, output):
        self.incoming, self.output = incoming, output
        self.count, self.sha, self.prefixes = 0, hashlib.sha256(), {}

    def readline(self, maximum=-1):
        line = self.incoming.readline(maximum)
        if line:
            self.output.write(line)
            self.sha.update(line)
            self.count += 1
            if self.count in (1000, 1_000_000, 10_000_000, 100_000_000):
                self.prefixes[str(self.count)] = self.sha.hexdigest()
        return line


def legacy_evaluator():
    path = WORK / 'scripts/evaluate_guesses.py'
    spec = importlib.util.spec_from_file_location('fusion_legacy_evaluator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(source, budget, evaluate=False):
    prepare(with_tests=evaluate)
    directory = ART / ('runs' if evaluate else 'smoke') / f'{source}_{budget}'
    if directory.exists():
        raise FileExistsError(f'Use a fresh isolated workspace to repeat this run: {directory}')
    paths = [pool(method, source, (budget + 2) // 3) for method in METHODS]
    directory.mkdir(parents=True)
    target = directory / 'candidates.txt'
    with contextlib.ExitStack() as stack:
        files = [stack.enter_context(p.open('rb')) for p in paths]
        output = stack.enter_context(target.open('wb'))
        incoming = FixedCycleReader(files, budget)
        reader = TeeReader(incoming, output)
        result = None
        if evaluate:
            evaluation = legacy_evaluator()
            targets = evaluation.load_targets(WORK / 'data/ready/test')
            result = evaluation.evaluate_stream(reader, targets, method='FusionEqual3',
                       training_source=source, max_guesses=budget,
                       input_info={'source': str(target), 'replay_config_sha256': digest(HERE / 'config.json')})
            if result['input']['invalid_guesses'] or result['input']['guesses_evaluated'] != budget:
                raise ValueError('Evaluation did not reach the exact valid budget')
        else:
            for _ in range(budget):
                if not VALID.fullmatch(reader.readline(64)):
                    raise ValueError('Invalid fused candidate')
        if reader.readline(64) or reader.count != budget:
            raise ValueError('Shared fusion budget mismatch')
    if digest(target) != reader.sha.hexdigest():
        raise ValueError('Saved candidate hash mismatch')
    reference = read_json(HERE / 'historical_reference.json')[source]
    for count, actual in reader.prefixes.items():
        if actual != reference['candidate_sha256_at_rows'][count]:
            raise ValueError(f'Historical candidate prefix changed at {count}')
    if result is not None:
        for point in result['checkpoints']:
            if point['reached']:
                actual = {row['test_source']: row['hits'] for row in point['scenarios']}
                if actual != reference['checkpoints'][str(point['guesses'])]:
                    raise ValueError('Historical checkpoint scores changed')
        save(directory / 'result.json', result)
    verification = {'source': source, 'rows': reader.count, 'sha256': reader.sha.hexdigest(),
                    'prefix_hashes': reader.prefixes, 'historical_prefixes_equal': True,
                    'test_files_opened': evaluate, 'historical_checkpoint_hits_equal': True if evaluate else None,
                    'model_bindings': {m: model_binding(m, source) for m in METHODS},
                    'replay_code_sha256': digest(__file__)}
    save(directory / 'verification.json', verification)
    print(json.dumps(verification, ensure_ascii=False), flush=True)


def summarize(budget):
    evaluation = legacy_evaluator()
    runs = [read_json(ART / 'runs' / f'{source}_{budget}/result.json') for source in SOURCES]
    summary = evaluation.combine_results(*runs)
    directory = ART / 'summaries' / str(budget)
    evaluation.write_summary(summary, directory)
    print(json.dumps({'ranking_ready': summary['ranking_ready'], 'directory': str(directory)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train', 'smoke', 'evaluate', 'summarize'))
    parser.add_argument('--source', choices=SOURCES)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--budget', type=int, default=1_000_000)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error('Use Python 3.12 for historical candidate reproducibility')
    if not 1 <= args.budget <= 100_000_000:
        parser.error('budget must be 1..100,000,000')
    if args.action not in ('prepare', 'summarize') and not args.source:
        parser.error('--source is required')
    if args.action == 'prepare':
        print(json.dumps(prepare(args.archive), ensure_ascii=False))
    elif args.action == 'train':
        train(args.source)
    elif args.action == 'summarize':
        summarize(args.budget)
    else:
        run(args.source, args.budget, args.action == 'evaluate')


if __name__ == '__main__':
    main()
