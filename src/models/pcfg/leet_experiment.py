"""Freeze and evaluate the isolated Leet PCFG with the unchanged evaluator."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import leet_model as leet
import experiment as original
import data_adapter
import evaluate_guesses as evaluation

SOURCES=original.SOURCES
SOURCE_FILES=('leet_model.py','leet_cli.py','leet_experiment.py','test_leet.py')


def source_hashes():return {name:model.sha256(HERE/name) for name in SOURCE_FILES}


def model_hashes():
    output={}
    for source in SOURCES:
        path=leet.ART/'models'/source
        meta=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        if meta['implementation_sha256']!=model.sha256(HERE/'leet_model.py'):
            raise ValueError('Training implementation changed')
        if model.sha256(path/'counts.json')!=meta['counts_sha256']:raise ValueError('Model changed')
        if model.sha256(model.training_path(source))!=meta['training_sha256']:raise ValueError('Training data changed')
        output[source]=meta['counts_sha256']
    return output


def command(source,limit,runtime,control=False):
    cmd=[sys.executable,str(HERE/'leet_cli.py'),'generate','--source',source,'--limit',str(limit),'--runtime',str(runtime)]
    return cmd+(['--control'] if control else [])


def smoke():
    original.freeze()
    hashes=model_hashes();code=source_hashes()
    output=leet.REPORTS/'smoke_verification.json'
    if output.exists():raise FileExistsError(output)
    checks=[]
    directory=leet.ART/'smoke';directory.mkdir(parents=True,exist_ok=True)
    for source in SOURCES:
        for control in (True,False):
            name=f'{source}_{"control" if control else "leet"}'
            path=directory/(name+'.txt')
            if path.exists():raise FileExistsError(path)
            with path.open('wb') as stream:
                subprocess.run(command(source,100000,directory/(name+'.json'),control),env=original.environment(),stdout=stream,check=True)
            lines=path.read_bytes().splitlines(keepends=True)
            if len(lines)!=100000 or any(not line.endswith(b'\n') or not evaluation.VALID.fullmatch(line[:-1]) for line in lines):
                raise ValueError('Invalid smoke candidate bytes/count')
            repeated=subprocess.check_output(command(source,1000,directory/(name+'_repeat.json'),control),env=original.environment())
            if repeated!=b''.join(lines[:1000]):raise ValueError('Nondeterministic candidate prefix')
            baseline_equal=None
            if control:
                old=json.loads((model.ARTIFACTS/'runs'/leet.BASELINE/f'{source}.json').read_text(encoding='utf-8'))
                baseline_equal=original.prefix_bytes(old['guess_file'],100000)==b''.join(lines)
                if not baseline_equal:raise ValueError('Specialized mask emitter changed baseline prefix')
            checks.append({'source':source,'control':control,'valid_guesses':100000,'sha256':model.sha256(path),'repeat_1000_equal':True,'baseline_100k_byte_equal':baseline_equal})
            print(json.dumps(checks[-1]),flush=True)
    leet.save_json(output,{'test_files_opened':False,'source_hashes':code,'model_hashes':hashes,'checks':checks})


def freeze():
    original.freeze()
    codes=source_hashes();hashes=model_hashes()
    smoke=json.loads((leet.REPORTS/'smoke_verification.json').read_text(encoding='utf-8'))
    if smoke['source_hashes']!=codes or smoke['model_hashes']!=hashes:raise ValueError('Smoke/config fingerprints differ')
    value={'method':leet.METHOD,'baseline':leet.BASELINE,'changed_feature':'interior ASCII Leet folding and joint case/literal realization masks','mapping':leet.FOLD,'alpha_run_regex':leet.ALPHA_RUN.pattern,'mask':'joint L/U or literal Leet character, positional, shared by folded alpha length','multiword':'same algorithm, parameters and original unmodified training records as baseline','fixed_early_passes':['keyboard','email','website','year','context'],'external_vocabulary':False,'markov':False,'position_conditioning':False,'test_feedback':False,'parameter_sweep':False,'duplicates':'all emitted lines count, including duplicate derivations','enumeration':'pinned upstream queue, descending derivation probability','scoring':'canonical derivation, not marginal probability or absolute reachability','budgets':[1000000,10000000,100000000],'sources':list(SOURCES),'source_hashes':codes,'model_hashes':hashes,'old_baseline_config_sha256':model.sha256(original.REPORTS/'config.json'),'team_manifest_sha256':model.sha256(model.REPO/'reports/dataset_manifest.json'),'upstream_commit':model.COMMIT,'engineering_reference':'https://github.com/Cynosureprime/Cpcfg/tree/257922de4af2c53f6458a3286009646b074a6024','replication_scope':'Own engineering variant; joint masks differ from Cpcfg separate case/leet masks and TIFS paper post-processing'}
    path=leet.REPORTS/'config.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=value:raise ValueError('Leet model/code changed after freeze')
    else:leet.save_json(path,value)
    return value


def paths(source):
    return leet.ART/'runs'/f'{source}.json',leet.ART/'guesses'/f'{source}.txt',leet.REPORTS/'runs'/leet.METHOD/source


def verify_baseline(source,targets):
    state=json.loads((model.ARTIFACTS/'runs'/leet.BASELINE/f'{source}.json').read_text(encoding='utf-8'))
    result=json.loads((original.REPORTS/'runs'/leet.BASELINE/source/'result.json').read_text(encoding='utf-8'))
    if state['state']!='complete' or state['actual_guesses']!=100000000 or state['invalid_guesses']!=0:
        raise ValueError('Baseline is not complete')
    if model.sha256(state['guess_file'])!=state['prefix_sha256'] or state['prefix_sha256']!=result['input']['prefix_sha256']:
        raise ValueError('Frozen baseline candidate bytes changed')
    if result['data_fingerprint']!=targets['data_fingerprint'] or result['evaluator_sha256']!=evaluation.evaluator_hash():
        raise ValueError('Baseline evaluator/data differ')
    return result


def run(source,budget=100000000,concurrent=False):
    freeze()
    state_path,guesses,out=paths(source)
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if state['state']=='complete' and state['actual_guesses']==budget and model.sha256(guesses)==state['prefix_sha256']:
            print(f'Reusing completed Leet run: {source}',flush=True);return
        raise FileExistsError('Existing Leet run incomplete or incompatible')
    partial=guesses.with_suffix('.txt.part')
    if guesses.exists() or partial.exists() or (out.exists() and any(out.iterdir())):raise FileExistsError('Existing output')
    targets=data_adapter.load_targets()
    verify_baseline(source,targets)
    guesses.parent.mkdir(parents=True,exist_ok=True)
    runtime=leet.ART/'runtime'/f'{source}.json'
    cmd=command(source,budget,runtime)
    state={'state':'running','method':leet.METHOD,'source':source,'budget':budget,'guess_file':str(guesses),'config_sha256':model.sha256(leet.REPORTS/'config.json'),'command':cmd,'concurrent_with_other_run':concurrent}
    process=None;start=time.perf_counter()
    log=leet.ART/'logs'/f'{source}.log';log.parent.mkdir(parents=True,exist_ok=True)
    try:
        with log.open('wb') as err,partial.open('wb',buffering=1024*1024) as saved:
            process=subprocess.Popen(cmd,cwd=model.REPO,env=original.environment(),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=err)
            state['pid']=process.pid;leet.save_json(state_path,state)
            print(f'Formal Leet run {source}: {budget:,} emitted guesses',flush=True)
            tee=original.TeeReader(process.stdout,saved)
            result=evaluation.evaluate_stream(tee,targets,method=leet.METHOD,training_source=source,max_guesses=budget,progress_every=5000000,input_info={'source':str(guesses),'compression':'none','configuration_sha256':state['config_sha256']})
            if process.stdout.read(1) or process.wait(timeout=30):raise ValueError('Generator count/exit mismatch')
            saved.flush()
        if result['input']['guesses_evaluated']!=budget or result['input']['invalid_guesses'] or model.sha256(partial)!=result['input']['prefix_sha256']:
            raise ValueError('Saved candidate byte/count audit failed')
        partial.replace(guesses);evaluation.write_run(result,out)
        state.update(state='complete',actual_guesses=budget,invalid_guesses=0,prefix_sha256=result['input']['prefix_sha256'],prefix_hashes=tee.prefixes,wall_seconds=time.perf_counter()-start,runtime=json.loads(runtime.read_text(encoding='utf-8')))
        leet.save_json(state_path,state)
        print(json.dumps({'source':source,'complete':True,'wall_seconds':state['wall_seconds']}),flush=True)
    except BaseException as exc:
        if process is not None and process.poll() is None:process.terminate();process.wait(timeout=30)
        state.update(state='failed',error=str(exc));leet.save_json(state_path,state);raise


def summarize():
    freeze()
    summaries={}
    for method in (leet.BASELINE,leet.METHOD):
        root=original.REPORTS if method==leet.BASELINE else leet.REPORTS
        runs=[json.loads((root/'runs'/method/source/'result.json').read_text(encoding='utf-8')) for source in SOURCES]
        summary=evaluation.combine_results(*runs)
        if not summary['ranking_ready']:raise ValueError('Need all three budgets')
        out=leet.REPORTS/'summaries'/method
        if (out/'summary.json').exists():
            if json.loads((out/'summary.json').read_text(encoding='utf-8'))!=summary:raise ValueError('Existing summary differs')
        else:evaluation.write_summary(summary,out)
        summaries[method]=summary
        print(json.dumps({'method':method,'ranking_key':summary['ranking_key']}),flush=True)
    if len({s['data_fingerprint'] for s in summaries.values()})!=1:raise ValueError('Mixed data fingerprints')
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('smoke','freeze','run','batch','summarize'))
    parser.add_argument('--source',choices=SOURCES)
    parser.add_argument('--concurrent',action='store_true')
    args=parser.parse_args()
    if args.action=='smoke':smoke()
    elif args.action=='freeze':freeze()
    elif args.action=='summarize':summarize()
    elif args.action=='batch':
        for source in SOURCES:run(source)
        summarize()
    else:
        if not args.source:parser.error('run requires --source')
        run(args.source,concurrent=args.concurrent)
