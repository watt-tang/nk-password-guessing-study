"""Pre-register, smoke and score the fixed structure-prior experiment."""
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
import round3_experiment as previous
import completion_model as cm
import evaluate_guesses as evaluation

SOURCES=previous.SOURCES
FILES=('completion_model.py','completion_experiment.py','test_completion.py')


def hashes():return {name:model.sha256(HERE/name) for name in FILES}


def paths(source):return cm.ART/'runs'/f'{source}.json',cm.ART/'guesses'/f'{source}.txt',cm.REPORTS/'runs'/cm.METHOD/source


def command(source,limit,runtime,zero=False):
    cmd=[sys.executable,str(HERE/'completion_model.py'),'--source',source,'--limit',str(limit),'--runtime',str(runtime)]
    return cmd+(['--zero'] if zero else [])


def smoke():
    previous.freeze();destination=cm.REPORTS/'smoke_verification.json'
    if destination.exists():raise FileExistsError(destination)
    checks=[];folder=cm.ART/'smoke';folder.mkdir(parents=True,exist_ok=True)
    for source in SOURCES:
        parent=cm.r3.Round3Grammar(source,cm.r3.INTERP);new=cm.StructureGrammar(source)
        if new.grammar!=parent.grammar or {tuple(r['replacements']) for r in new.base}!={tuple(r['replacements']) for r in parent.base}:raise ValueError('Terminal/support changed')
        leet.save_json(cm.REPORTS/'prior_statistics'/f'{source}.json',{'source':source,'structures':len(new.base),'terminal_tables':len(new.grammar),'terminal_tables_exactly_equal':True,'observed_structure_support_equal':True,'weight':cm.WEIGHT,'unseen_structures_added':False,'prior_l1_change':sum(abs(r['prob']-new._base_index[tuple(r['replacements'])]['prob']) for r in parent.base)})
        for zero in (False,True):
            name=source+('_zero' if zero else '_new');path=folder/(name+'.txt')
            if path.exists():raise FileExistsError(path)
            with path.open('wb') as out:subprocess.run(command(source,100000,folder/(name+'.json'),zero),env=previous.original.environment(),stdout=out,check=True)
            body=path.read_bytes();lines=body.splitlines(keepends=True)
            if len(lines)!=100000 or any(not s.endswith(b'\n') or not evaluation.VALID.fullmatch(s[:-1]) for s in lines):raise ValueError('Invalid smoke bytes')
            if zero:
                state=json.loads(previous.state_path(cm.r3.INTERP,source).read_text(encoding='utf-8'))
                if body!=previous.original.prefix_bytes(state['guess_file'],100000):raise ValueError('Zero endpoint differs')
            else:
                repeat=subprocess.check_output(command(source,1000,folder/(name+'_repeat.json')),env=previous.original.environment())
                if repeat!=b''.join(lines[:1000]):raise ValueError('Non-deterministic prefix')
            checks.append({'source':source,'zero_endpoint':zero,'valid_rows':100000,'sha256':model.sha256(path),'endpoint_equal_or_prefix_repeat_equal':True})
    leet.save_json(destination,{'test_files_opened':False,'source_hashes':hashes(),'checks':checks})
    print(json.dumps({'smoke_cases_passed':len(checks)}),flush=True)


def freeze():
    previous.freeze();code=hashes();proof=json.loads((cm.REPORTS/'smoke_verification.json').read_text(encoding='utf-8'))
    if proof['source_hashes']!=code:raise ValueError('Stale smoke')
    config={'method':cm.METHOD,'parent':cm.r3.INTERP,'structure_prior_weight':cm.WEIGHT,'source_specific_weights':False,'formula':'Pnew(s)=0.90 P(s)+0.10 P(k)*product_i m(k,i,tag_i)/Z_k over observed structures of size k','terminals':'exact parent tables','support':'observed parent vectors only; no unseen structure claim','budgets':[1000000,10000000,100000000],'source_hashes':code,'parent_config_sha256':model.sha256(cm.r3.REPORTS/'config.json'),'team_manifest_sha256':model.sha256(model.REPO/'reports/dataset_manifest.json'),'validation_set':False,'parameter_sweep':False,'test_parameter_feedback':False,'duplicates_count':True,'gpu_used':False}
    path=cm.REPORTS/'config.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=config:raise ValueError('Configuration changed after freeze')
    else:leet.save_json(path,config)
    return config


def run(source):
    freeze();sp,guess,out=paths(source);partial=guess.with_suffix('.txt.part')
    if sp.exists():
        state=json.loads(sp.read_text(encoding='utf-8'))
        if state['state']=='complete' and model.sha256(guess)==state['prefix_sha256']:print('Reusing complete '+source,flush=True);return
        raise FileExistsError('Existing incomplete run')
    if guess.exists() or partial.exists():raise FileExistsError(guess)
    targets=previous.read_targets();guess.parent.mkdir(parents=True,exist_ok=True)
    runtime=cm.ART/'runtime'/f'{source}.json';log=cm.ART/'logs'/f'{source}.log';log.parent.mkdir(parents=True,exist_ok=True)
    state={'state':'running','source':source,'method':cm.METHOD,'budget':100000000,'guess_file':str(guess),'config_sha256':model.sha256(cm.REPORTS/'config.json'),'concurrent_with_other_run':True}
    process=None;start=time.perf_counter()
    try:
        with log.open('wb') as err,partial.open('wb',buffering=1024*1024) as saved:
            process=subprocess.Popen(command(source,100000000,runtime),env=previous.original.environment(),cwd=model.REPO,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=err)
            state['pid']=process.pid;leet.save_json(sp,state)
            tee=previous.original.TeeReader(process.stdout,saved)
            result=evaluation.evaluate_stream(tee,targets,method=cm.METHOD,training_source=source,max_guesses=100000000,progress_every=5000000,input_info={'source':str(guess),'configuration_sha256':state['config_sha256']})
            if process.stdout.read(1) or process.wait(timeout=30):raise ValueError('Generator exit/byte mismatch')
            saved.flush()
        if result['input']['guesses_evaluated']!=100000000 or result['input']['invalid_guesses'] or model.sha256(partial)!=result['input']['prefix_sha256']:raise ValueError('Saved byte audit failed')
        partial.replace(guess);evaluation.write_run(result,out)
        state.update(state='complete',actual_guesses=100000000,invalid_guesses=0,prefix_sha256=result['input']['prefix_sha256'],prefix_hashes=tee.prefixes,wall_seconds=time.perf_counter()-start,runtime=json.loads(runtime.read_text(encoding='utf-8')))
        leet.save_json(sp,state);print(json.dumps({'complete':True,'source':source,'wall_seconds':state['wall_seconds']}),flush=True)
    except BaseException as exc:
        if process is not None and process.poll() is None:process.terminate();process.wait(timeout=30)
        state.update(state='failed',error=str(exc));leet.save_json(sp,state);raise


def summarize():
    freeze();results=[json.loads((paths(s)[2]/'result.json').read_text(encoding='utf-8')) for s in SOURCES]
    result=evaluation.combine_results(*results)
    if not result['ranking_ready']:raise ValueError('Incomplete course budgets')
    evaluation.write_summary(result,cm.REPORTS/'summary')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('smoke','freeze','run','summarize'));p.add_argument('--source',choices=SOURCES);a=p.parse_args()
    if a.action=='smoke':smoke()
    elif a.action=='freeze':freeze()
    elif a.action=='run':
        if not a.source:p.error('--source required')
        run(a.source)
    else:print(json.dumps({'ranking_key':summarize()['ranking_key']}))
