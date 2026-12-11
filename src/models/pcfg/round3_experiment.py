"""Pre-register and evaluate fixed parameter-interpolation and chunk PCFGs."""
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
import leet_experiment as previous
import experiment as original
import round3_model as r3
import round3_dependency as dependency
import data_adapter
import evaluate_guesses as evaluation

SOURCES=previous.SOURCES
OLD_METHODS=(leet.BASELINE,leet.METHOD)
ALL_METHODS=OLD_METHODS+r3.METHODS
FILES=('round3_dependency.py','round3_model.py','round3_cli.py','round3_experiment.py','test_round3.py')


def hashes():return {name:model.sha256(HERE/name) for name in FILES}


def model_hashes():
    output={}
    for source in SOURCES:
        folder=r3.ART/'models'/source
        meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        if meta['implementation_sha256']!=model.sha256(HERE/'round3_model.py'):raise ValueError('BPE training code changed')
        if meta['vocab_size_limit']!=r3.VOCAB_SIZE or meta['min_frequency']!=r3.MIN_FREQUENCY:raise ValueError('BPE parameters changed')
        if meta['training_sha256']!=model.sha256(model.training_path(source)):raise ValueError('BPE input changed')
        files={name:model.sha256(folder/name) for name in ('counts.json','tokenizer.json')}
        if files['counts.json']!=meta['counts_sha256'] or files['tokenizer.json']!=meta['tokenizer_sha256']:raise ValueError('BPE learned files changed')
        output[source]=files
    return output


def command(source,method,limit,runtime,control=None):
    result=[sys.executable,str(HERE/'round3_cli.py'),'generate','--source',source,'--method',method,'--limit',str(limit),'--runtime',str(runtime)]
    return result+(['--control',control] if control else [])


def old_paths(method,source):
    if method==leet.BASELINE:return model.ARTIFACTS/'runs'/method/f'{source}.json',original.REPORTS/'runs'/method/source/'result.json'
    if method==leet.METHOD:return previous.paths(source)[0],leet.REPORTS/'runs'/method/source/'result.json'
    raise ValueError('Not a parent method')


def paths(method,source):
    return r3.ART/'runs'/method/f'{source}.json',r3.ART/'guesses'/method/f'{source}.txt',r3.REPORTS/'runs'/method/source


def result_path(method,source):
    return old_paths(method,source)[1] if method in OLD_METHODS else paths(method,source)[2]/'result.json'


def state_path(method,source):
    return old_paths(method,source)[0] if method in OLD_METHODS else paths(method,source)[0]


def smoke():
    previous.freeze();fingerprints=model_hashes();code=hashes();dependency.verify()
    destination=r3.REPORTS/'smoke_verification.json'
    if destination.exists():raise FileExistsError(destination)
    checks=[];folder=r3.ART/'smoke';folder.mkdir(parents=True,exist_ok=True)
    for source in SOURCES:
        cases=[(method,None) for method in r3.METHODS]+[(r3.INTERP,'baseline'),(r3.INTERP,'leet')]
        for method,control in cases:
            name=f'{source}_{method}_{control or "new"}'
            output=folder/(name+'.txt')
            if output.exists():raise FileExistsError(output)
            with output.open('wb') as stream:
                subprocess.run(command(source,method,100000,folder/(name+'.json'),control),env=original.environment(),stdout=stream,check=True)
            body=output.read_bytes();lines=body.splitlines(keepends=True)
            if len(lines)!=100000 or any(not line.endswith(b'\n') or not evaluation.VALID.fullmatch(line[:-1]) for line in lines):raise ValueError('Smoke byte/count validity failed')
            equal=None
            if control:
                parent=leet.BASELINE if control=='baseline' else leet.METHOD
                state=json.loads(old_paths(parent,source)[0].read_text(encoding='utf-8'))
                equal=original.prefix_bytes(state['guess_file'],100000)==body
                if not equal:raise ValueError('Interpolation endpoint changed parent candidates')
            else:
                repeated=subprocess.check_output(command(source,method,1000,folder/(name+'_repeat.json')),env=original.environment())
                if repeated!=b''.join(lines[:1000]):raise ValueError('Nondeterministic new prefix')
            row={'source':source,'method':method,'endpoint_control':control,'valid_guesses':100000,'sha256':model.sha256(output),'repeat_1000_equal':True if not control else None,'parent_100k_byte_equal':equal}
            checks.append(row);print(json.dumps(row),flush=True)
    leet.save_json(destination,{'test_files_opened':False,'source_hashes':code,'model_hashes':fingerprints,'checks':checks})


def freeze():
    previous.freeze();learned=model_hashes();code=hashes();library=dependency.verify()
    smoke=json.loads((r3.REPORTS/'smoke_verification.json').read_text(encoding='utf-8'))
    if smoke['source_hashes']!=code or smoke['model_hashes']!=learned:raise ValueError('Smoke fingerprints stale')
    value={'methods':list(r3.METHODS),'comparators':list(OLD_METHODS),'interpolation':{'baseline_weight':r3.WEIGHT,'leet_weight':1-r3.WEIGHT,'level':'structure and normalized conditional terminal parameters, NOT full-password probability mixture','missing_table':'use available normalized table'},'chunk':{'vocab_size_limit':r3.VOCAB_SIZE,'min_frequency':r3.MIN_FREQUENCY,'alphabet':'all printable ASCII','normalizer':None,'pre_tokenizer':None,'special_tokens':[],'dropout':None,'threads':1,'categories':['L','U','D','S','DM','TM','FM'],'case_masks':False,'external_vocabulary':False,'reference':'https://doi.org/10.1145/3460120.3484743','scope':'fixed-vocabulary raw BPE engineering variant; not PwdSegment average-length stopping or Monte Carlo reproduction'},'budgets':[1000000,10000000,100000000],'sources':list(SOURCES),'source_hashes':code,'model_hashes':learned,'dependency':library,'old_baseline_config_sha256':model.sha256(original.REPORTS/'config.json'),'leet_config_sha256':model.sha256(leet.REPORTS/'config.json'),'team_manifest_sha256':model.sha256(model.REPO/'reports/dataset_manifest.json'),'upstream_commit':model.COMMIT,'test_feedback':False,'parameter_sweep':False,'source_specific_weight_selection':False,'emitted_duplicates_count':True,'enumeration':'descending derivation probability using pinned queue','gpu_used':False}
    path=r3.REPORTS/'config.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=value:raise ValueError('Round3 configuration changed after freeze')
    else:leet.save_json(path,value)
    return value


def prepare():
    freeze()
    # Exactly one initializer writes the historical evaluator view.
    targets=data_adapter.load_targets();checks=[]
    for method in OLD_METHODS:
        for source in SOURCES:
            sp,rp=old_paths(method,source)
            state=json.loads(sp.read_text(encoding='utf-8'));result=json.loads(rp.read_text(encoding='utf-8'))
            if state['state']!='complete' or state['actual_guesses']!=100000000 or state['invalid_guesses']!=0:raise ValueError('Incomplete parent experiment')
            if model.sha256(state['guess_file'])!=state['prefix_sha256'] or state['prefix_sha256']!=result['input']['prefix_sha256']:raise ValueError('Parent bytes changed')
            if result['data_fingerprint']!=targets['data_fingerprint'] or result['evaluator_sha256']!=evaluation.evaluator_hash():raise ValueError('Parent scoring inputs differ')
            checks.append({'source':source,'method':method,'full_100M_sha256':state['prefix_sha256']})
    ready={'data_fingerprint':targets['data_fingerprint'],'evaluator_sha256':evaluation.evaluator_hash(),'config_sha256':model.sha256(r3.REPORTS/'config.json'),'parent_streams_checked':checks,'workers_read_view_without_writes':True}
    leet.save_json(r3.ART/'evaluation_ready.json',ready)
    leet.save_json(r3.REPORTS/'evaluation_verification.json',ready)
    print(json.dumps({'read_only_evaluation_view_ready':True,'parent_streams_audited':len(checks)}),flush=True)


def read_targets():
    ready=json.loads((r3.ART/'evaluation_ready.json').read_text(encoding='utf-8'))
    if ready['config_sha256']!=model.sha256(r3.REPORTS/'config.json'):raise ValueError('Ready view has wrong configuration')
    targets=evaluation.load_targets(model.ARTIFACTS/'evaluation_view/test')
    if targets['data_fingerprint']!=ready['data_fingerprint'] or evaluation.evaluator_hash()!=ready['evaluator_sha256']:raise ValueError('Read-only view changed')
    return targets


def run(method,source,concurrent=False,targets=None):
    freeze();sp,guesses,out=paths(method,source);budget=100000000
    if sp.exists():
        state=json.loads(sp.read_text(encoding='utf-8'))
        if state['state']=='complete' and state['actual_guesses']==budget and model.sha256(guesses)==state['prefix_sha256']:
            print(f'Reusing complete {method}/{source}',flush=True);return
        raise FileExistsError('Existing round3 run incomplete/incompatible')
    partial=guesses.with_suffix('.txt.part')
    if guesses.exists() or partial.exists() or (out.exists() and any(out.iterdir())):raise FileExistsError('Existing run output')
    if targets is None:targets=read_targets()
    guesses.parent.mkdir(parents=True,exist_ok=True)
    runtime=r3.ART/'runtime'/method/f'{source}.json';cmd=command(source,method,budget,runtime)
    state={'state':'running','method':method,'source':source,'budget':budget,'guess_file':str(guesses),'config_sha256':model.sha256(r3.REPORTS/'config.json'),'command':cmd,'concurrent_with_other_source':concurrent}
    start=time.perf_counter();process=None
    log=r3.ART/'logs'/method/f'{source}.log';log.parent.mkdir(parents=True,exist_ok=True)
    try:
        with log.open('wb') as err,partial.open('wb',buffering=1024*1024) as saved:
            process=subprocess.Popen(cmd,cwd=model.REPO,env=original.environment(),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=err)
            state['pid']=process.pid;leet.save_json(sp,state)
            print(f'Formal round3 {method}/{source}: {budget:,} emitted guesses',flush=True)
            tee=original.TeeReader(process.stdout,saved)
            result=evaluation.evaluate_stream(tee,targets,method=method,training_source=source,max_guesses=budget,progress_every=5000000,input_info={'source':str(guesses),'compression':'none','configuration_sha256':state['config_sha256']})
            if process.stdout.read(1) or process.wait(timeout=30):raise ValueError('Generator byte count/exit mismatch')
            saved.flush()
        if result['input']['guesses_evaluated']!=budget or result['input']['invalid_guesses'] or model.sha256(partial)!=result['input']['prefix_sha256']:raise ValueError('Saved stream audit failed')
        partial.replace(guesses);evaluation.write_run(result,out)
        state.update(state='complete',actual_guesses=budget,invalid_guesses=0,prefix_sha256=result['input']['prefix_sha256'],prefix_hashes=tee.prefixes,wall_seconds=time.perf_counter()-start,runtime=json.loads(runtime.read_text(encoding='utf-8')))
        leet.save_json(sp,state)
        print(json.dumps({'source':source,'method':method,'complete':True,'wall_seconds':state['wall_seconds']}),flush=True)
    except BaseException as exc:
        if process is not None and process.poll() is None:process.terminate();process.wait(timeout=30)
        state.update(state='failed',error=str(exc));leet.save_json(sp,state);raise


def summarize():
    freeze();summaries={}
    for method in ALL_METHODS:
        results=[json.loads(result_path(method,source).read_text(encoding='utf-8')) for source in SOURCES]
        summary=evaluation.combine_results(*results)
        if not summary['ranking_ready']:raise ValueError('Missing complete course checkpoints')
        out=r3.REPORTS/'summaries'/method
        if (out/'summary.json').exists():
            if json.loads((out/'summary.json').read_text(encoding='utf-8'))!=summary:raise ValueError('Existing summary differs')
        else:evaluation.write_summary(summary,out)
        summaries[method]=summary
        print(json.dumps({'method':method,'ranking_key':summary['ranking_key']}),flush=True)
    if len({s['data_fingerprint'] for s in summaries.values()})!=1:raise ValueError('Mixed fingerprints')
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('smoke','freeze','prepare','run','worker','summarize'))
    parser.add_argument('--source',choices=SOURCES)
    parser.add_argument('--method',choices=r3.METHODS)
    parser.add_argument('--concurrent',action='store_true')
    args=parser.parse_args()
    if args.action=='smoke':smoke()
    elif args.action=='freeze':freeze()
    elif args.action=='prepare':prepare()
    elif args.action=='summarize':summarize()
    else:
        if not args.source:parser.error('source required')
        if args.action=='run':
            if not args.method:parser.error('method required')
            run(args.method,args.source,args.concurrent)
        else:
            freeze();targets=read_targets()
            for method in r3.METHODS:run(method,args.source,args.concurrent,targets)
