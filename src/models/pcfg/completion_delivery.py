"""D-drive data preparation, read-only verification, clean rebuild and B handoff."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import zipfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import leet_model as leet
import round3_model as r3
import round3_dependency as dependency
import completion_model as cm

DELIVERY_SHA=model.sha256(__file__)
SOURCES=('rockyou','000webhost')
RAW_DIRS={'rockyou':'en/gaming','000webhost':'en/forum','taobao':'zh/e-commerce','libero':'it/mail'}


def manifest():return json.loads((model.REPO/'reports/dataset_manifest.json').read_text(encoding='utf-8'))


def prepare_raw(raw_root):
    raw_root=Path(raw_root).resolve();dest=model.REPO/'data/raw';dest.mkdir(parents=True,exist_ok=True);checks=[]
    for source,folder in RAW_DIRS.items():
        expected=manifest()['sources'][source]['sha256'];target=dest/(source+'.pickle')
        if target.exists():
            if model.sha256(target)!=expected:raise FileExistsError('Incompatible raw input: '+source)
            action='verified_existing'
        else:
            candidates=(raw_root/(source+'.pickle'),raw_root/folder/(source+'.pickle'))
            incoming=next((p for p in candidates if p.is_file()),None)
            if incoming is None or model.sha256(incoming)!=expected:raise ValueError('Missing or wrong raw source: '+source)
            temporary=target.with_suffix('.pickle.copy.part')
            if temporary.exists():raise FileExistsError(temporary)
            shutil.copyfile(incoming,temporary)
            if model.sha256(temporary)!=expected:raise ValueError('Copied raw hash mismatch')
            temporary.replace(target);action='copied_to_documented_path'
        checks.append({'source':source,'sha256':expected,'action':action})
    leet.save_json(cm.REPORTS/'raw_path_verification.json',{'checks':checks,'raw_values_published':False})
    print(json.dumps({'raw_inputs_ready':4}),flush=True)


def verify_data():
    sys.path.insert(0,str(model.REPO/'scripts'));import prepare_dataset as prep
    start=time.perf_counter();before=model.sha256(prep.MANIFEST);stored=manifest()
    outputs=prep.validate_outputs(prep.PROCESSED)
    if outputs!=stored['outputs']:raise ValueError('Prepared data differs')
    report={'sources':prep.inventory()};prep.verify_replay(prep.PROCESSED,report,outputs);prep.verify_raw_hashes(report)
    if report['sources']!=stored['sources'] or before!=model.sha256(prep.MANIFEST):raise ValueError('Replay/manifest mismatch')
    if model.sha256(__file__)!=DELIVERY_SHA:raise ValueError('Delivery code changed while verifying')
    proof={'all_six_files_replayed_byte_for_byte':True,'all_raw_hashes_and_statistics_equal':True,'shared_manifest_unchanged':True,'manifest_sha256':before,'elapsed_seconds':time.perf_counter()-start,'python':sys.version,'script_sha256':DELIVERY_SHA,'validation_split_added':False}
    leet.save_json(cm.REPORTS/'data_verification.json',proof);print(json.dumps(proof),flush=True)


def trainer_child(source,stats):
    import bootstrap
    bootstrap.sources();training=model.training_path(source)
    if model.sha256(training)!=manifest()['outputs'][f'data/processed/train/{source}_train.txt']['sha256']:raise ValueError('Training input mismatch')
    if model.rules_path(source).exists():raise FileExistsError('Refuse existing baseline rules')
    start=time.perf_counter();argv=[str(model.VENDOR/'trainer.py'),'--training',str(training),'--rule',model.rules_path(source).name,'--encoding','utf-8','--coverage','1.0']
    sys.argv=argv
    try:runpy.run_path(argv[0],run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (None,0):raise
    elapsed=time.perf_counter()-start;peak=model.peak_memory_bytes()
    files={p.relative_to(model.rules_path(source)).as_posix():model.sha256(p) for p in sorted(model.rules_path(source).rglob('*')) if p.is_file()}
    if not files or peak is None:raise ValueError('Missing rules or resource measurement')
    meta={'source':source,'training_sha256':model.sha256(training),'rule_file_sha256':files,'elapsed_seconds':elapsed,'peak_memory_bytes':peak,'configuration':{'coverage':1.,'encoding':'utf-8'},'command':argv}
    model.save_json(model.ARTIFACTS/'baseline'/f'{source}_original_training.json',meta)
    leet.save_json(stats,{'source':source,'training_records':1000000,'training_sha256':meta['training_sha256'],'training_seconds':elapsed,'trainer_process_peak_memory_bytes':peak,'rules_bytes_including_unused_auxiliary_OMEN':sum(p.stat().st_size for p in model.rules_path(source).rglob('*') if p.is_file()),'measured_in_trainer_process':True,'within_clean_rebuild_tasks_sequential':True})


def clean_smoke():
    model.verify_vendor();dependency.verify()
    for source in SOURCES:
        state=cm.ART/'runs'/f'{source}.json'
        if state.exists() and json.loads(state.read_text(encoding='utf-8'))['state']!='complete':raise ValueError('Finish formal generation before isolated clean probes')
        part=cm.REPORTS/'profiles'/f'{source}.csv.part'
        if part.exists():raise ValueError('Finish explanatory profiles before clean probes')
    reference_path=cm.REPORTS/'clean_reproduction.json'
    reference=json.loads(reference_path.read_text(encoding='utf-8')) if reference_path.exists() else None
    expected_prefixes={(r['source'],r['method']):r['prefix_sha256'] for r in reference['checks']} if reference else {}
    clean_parent=cm.ART/'clean';clean=clean_parent/'course_repo'
    if clean.exists():raise FileExistsError('Clean workspace already exists; use a new copy rather than overwrite')
    newhere=clean/'src/models/pcfg';newhere.mkdir(parents=True)
    for p in HERE.iterdir():
        if p.is_file() and p.suffix in ('.py','.json','.md','.txt'):shutil.copyfile(p,newhere/p.name)
    upstream=json.loads((HERE/'upstream.json').read_text(encoding='utf-8'))
    for name,expected in upstream['files'].items():
        src=model.VENDOR/name;dst=newhere/'vendor/pcfg_cracker'/name
        if model.sha256(src)!=expected:raise ValueError('Vendor bytes changed')
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    target=clean_parent/'.tools/lib'/f'tokenizers-{dependency.VERSION}';target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(dependency.INSTALL,target,ignore=shutil.ignore_patterns('__pycache__'))
    for source in SOURCES:
        p=model.training_path(source);dst=clean/'data/processed/train'/p.name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    target_manifest=clean/'reports/dataset_manifest.json';target_manifest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(model.REPO/'reports/dataset_manifest.json',target_manifest)
    env=os.environ.copy();env.update(PYTHONHASHSEED='0',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1')
    logs=cm.ART/'clean_logs';logs.mkdir(parents=True,exist_ok=True);checks=[];resources=[]
    import round3_experiment as old
    import completion_experiment as current
    def execute(args,logname,output=None):
        with (logs/(logname+'.log')).open('wb') as log:
            if output is None:subprocess.run([sys.executable,*map(str,args)],cwd=clean,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            else:
                with output.open('wb') as stream:subprocess.run([sys.executable,*map(str,args)],cwd=clean,env=env,stdout=stream,stderr=log,check=True)
    for source in SOURCES:
        print('Clean baseline training: '+source,flush=True)
        stats=logs/(source+'_baseline_resources.json')
        execute([newhere/'completion_delivery.py','_trainer','--source',source,'--stats',stats],source+'_baseline')
        resources.append(json.loads(stats.read_text(encoding='utf-8')))
        for script in ('cli.py','leet_cli.py','round3_cli.py'):
            print('Clean source-only fit: '+source+'/'+script,flush=True)
            execute([newhere/script,'train','--source',source],source+'_'+script+'_train')
        for method in (*model.METHODS,leet.METHOD,r3.INTERP,r3.CHUNK,cm.METHOD):
            if method in model.METHODS:args=[newhere/'cli.py','generate','--source',source,'--method',method]
            elif method==leet.METHOD:args=[newhere/'leet_cli.py','generate','--source',source]
            elif method in r3.METHODS:args=[newhere/'round3_cli.py','generate','--source',source,'--method',method]
            else:args=[newhere/'completion_model.py','--source',source]
            path=logs/(source+'_'+method+'_100k.txt');runtime=path.with_suffix('.runtime.json')
            execute([*args,'--limit','100000','--runtime',runtime],source+'_'+method,path)
            body=path.read_bytes()
            actual=hashlib.sha256(body).hexdigest()
            if (source,method) in expected_prefixes:expected_hash=expected_prefixes[source,method]
            else:
                if method==cm.METHOD:sp=current.paths(source)[0]
                elif method in (leet.BASELINE,leet.METHOD,*r3.METHODS):sp=old.state_path(method,source)
                else:sp=model.ARTIFACTS/'runs'/method/(source+'.json')
                formal=json.loads(sp.read_text(encoding='utf-8'))
                expected_hash=hashlib.sha256(old.original.prefix_bytes(formal['guess_file'],100000)).hexdigest()
            if actual!=expected_hash or len(body.splitlines())!=100000:raise ValueError('Clean prefix mismatch: '+source+'/'+method)
            checks.append({'source':source,'method':method,'generated_rows':100000,'fresh_model_prefix_exactly_equal':True,'prefix_sha256':hashlib.sha256(body).hexdigest()})
            print('Clean prefix matched: '+source+'/'+method,flush=True)
    if model.sha256(__file__)!=DELIVERY_SHA:raise ValueError('Delivery code changed during clean rebuild')
    proof={'learned_models_or_candidates_copied':False,'prepared_training_files_verified_by_hash':True,'pinned_upstream_source_only_copied':True,'tokenizer_trained_from_scratch_per_source':True,'checks':checks,'baseline_resource_remeasurements':resources,'candidate_limit_per_method_source':100000,'reference':'committed public prefix hashes' if reference else 'saved audited formal stream prefixes','scope':'Fresh source-only training plus exact100k prefix reproduction, not a second complete100M benchmark. Training source copies only; no test files in clean workspace.','python':sys.version,'delivery_source_sha256':DELIVERY_SHA}
    leet.save_json(cm.REPORTS/'clean_reproduction.json',proof);print(json.dumps({'clean_reproduction_passed':len(checks)}),flush=True)


def assert_public_member(name):
    p=Path(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or any(part in ('artifacts','Rules','__pycache__','.tools','.git') for part in p.parts) or name.startswith('data/') or p.suffix in ('.pickle','.7z','.zip','.whl','.pyd','.pyc','.exe'):
        raise ValueError('Private or invalid package path')


def package():
    model.verify_vendor();destination=cm.ART/'handoff/member_B_丁子昂.zip'
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise FileExistsError(destination)
    paths={}
    for folder in (HERE,model.REPO/'reports/member_B',model.REPO/'docs/plans'):
        iterable=folder.iterdir() if folder==HERE else folder.rglob('*')
        for p in iterable:
            if p.is_file() and p.suffix in ('.py','.json','.md','.txt','.csv','.svg') and p.name!='handoff_manifest.json':paths[p.relative_to(model.REPO).as_posix()]=p
    for relative in ('README.md','scripts/prepare_dataset.py','reports/dataset_manifest.json'):paths[relative]=model.REPO/relative
    meta=json.loads((HERE/'upstream.json').read_text(encoding='utf-8'))
    for relative in meta['files']:paths['src/models/pcfg/vendor/pcfg_cracker/'+relative]=model.VENDOR/relative
    paths['src/models/pcfg/vendor/pcfg_cracker/upstream_manifest.json']=model.VENDOR/'upstream_manifest.json'
    if list((cm.REPORTS).rglob('*.part')):raise ValueError('Unfinished public report')
    for name in paths:assert_public_member(name)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,p in sorted(paths.items()):archive.write(p,name)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:raise ValueError('Bad handoff archive')
    leet.save_json(cm.REPORTS/'handoff_manifest.json',{'filename':destination.name,'local_relative_path':destination.relative_to(model.REPO).as_posix(),'sha256':model.sha256(destination),'bytes':destination.stat().st_size,'files':len(paths),'included_source_notices_and_aggregate_reports':True,'raw_learned_models_candidates_binary_dependencies_excluded':True,'scope':'Member B handoff only; not the whole-group final submission','members':sorted(paths)})
    print(json.dumps({'handoff_zip':str(destination),'files':len(paths)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare-raw','verify-data','clean-smoke','package','_trainer'));p.add_argument('--raw-root',default=str(model.REPO.parent/'data/raw'));p.add_argument('--source',choices=SOURCES);p.add_argument('--stats');a=p.parse_args()
    if a.action=='prepare-raw':prepare_raw(a.raw_root)
    elif a.action=='verify-data':verify_data()
    elif a.action=='clean-smoke':clean_smoke()
    elif a.action=='package':package()
    else:
        if not a.source or not a.stats:p.error('_trainer requires --source and --stats')
        trainer_child(a.source,a.stats)
