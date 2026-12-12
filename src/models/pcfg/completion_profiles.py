"""B-specific canonical grammar and fragment profiles for all three comparators."""
from collections import Counter
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import leet_model as leet
import features
import round3_experiment as parent
import completion_model as cm
import completion_experiment as exp
import evaluate_guesses as evaluation

SOURCE_SHA=model.sha256(__file__)
METHODS=(leet.BASELINE,cm.r3.INTERP,cm.METHOD)
DIMENSIONS=('length','composition','character_structure','adjacent_character_repeat','substring_repeat','grammar_structure','grammar_training_frequency','alpha_fragment_training_frequency','numeric_fragment_training_frequency')


def files(method,source):
    if method==cm.METHOD:return exp.paths(source)[0],exp.paths(source)[2]/'result.json'
    return parent.state_path(method,source),parent.result_path(method,source)


def make_labels(targets,source):
    body=json.loads((leet.ART/'models'/source/'counts.json').read_text(encoding='utf-8'))
    detector=model.restore_multiword(body['multiword_words']);counts=body['counters']
    labels,groups,index,denominators={},[],{},Counter()
    for word,site in targets['lookup'].items():
        values=features.common_features(word)
        sections=leet.parse_sections(word.decode('ascii'),detector)
        supported,structure=model.base_structure_creation(sections)
        values['grammar_structure']=structure if supported else 'unsupported:'+structure
        values['grammar_training_frequency']=features.frequency_bucket(body['structures'].get(structure,0)) if supported else 'unsupported'
        alpha=[counts.get(kind,{}).get(leet.encode_alpha(text)[0],0) for text,kind in sections if kind.startswith('A')]
        numeric=[counts.get(kind,{}).get(text,0) for text,kind in sections if kind.startswith(('D','Y'))]
        values['alpha_fragment_training_frequency']=features.frequency_bucket(min(alpha)) if alpha else 'no_alpha'
        values['numeric_fragment_training_frequency']=features.frequency_bucket(min(numeric)) if numeric else 'no_numeric'
        ids=[]
        for dimension,category in values.items():
            key=site,dimension,category
            if key not in index:index[key]=len(groups);groups.append(key)
            ident=index[key];denominators[ident]+=1;ids.append(ident)
        labels[word]=tuple(ids)
    groups,denominators=features.compact_structure_groups(labels,groups,denominators)
    for site in range(4):
        for dimension in DIMENSIONS:
            if sum(denominators[i] for i,key in enumerate(groups) if key[:2]==(site,dimension))!=100000:raise ValueError('Wrong category denominators')
    return labels,groups,denominators


def profile(method,source,labels,groups,denominators,writer):
    sp,rp=files(method,source)
    while True:
        if sp.exists():
            state=json.loads(sp.read_text(encoding='utf-8'))
            if state['state']=='complete':break
            if state['state']=='failed':raise ValueError('Source run failed')
        time.sleep(5)
    formal=json.loads(rp.read_text(encoding='utf-8'))
    if state['actual_guesses']!=100000000 or state['invalid_guesses']:raise ValueError('Incomplete source')
    remaining=dict(labels);hits=Counter();digest=hashlib.sha256();snapshots={};points={p['guesses']:p for p in formal['checkpoints']}
    with Path(state['guess_file']).open('rb') as stream:
        for number,line in enumerate(stream,1):
            digest.update(line);ids=remaining.pop(line[:-1],None)
            if ids is not None:hits.update(ids)
            if number in points:
                for site in range(4):
                    for dimension in DIMENSIONS:
                        if sum(hits[i] for i,key in enumerate(groups) if key[:2]==(site,dimension))!=points[number]['scenarios'][site]['hits']:raise ValueError('Profile does not reconstruct formal hits')
                snapshots[number]=dict(hits)
    if number!=100000000 or digest.hexdigest()!=state['prefix_sha256']:raise ValueError('Saved bytes differ')
    for budget,snapshot in snapshots.items():
        for ident,(site,dimension,category) in enumerate(groups):
            n,h=denominators[ident],snapshot.get(ident,0)
            writer.writerow([method,source,evaluation.SITES[site],budget,dimension,category,n,h,100*h/n])
    return {'method':method,'source':source,'full_100M_sha256_equal':True,'all_site_checkpoint_dimension_totals_match':True,'groups':len(groups)}


def run(source):
    exp.freeze();targets=parent.read_targets();destination=cm.REPORTS/'profiles'/f'{source}.csv';proofpath=destination.with_suffix('.verification.json')
    if destination.exists():
        proof=json.loads(proofpath.read_text(encoding='utf-8'))
        if proof['csv_sha256']!=model.sha256(destination) or proof['report_source_sha256']!=SOURCE_SHA:raise ValueError('Profile reuse mismatch')
        print('Reusing audited profile '+source,flush=True);return
    destination.parent.mkdir(parents=True,exist_ok=True)
    print('Preparing canonical PCFG labels: '+source,flush=True)
    labels,groups,denominators=make_labels(targets,source);gc.collect();checks=[]
    temporary=destination.with_suffix('.csv.part')
    with temporary.open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out,lineterminator='\n');writer.writerow(['method','training_source','test_source','budget','dimension','category','targets','hits','success_rate_pct'])
        for method in METHODS:
            print('Profiling '+source+'/'+method,flush=True)
            checks.append(profile(method,source,labels,groups,denominators,writer))
    if model.sha256(__file__)!=SOURCE_SHA:raise ValueError('Profile code changed while running')
    temporary.replace(destination)
    leet.save_json(proofpath,{'source':source,'data_fingerprint':targets['data_fingerprint'],'csv_sha256':model.sha256(destination),'report_source_sha256':SOURCE_SHA,'dimensions':list(DIMENSIONS),'checks':checks,'no_generator_feedback':True})
    print(json.dumps({'profile_complete':True,'source':source,'full_streams':len(checks)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',choices=exp.SOURCES,required=True);a=p.parse_args();run(a.source)
