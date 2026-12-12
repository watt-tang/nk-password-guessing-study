"""Fixed structure-prior smoothing; terminals and observed support stay intact."""
from collections import defaultdict
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import leet_model as leet
import round3_model as r3

METHOD='PCFG_Structure10'
WEIGHT=.10
ART=model.ARTIFACTS/'completion'
REPORTS=model.REPO/'reports/member_B/completion'


def smooth_base(base,weight=WEIGHT):
    if not math.isfinite(weight) or not 0<=weight<=1:raise ValueError('Invalid structure weight')
    support=[tuple(row['replacements']) for row in base]
    if len(set(support))!=len(support) or not support or any(not s for s in support):raise ValueError('Invalid structure support')
    if any(not math.isfinite(r['prob']) or r['prob']<=0 for r in base) or not math.isclose(math.fsum(r['prob'] for r in base),1,abs_tol=1e-9):raise ValueError('Invalid structure probabilities')
    if weight==0:return copy.deepcopy(base)
    masses=defaultdict(float);marginals=defaultdict(lambda:defaultdict(float));by_size=defaultdict(list)
    for index,(s,row) in enumerate(zip(support,base)):
        k=len(s);p=row['prob'];masses[k]+=p;by_size[k].append(index)
        for i,tag in enumerate(s):marginals[k,i][tag]+=p
    logs={index:math.fsum(math.log(marginals[len(s),i][tag]/masses[len(s)]) for i,tag in enumerate(s)) for index,s in enumerate(support)}
    prior={}
    for k,indices in by_size.items():
        maximum=max(logs[i] for i in indices);z=math.fsum(math.exp(logs[i]-maximum) for i in indices)
        for i in indices:prior[i]=masses[k]*math.exp(logs[i]-maximum)/z
    result=[{'prob':(1-weight)*row['prob']+weight*prior[i],'replacements':list(support[i])} for i,row in enumerate(base)]
    result.sort(key=lambda row:-row['prob'])
    if not math.isclose(math.fsum(r['prob'] for r in result),1,abs_tol=1e-9):raise ValueError('Smoothed prior not normalized')
    return result


class StructureGrammar(r3.Round3Grammar):
    def __init__(self,source,zero=False):
        super().__init__(source,r3.INTERP)
        self.method=METHOD
        self.base=smooth_base(self.base,0 if zero else WEIGHT)
        self._base_index={tuple(row['replacements']):row for row in self.base}

    def log_prob(self,password):return leet.LeetGrammar.log_prob(self,password)


def generate(source,limit,runtime,zero=False):
    model.verify_vendor();start=time.perf_counter();grammar=StructureGrammar(source,zero)
    loaded=time.perf_counter()-start;start=time.perf_counter();count=0;points={}
    def emit(word):
        nonlocal count
        sys.stdout.buffer.write(word.encode('ascii')+b'\n');count+=1
        if count in (1000000,10000000,100000000):points[str(count)]={'generation_seconds':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes()}
    grammar.print_guess=emit;queue=model.PcfgQueue(grammar);previous=1.
    while count<limit:
        item=queue.next()
        if item is None:break
        if item['prob']>previous*(1+1e-12):raise ValueError('Derivation order increased')
        previous=item['prob'];grammar.create_guesses(item['pt'],limit=limit-count)
    sys.stdout.buffer.flush()
    leet.save_json(runtime,{'source':source,'method':METHOD,'weight':0 if zero else WEIGHT,'actual_guesses':count,'model_load_seconds':loaded,'generation_seconds':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes(),'checkpoints':points,'training':'Deterministic parameter transformation; depends on both source-only fitted parents, no additional corpus or validation split.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',choices=('rockyou','000webhost'),required=True);p.add_argument('--limit',type=int,required=True);p.add_argument('--runtime',required=True);p.add_argument('--zero',action='store_true');a=p.parse_args()
    if not 1<=a.limit<=100000000:p.error('limit must be 1..100M')
    generate(a.source,a.limit,a.runtime,a.zero)
