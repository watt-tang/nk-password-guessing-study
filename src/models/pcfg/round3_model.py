"""Two fixed PCFG variants: parameter interpolation and raw BPE chunks."""
from collections import Counter,defaultdict
import copy
import gc
from itertools import islice
import json
import math
from pathlib import Path
import re
import sys
import time

import model
import leet_model as leet
import round3_dependency as dependency

INTERP='PCFG_Interp50'
CHUNK='PCFG_BPE4096'
METHODS=(INTERP,CHUNK)
WEIGHT=.5
VOCAB_SIZE=4096
MIN_FREQUENCY=5
ART=model.ARTIFACTS/'round3'
REPORTS=model.REPO/'reports/member_B/round3'


def interpolate(left,left_base,right,right_base,weight=WEIGHT):
    """Interpolate PCFG parameters, not full-string/marginal probabilities."""
    if not 0<=weight<=1:raise ValueError('Weight outside [0,1]')
    if weight==1:return copy.deepcopy((left,left_base))
    if weight==0:return copy.deepcopy((right,right_base))
    base_probs=defaultdict(float)
    for scale,base in ((weight,left_base),(1-weight,right_base)):
        for row in base:base_probs[tuple(row['replacements'])]+=scale*row['prob']
    base=[{'prob':p,'replacements':list(keys)} for keys,p in sorted(base_probs.items(),key=lambda row:-row[1]) if p>0]
    needed={key for row in base for key in row['replacements']}
    grammar={}
    for key in dict.fromkeys([*left,*right]):
        if key not in needed:continue
        if key not in left:grammar[key]=copy.deepcopy(right[key]);continue
        if key not in right:grammar[key]=copy.deepcopy(left[key]);continue
        a,b=model.flatten(left[key]),model.flatten(right[key])
        probs={word:weight*a.get(word,0)+(1-weight)*b.get(word,0) for word in dict.fromkeys([*a,*b])}
        grammar[key]=model.grouped_table(probs)
    if set(grammar)!=needed or not math.isclose(sum(row['prob'] for row in base),1,abs_tol=1e-10):
        raise ValueError('Interpolated grammar not normalized')
    return grammar,base


def train_tokenizer(records,length,vocab_size=VOCAB_SIZE,min_frequency=MIN_FREQUENCY):
    package=dependency.load()
    tokenizer=package.Tokenizer(package.models.BPE(unk_token=None,dropout=None))
    trainer=package.trainers.BpeTrainer(vocab_size=vocab_size,min_frequency=min_frequency,initial_alphabet=[chr(i) for i in range(32,127)],special_tokens=[],show_progress=False)
    tokenizer.train_from_iterator(records,trainer=trainer,length=length)
    return tokenizer


def chunk_kind(text):
    if not text:raise ValueError('Empty chunk')
    flags=0
    for c in text:
        n=ord(c)
        if not 32<=n<=126:raise ValueError('Non-printable chunk')
        flags|=1 if 97<=n<=122 else (2 if 65<=n<=90 else (4 if 48<=n<=57 else 8))
    category={1:'L',2:'U',4:'D',8:'S'}.get(flags)
    if category is None:category={2:'DM',3:'TM',4:'FM'}[flags.bit_count()]
    return category+str(len(text))


def kind_length(kind):
    match=re.fullmatch(r'(?:DM|TM|FM|[LUDS])(\d+)',kind)
    if not match:raise ValueError('Unknown chunk type')
    return int(match.group(1))


def count_tokenized(tokenized):
    counts,structures=defaultdict(Counter),Counter()
    for pieces in tokenized:
        if not pieces:raise ValueError('Empty token sequence')
        tags=[chunk_kind(piece) for piece in pieces]
        structures['|'.join(tags)]+=1
        for tag,piece in zip(tags,pieces):counts[tag][piece]+=1
    return counts,structures


def chunk_tables(counts,structures):
    total=sum(structures.values())
    if not total:raise ValueError('Empty chunk grammar')
    base=[]
    for template,count in structures.most_common():
        tags=template.split('|')
        if not 1<=sum(kind_length(k) for k in tags)<=32:raise ValueError('Invalid template output length')
        base.append({'prob':count/total,'replacements':tags})
    needed={key for row in base for key in row['replacements']}
    grammar={}
    for tag,values in counts.items():
        if tag not in needed:continue
        denominator=sum(values.values())
        grammar[tag]=model.grouped_table({text:n/denominator for text,n in values.items()})
    if set(grammar)!=needed:raise ValueError('Missing chunk terminals')
    return grammar,base


def train_chunk(source):
    model.verify_vendor()
    manifest=json.loads((model.REPO/'reports/dataset_manifest.json').read_text(encoding='utf-8'))
    expected=manifest['outputs'][f'data/processed/train/{source}_train.txt']['sha256']
    if model.sha256(model.training_path(source))!=expected:raise ValueError('Training data mismatch')
    folder=ART/'models'/source
    if folder.exists() and any(folder.iterdir()):raise FileExistsError(folder)
    start=time.perf_counter();seen=0
    def records():
        nonlocal seen
        for word in model.records(source):seen+=1;yield word
    print(f'Training source-only raw BPE: {source}',file=sys.stderr,flush=True)
    tokenizer=train_tokenizer(records(),1000000)
    if seen!=1000000:raise ValueError('Expected 1M BPE training records')
    bpe_seconds=time.perf_counter()-start
    # Canonicalize JSON object order; no pretrained vocabulary is used.
    body=json.loads(json.dumps(json.loads(tokenizer.to_str()),sort_keys=True))
    leet.save_json(folder/'tokenizer.json',body)
    counts,structures=defaultdict(Counter),Counter();histogram=Counter();rows=0
    stream=iter(model.records(source))
    while batch:=list(islice(stream,4096)):
        encoded=tokenizer.encode_batch(batch,add_special_tokens=False)
        for word,entry in zip(batch,encoded):
            pieces=entry.tokens
            if ''.join(pieces)!=word:raise ValueError('BPE changed training bytes/spacing/case')
            tags=[chunk_kind(piece) for piece in pieces]
            structures['|'.join(tags)]+=1;histogram[len(pieces)]+=1;rows+=1
            for tag,piece in zip(tags,pieces):counts[tag][piece]+=1
        if rows%262144==0:print(f'{source}: losslessly counted {rows:,} rows',file=sys.stderr,flush=True)
    if rows!=1000000:raise ValueError('Chunk counting rows differ')
    chunk_tables(counts,structures)
    leet.save_json(folder/'counts.json',{'schema':1,'source':source,'method':CHUNK,'counts':dict(counts),'structures':dict(structures)})
    pieces=sum(k*n for k,n in histogram.items())
    statistics={'method':CHUNK,'source':source,'training_records':rows,'training_sha256':expected,'vocab_size_limit':VOCAB_SIZE,'actual_tokenizer_vocabulary':tokenizer.get_vocab_size(),'min_frequency':MIN_FREQUENCY,'used_terminal_strings':sum(len(v) for v in counts.values()),'terminal_tables':len(counts),'structure_types':len(structures),'chunks_per_password_mean':pieces/rows,'chunk_count_histogram':dict(sorted(histogram.items())),'all_training_rows_losslessly_reconstructed':True,'tokenizer_training_seconds':bpe_seconds,'training_seconds':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes(),'model_bytes':sum((folder/name).stat().st_size for name in ('tokenizer.json','counts.json')),'counts_sha256':model.sha256(folder/'counts.json'),'tokenizer_sha256':model.sha256(folder/'tokenizer.json'),'implementation_sha256':model.sha256(__file__),'tokenizers_version':dependency.VERSION}
    leet.save_json(folder/'metadata.json',statistics)
    leet.save_json(REPORTS/'training_statistics'/f'{source}.json',{'statistics':statistics,'structures':dict(structures.most_common())})
    return statistics


class Round3Grammar(leet.LeetGrammar):
    def __init__(self,source,method,control=None):
        self.source,self.method,self.control=source,method,False
        self.rulename,self.encoding,self.debug=source,'utf-8',False
        self._detector=self._scorer_tables=self._body=self._tokenizer=None
        self.ruleset_info={'encoding':'utf-8','method':method}
        if method==INTERP:
            left,left_base,_=model.load_base(source)
            right=leet.LeetGrammar(source)
            weight=1 if control=='baseline' else (0 if control=='leet' else WEIGHT)
            self.grammar,self.base=interpolate(left,left_base,right.grammar,right.base,weight)
            self._body=right._body
            del right,left,left_base;gc.collect()
        elif method==CHUNK:
            if control:raise ValueError('Endpoint control applies only to interpolation')
            folder=ART/'models'/source
            metadata=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
            for name,field in [('counts.json','counts_sha256'),('tokenizer.json','tokenizer_sha256')]:
                if model.sha256(folder/name)!=metadata[field]:raise ValueError('Chunk model changed')
            if model.sha256(model.training_path(source))!=metadata['training_sha256']:raise ValueError('Chunk training data changed')
            data=json.loads((folder/'counts.json').read_text(encoding='utf-8'))
            self.grammar,self.base=chunk_tables(data['counts'],Counter(data['structures']))
        else:raise ValueError('Unknown round3 method')
        self._base_index={tuple(row['replacements']):row for row in self.base}

    def log_prob(self,password):
        if self.method==INTERP:return super().log_prob(password)
        if self._tokenizer is None:
            self._tokenizer=dependency.load().Tokenizer.from_file(str(ART/'models'/self.source/'tokenizer.json'))
            self._scorer_tables={k:model.flatten(t) for k,t in self.grammar.items()}
        pieces=self._tokenizer.encode(password,add_special_tokens=False).tokens
        if ''.join(pieces)!=password:return -math.inf
        tags=tuple(chunk_kind(piece) for piece in pieces)
        row=self._base_index.get(tags)
        if row is None:return -math.inf
        probs=[row['prob']]+[self._scorer_tables.get(k,{}).get(v,0) for k,v in zip(tags,pieces)]
        return sum(map(math.log,probs)) if all(probs) else -math.inf


def generate(source,method,limit,runtime,control=None):
    model.verify_vendor()
    start=time.perf_counter();grammar=Round3Grammar(source,method,control)
    loaded=time.perf_counter()-start
    count=0;checkpoints={};start=time.perf_counter();out=sys.stdout.buffer
    def emit(text):
        nonlocal count
        out.write(text.encode('ascii')+b'\n');count+=1
        if count in (1000000,10000000,100000000):checkpoints[str(count)]={'generation_seconds':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes()}
    grammar.print_guess=emit;queue=model.PcfgQueue(grammar);previous=1.
    while count<limit:
        item=queue.next()
        if item is None:break
        if item['prob']>previous*(1+1e-12):raise ValueError('Derivation order increased')
        previous=item['prob'];grammar.create_guesses(item['pt'],limit=limit-count)
    out.flush()
    leet.save_json(runtime,{'source':source,'method':method,'control':control,'actual_guesses':count,'model_load_seconds':loaded,'generation_seconds':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes(),'checkpoints':checkpoints})
