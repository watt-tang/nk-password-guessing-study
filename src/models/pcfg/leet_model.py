"""Independent interior-Leet PCFG; training/generation never read targets.

Joint case/literal masks are positional transformations. Probability ordering
is over derivations; canonical scoring does not sum ambiguous derivations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gc
import json
import math
from pathlib import Path
import re
import sys
import time

import model

METHOD = 'PCFG_Leet_JointMask'
BASELINE = model.METHODS[0]
ART = model.ARTIFACTS / 'leet'
REPORTS = model.REPO / 'reports/member_B/leet'
FOLD = {'0':'o','1':'i','3':'e','4':'a','5':'s','7':'t','@':'a','$':'s','!':'i'}
ALPHA_RUN = re.compile(r'[A-Za-z](?:[A-Za-z013457@$!]*[A-Za-z])?')


def save_json(path, value):
    """Explicit LF makes frozen fingerprints portable through Git."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    temporary.replace(path)


def alpha_runs(text):
    return [(m.start(), m.end()) for m in ALPHA_RUN.finditer(text)]


def fold_alpha(text):
    return ''.join(FOLD.get(c,c.lower()) for c in text)


def encode_alpha(text, enabled=True):
    word = fold_alpha(text) if enabled else text.lower()
    mask = ''.join(c if enabled and c in FOLD else ('U' if c.isupper() else 'L') for c in text)
    return word, mask


def apply_mask(word, mask):
    if len(word) != len(mask):
        raise ValueError('A realization mask must preserve alpha length')
    return ''.join(c.upper() if m=='U' else (c if m=='L' else m) for c,m in zip(word,mask))


def parse_sections(word, detector, enabled=True):
    if not enabled:
        return model.parse_sections(word,detector)
    sections, _, _ = model.detect_keyboard_walk(word)
    model.email_detection(sections)
    model.website_detection(sections)
    model.year_detection(sections)
    model.context_sensitive_detection(sections)
    parsed=[]
    for text,kind in sections:
        if kind is not None:
            parsed.append((text,kind)); continue
        last=0
        for start,end in alpha_runs(text):
            if start>last: parsed.append((text[last:start],None))
            original=text[start:end]
            _,parts=detector.parse(fold_alpha(original))
            offset=0
            for part in parts:
                size=len(part)
                parsed.append((original[offset:offset+size],f'A{size}'))
                offset+=size
            if offset!=len(original): raise ValueError('Multiword offsets changed')
            last=end
        if last<len(text): parsed.append((text[last:],None))
    model.digit_detection(parsed)
    model.other_detection(parsed)
    joined=''.join(text for text,kind in parsed)
    unsupported=any(kind[0] in ('W','E') for text,kind in parsed)
    if (joined.lower() if unsupported else joined)!=(word.lower() if unsupported else word):
        raise ValueError('Lossless Leet parser check failed')
    return parsed


def events(sections, enabled=True):
    for text,kind in sections:
        if kind.startswith('A'):
            word,mask=encode_alpha(text,enabled)
            yield kind,word
            yield 'C'+kind[1:],mask
        else:
            yield kind,text


def update_counts(counters,structures,sections,enabled=True):
    supported,structure=model.base_structure_creation(sections)
    if supported: structures[structure]+=1
    for kind,text in events(sections,enabled):
        if kind[0] not in ('W','E'): counters[kind][text]+=1


def count_records(records,detector,enabled=True):
    counters,structures=defaultdict(Counter),Counter()
    for word in records:
        update_counts(counters,structures,parse_sections(word,detector,enabled),enabled)
    return counters,structures


def replacements(structure):
    result=[]
    kinds=re.findall(r'[A-Z][0-9]+',structure)
    if ''.join(kinds)!=structure: raise ValueError('Unexpected grammar structure')
    for kind in kinds:
        result.append(kind)
        if kind.startswith('A'): result.append('C'+kind[1:])
    return result


def tables_from_counts(counters,structures):
    total=sum(structures.values())
    if not total: raise ValueError('Empty supported grammar')
    base=[{'prob':count/total,'replacements':replacements(s)} for s,count in structures.most_common()]
    needed={key for row in base for key in row['replacements']}
    grammar={}
    for kind,counts in counters.items():
        if kind in needed:
            denominator=sum(counts.values())
            grammar[kind]=model.grouped_table({word:count/denominator for word,count in counts.items()})
    if set(grammar)!=needed: raise ValueError('Missing terminal table')
    return grammar,base


def compare_baseline(source,counters,structures):
    grammar,base,_=model.load_base(source)
    total=sum(structures.values())
    observed={''.join(k for k in row['replacements'] if not k.startswith('C')):row['prob'] for row in base}
    if set(observed)!=set(structures): raise ValueError('Disabled-Leet base structures differ')
    if any(not math.isclose(n/total,observed[s],rel_tol=1e-12) for s,n in structures.items()):
        raise ValueError('Disabled-Leet base probabilities differ')
    checked=0
    for kind,counts in counters.items():
        expected=model.flatten(grammar[kind])
        denominator=sum(counts.values())
        if set(expected)!=set(counts) or any(not math.isclose(n/denominator,expected[word],rel_tol=1e-12) for word,n in counts.items()):
            raise ValueError(f'Disabled-Leet terminal probabilities differ: {kind}')
        checked+=1
    return {'all_original_structure_probabilities_match':True,'all_original_terminal_probabilities_match':True,'terminal_tables_checked':checked}


def train(source):
    model.verify_vendor()
    team=json.loads((model.REPO/'reports/dataset_manifest.json').read_text(encoding='utf-8'))
    expected=team['outputs'][f'data/processed/train/{source}_train.txt']['sha256']
    if model.sha256(model.training_path(source))!=expected: raise ValueError('Training hash mismatch')
    target=ART/'models'/source
    if target.exists() and any(target.iterdir()): raise FileExistsError(target)
    start=time.perf_counter()
    detector=model.MultiWordDetector(threshold=5,min_len=4,max_len=21)
    rows=0
    for word in model.records(source):
        detector.train(word);rows+=1
    if rows!=1_000_000: raise ValueError('Expected exactly 1M records')
    counters,original=defaultdict(Counter),defaultdict(Counter)
    structures,old_structures=Counter(),Counter()
    changed_records=changed_sections=0
    for i,word in enumerate(model.records(source),1):
        update_counts(original,old_structures,model.parse_sections(word,detector),False)
        sections=parse_sections(word,detector)
        changed=sum(any(c in FOLD for c in text) for text,kind in sections if kind.startswith('A'))
        changed_records+=bool(changed);changed_sections+=changed
        update_counts(counters,structures,sections)
        if i%250000==0: print(f'{source}: parsed {i:,} training records',file=sys.stderr,flush=True)
    verified=compare_baseline(source,original,old_structures)
    del original,old_structures
    gc.collect()
    # Only learned tables/vocabulary in the ignored private model directory.
    body={'schema':1,'method':METHOD,'source':source,'counters':dict(counters),'structures':dict(structures),'multiword_words':model.export_multiword(detector)}
    save_json(target/'counts.json',body)
    tables_from_counts(counters,structures)
    statistics={'method':METHOD,'source':source,'training_sha256':expected,'training_records':rows,'supported_records':sum(structures.values()),'structure_types':len(structures),'leet_changed_records':changed_records,'leet_changed_sections':changed_sections,'joint_mask_types':sum(len(v) for k,v in counters.items() if k.startswith('C')),'literal_leet_mask_types':sum(sum(any(c in FOLD for c in mask) for mask in v) for k,v in counters.items() if k.startswith('C')),'training_seconds':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes(),'model_bytes':(target/'counts.json').stat().st_size,'counts_sha256':model.sha256(target/'counts.json'),'implementation_sha256':model.sha256(__file__),'disabled_leet_control':verified}
    save_json(target/'metadata.json',statistics)
    save_json(REPORTS/'training_statistics'/f'{source}.json',{'statistics':statistics,'structures':dict(structures.most_common())})
    return statistics


class LeetGrammar(model.PcfgGrammar):
    def __init__(self,source,control=False):
        self.source,self.control=source,control
        self.rulename,self.encoding,self.debug=source,'utf-8',False
        self._detector=self._scorer_tables=self._body=None
        if control:
            self.grammar,self.base,self.ruleset_info=model.load_base(source)
        else:
            path=ART/'models'/source
            metadata=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
            if model.sha256(path/'counts.json')!=metadata['counts_sha256']: raise ValueError('Leet model hash mismatch')
            if model.sha256(model.training_path(source))!=metadata['training_sha256']: raise ValueError('Leet training data changed')
            self._body=json.loads((path/'counts.json').read_text(encoding='utf-8'))
            self.grammar,self.base=tables_from_counts(self._body['counters'],Counter(self._body['structures']))
            self._body={'multiword_words':self._body['multiword_words']}
            self.ruleset_info={'encoding':'utf-8','method':METHOD}
        self._base_index={tuple(row['replacements']):row for row in self.base}

    def _recursive_guesses(self,cur_guess,pt,limit=None):
        key,index=pt[0]
        if not key.startswith('C'):
            return super()._recursive_guesses(cur_guess,pt,limit)
        values=self.grammar[key][index]['values']
        size=len(values[0]);identity='L'*size
        count=0
        for mask in values:
            new=cur_guess if mask==identity else cur_guess[:-size]+apply_mask(cur_guess[-size:],mask)
            if len(pt)==1:
                self.print_guess(new);emitted=1
            else:
                emitted=self._recursive_guesses(new,pt[1:],None if limit is None else limit-count)
            count+=emitted
            if limit is not None and count>=limit: break
        return count

    def log_prob(self,password):
        """Canonical derivation only, not marginal probability or reachability."""
        if self.control: raise ValueError('Use frozen baseline scoring API for the control')
        if self._detector is None:
            self._detector=model.restore_multiword(self._body['multiword_words'])
            self._scorer_tables={kind:model.flatten(table) for kind,table in self.grammar.items()}
        sections=parse_sections(password,self._detector)
        supported,_=model.base_structure_creation(sections)
        if not supported:return -math.inf
        items=list(events(sections))
        row=self._base_index.get(tuple(kind for kind,text in items))
        if row is None:return -math.inf
        probs=[row['prob']]+[self._scorer_tables.get(kind,{}).get(text,0) for kind,text in items]
        return sum(map(math.log,probs)) if all(probs) else -math.inf

    def score(self,password):return math.exp(self.log_prob(password))


def generate(source,limit,runtime,control=False):
    model.verify_vendor()
    start=time.perf_counter();grammar=LeetGrammar(source,control)
    loaded=time.perf_counter()-start
    count=0;checkpoints={};start=time.perf_counter()
    out=sys.stdout.buffer
    def emit(word):
        nonlocal count
        out.write(word.encode('ascii')+b'\n');count+=1
        if count in (1_000_000,10_000_000,100_000_000):
            checkpoints[str(count)]={'generation_seconds':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes()}
    grammar.print_guess=emit
    queue=model.PcfgQueue(grammar);previous=1.0
    while count<limit:
        item=queue.next()
        if item is None:break
        if item['prob']>previous*(1+1e-12):raise ValueError('Derivation probability increased')
        previous=item['prob']
        grammar.create_guesses(item['pt'],limit=limit-count)
    out.flush()
    save_json(runtime,{'source':source,'method':BASELINE if control else METHOD,'model_load_seconds':loaded,'actual_guesses':count,'generation_seconds':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes(),'checkpoints':checkpoints})
