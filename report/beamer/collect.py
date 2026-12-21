from pathlib import Path
import csv,subprocess,io,re
from statistics import mean
D=Path(__file__).resolve().parent
sources=['RockYou','000webhost','Taobao','Libero']
names=['Improved Markov','PCFG Structure10','Open-Vocab','FusionEqual3','PassLLM','RFGuess','M12']
records={}
def read(ref):
    branch,path=ref.split(':')
    sha=subprocess.check_output(['git','rev-parse','origin/'+branch],cwd=D).decode().strip()
    text=subprocess.check_output(['git','show',sha+':'+path],cwd=D).decode('utf-8-sig')
    return csv.DictReader(io.StringIO(text)),sha+':'+path
def put(m,i,j,v,src):
    assert (m,i,j) not in records and 0<=i<8
    records[m,i,j]=float(v),src
for m,ref in enumerate(['邹瑛琦:results/markov_ngram/metrics.csv','丁子昂:reports/member_B/completion/all_methods_metrics.csv','tangjian:results/markov_pcfg/open_vocab_benchmark.csv','丁子昂:reports/group_fusion_equal3/metrics.csv','passllm-two-sources-best-loss-20261218:PassLLM_two_sources_best_loss_20261218/00_overview/evaluation_summary.csv','zhanglutong:reports/member_E/metrics.csv']):
    rows,src=read(ref)
    for r in rows:
        if m==0 and r['version']!='improved' or m==1 and r['method']!='PCFG_Structure10':continue
        if m==4:
            i=4*int(r['model_or_checkpoint'].startswith('000'))+sources.index(r['source'])
            for j,k in enumerate(['1m','10m','100m']):put(m,i,j,int(r['hits_'+k])/1000,src)
            continue
        if m==0:i=int(r['scene'])-1
        else:
            a=r.get('train_source',r.get('training_source'))
            i=4*int(a.lower()=='000webhost')+[s.lower() for s in sources].index(r['test_source'].lower())
        j=[10**6,10**7,10**8].index(int(r.get('budget',r.get('guesses'))))
        put(m,i,j,int(r['hits'])/1000,src)
rows=[l for l in (D.parent/'story.md').read_text(encoding='utf-8-sig').splitlines() if l.startswith('|') and '→' in l and '%' in l]
for i,line in enumerate(rows):
    assert sources[i//4]+' → '+sources[i%4] in line
    for j,v in enumerate(re.findall(r'([\d.]+)%',line)):put(6,i,j,v,'story.md')
assert len(records)==168
with (D/'metrics.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['method','train','test','budget','percent','basis','source'])
    for (m,i,j),(v,src) in sorted(records.items()):
        w.writerow([names[m],sources[i//4],sources[i%4],10**(6+j),v,'MC' if m>=4 else 'enumeration',src])
for m,name in enumerate(names):
    print(name,[mean(records[m,i,j][0] for i in range(8)) for j in range(3)], [records[m,i,1][0] for i in range(8)])
