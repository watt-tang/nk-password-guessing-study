"""Independent explanatory profiles and final Leet-vs-baseline report."""
from collections import Counter,defaultdict
import argparse
import csv
import gc
import hashlib
from html import escape
from itertools import islice
import json
import os
from pathlib import Path
import platform
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import leet_model as leet
import leet_experiment as exp
import data_adapter
import features
import evaluate_guesses as evaluation

REPORT_SOURCE_SHA256=model.sha256(__file__)

METHODS=(leet.BASELINE,leet.METHOD)
LABELS={leet.BASELINE:'原始PCFG',leet.METHOD:'Leet联合掩码PCFG'}
DIMENSIONS=('length','composition','character_structure','adjacent_character_repeat','substring_repeat','grammar_structure','leet_structure_training_frequency','contains_internal_leet')


def wait_run(source):
    path=leet.ART/'runs'/f'{source}.json';last=0
    while True:
        if path.exists():
            row=json.loads(path.read_text(encoding='utf-8'))
            if row['state']=='complete':return
            if row['state']=='failed':raise ValueError(f'Formal run failed: {source}')
        if time.monotonic()-last>=30:
            print(f'Waiting for Leet formal stream: {source}',flush=True);last=time.monotonic()
        time.sleep(5)


def source_labels(targets,source):
    private=json.loads((leet.ART/'models'/source/'counts.json').read_text(encoding='utf-8'))
    detector=model.restore_multiword(private['multiword_words'])
    structures=private['structures']
    groups,index,denominators,labels=[],{},Counter(),{}
    for word,site in targets['lookup'].items():
        values=features.common_features(word)
        sections=leet.parse_sections(word.decode('ascii'),detector)
        supported,structure=model.base_structure_creation(sections)
        values['grammar_structure']=structure if supported else 'unsupported:'+structure
        values['leet_structure_training_frequency']=features.frequency_bucket(structures.get(structure,0)) if supported else 'unsupported'
        values['contains_internal_leet']='yes' if any(any(c in leet.FOLD for c in text) for text,kind in sections if kind.startswith('A')) else 'no'
        ids=[]
        for dimension,category in values.items():
            key=site,dimension,category
            if key not in index:index[key]=len(groups);groups.append(key)
            ident=index[key];denominators[ident]+=1;ids.append(ident)
        labels[word]=tuple(ids)
    groups,denominators=features.compact_structure_groups(labels,groups,denominators)
    for site in range(4):
        for dimension in DIMENSIONS:
            if sum(denominators[i] for i,info in enumerate(groups) if info[:2]==(site,dimension))!=100000:
                raise ValueError('Feature denominator does not reconstruct a test site')
    return labels,groups,denominators


def profile_stream(source,method,labels,groups,denominators,writer):
    state_path=(model.ARTIFACTS/'runs'/method/f'{source}.json') if method==leet.BASELINE else exp.paths(source)[0]
    root=exp.original.REPORTS if method==leet.BASELINE else leet.REPORTS
    state=json.loads(state_path.read_text(encoding='utf-8'))
    formal=json.loads((root/'runs'/method/source/'result.json').read_text(encoding='utf-8'))
    if state['state']!='complete' or state['actual_guesses']!=100000000:raise ValueError('Incomplete formal stream')
    expected={p['guesses']:p for p in formal['checkpoints']}
    remaining,hits,snapshots=dict(labels),Counter(),{}
    digest=hashlib.sha256();n=0
    for_read=Path(state['guess_file'])
    with for_read.open('rb') as stream:
        for n,line in enumerate(stream,1):
            digest.update(line)
            matched=remaining.pop(line[:-1],None)
            if matched is not None:hits.update(matched)
            if n in expected:
                for site in range(4):
                    for dimension in DIMENSIONS:
                        count=sum(hits[i] for i,info in enumerate(groups) if info[:2]==(site,dimension))
                        if count!=expected[n]['scenarios'][site]['hits']:raise ValueError('Grouped hits differ from formal scores')
                snapshots[n]=dict(hits)
    if n!=100000000 or digest.hexdigest()!=state['prefix_sha256']:raise ValueError('Profile stream bytes/count differ')
    for budget,snapshot in snapshots.items():
        for ident,(site,dimension,category) in enumerate(groups):
            total,hit=denominators[ident],snapshot.get(ident,0)
            writer.writerow([method,source,evaluation.SITES[site],budget,dimension,category,total,hit,100*hit/total])
    return {'source':source,'method':method,'saved_candidate_sha256_equal':True,'all_site_checkpoint_dimension_totals_match':True,'groups':len(groups)}


def profiles(wait=False):
    out=leet.REPORTS/'feature_profile.csv'
    if out.exists():
        proof=json.loads((leet.REPORTS/'feature_verification.json').read_text(encoding='utf-8'))
        if proof['profile_sha256']!=model.sha256(out):raise ValueError('Existing feature CSV differs')
        return proof
    targets=data_adapter.load_targets();checks=[];start=time.perf_counter()
    temporary=out.with_suffix('.csv.part')
    with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['method','training_source','test_source','budget','dimension','category','targets','hits','success_rate_pct'])
        for source in exp.SOURCES:
            print(f'Preparing Leet explanatory labels: {source}',flush=True)
            labels,groups,denominators=source_labels(targets,source);gc.collect()
            for method in METHODS:
                if method==leet.METHOD and wait:wait_run(source)
                print(f'Profiling saved bytes: {method}/{source}',flush=True)
                checks.append(profile_stream(source,method,labels,groups,denominators,writer))
            del labels,groups,denominators;gc.collect()
    temporary.replace(out)
    proof={'data_fingerprint':targets['data_fingerprint'],'profile_sha256':model.sha256(out),'no_feedback_to_generation':True,'checks':checks,'elapsed_seconds_including_wait':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes()}
    leet.save_json(leet.REPORTS/'feature_verification.json',proof)
    definitions={k:v for k,v in features.DEFINITIONS.items() if k in DIMENSIONS or k in ('rare_structure_grouping','denominator','use')}
    definitions.update(grammar_structure='Canonical NEW Leet parser with original-source multiword vocabulary; the same source-specific grouping is applied to both guessers; not the old positional-PCFG grammar grouping',leet_structure_training_frequency='Canonical NEW structure frequency in the source-specific Leet training model: unseen,1-4,5-49,50+,unsupported',contains_internal_leet='yes iff the NEW canonical parser labels an A fragment containing a folded mapping character; earlier keyboard/year/context/email/website passes take precedence',dimensions=list(DIMENSIONS),structure_interpretation='Canonical path only; unseen canonical structure does not prove absolute marginal unreachability')
    leet.save_json(leet.REPORTS/'feature_definitions.json',definitions)
    return proof


def bar_chart(path,title,dimension,groups):
    data={method:{cat:100*h/n for (dim,cat),(h,n) in groups[method].items() if dim==dimension} for method in METHODS}
    sizes={cat:n for (dim,cat),(h,n) in groups[leet.BASELINE].items() if dim==dimension}
    cats=sorted(sizes,key=lambda c:-sizes[c])[:12]
    if dimension=='length':cats=['1-4','5-8','9-12','13-16','17-24','25-32']
    ceiling=max((data[m].get(c,0) for m in METHODS for c in cats),default=1)*1.15 or 1
    colors=('#2563eb','#e8790a');parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="580" viewBox="0 0 1100 580">','<rect width="100%" height="100%" fill="white"/>',f'<text x="75" y="32" font-family="Arial" font-size="20">{escape(title)}</text>','<text x="75" y="54" font-family="Arial" font-size="12">Pooled feature hit rate, 10M guesses in each of 8 scenarios; not the official macro ranking.</text>']
    for i in range(6):
        val=ceiling*i/5;y=390-300*i/5
        parts.extend([f'<path d="M75 {y} H1050" stroke="#e2e8f0"/>',f'<text x="66" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{val:.1f}%</text>'])
    slot=975/max(1,len(cats));bw=slot*.32
    for i,cat in enumerate(cats):
        center=75+(i+.5)*slot
        for j,m in enumerate(METHODS):
            val=data[m].get(cat,0);height=300*val/ceiling
            parts.append(f'<rect x="{center+(j-1)*bw:.2f}" y="{390-height:.2f}" width="{bw-1:.2f}" height="{height:.2f}" fill="{colors[j]}"><title>{escape(m)}: {val:.5f}%</title></rect>')
        parts.append(f'<text transform="translate({center:.2f},410) rotate(28)" font-family="Arial" font-size="12">{escape(cat)}</text>')
    for j,m in enumerate(METHODS):parts.append(f'<text x="75" y="{535+j*20}" fill="{colors[j]}" font-family="Arial" font-size="14">{m}</text>')
    parts.append('</svg>');path.write_text('\n'.join(parts),encoding='utf-8',newline='\n')


def finish(proof):
    if model.sha256(__file__)!=REPORT_SOURCE_SHA256:
        raise ValueError('Report source changed while this process was running; reuse the audited feature CSV in a fresh process')
    summaries=exp.summarize()
    if proof['data_fingerprint']!=summaries[leet.METHOD]['data_fingerprint']:raise ValueError('Feature/evaluation datasets differ')
    if len(proof['checks'])!=4:raise ValueError('Need four profile stream audits')
    metrics=[];comparisons=[]
    by={m:{p['guesses']:p for p in s['checkpoints']} for m,s in summaries.items()}
    for m,s in summaries.items():
        for p in s['checkpoints']:
            budget=p['guesses'];score=p['averages']['overall_pct'];old=by[leet.BASELINE][budget]['averages']['overall_pct']
            comparisons.append([m,budget,score,p['averages']['same_site_pct'],p['averages']['cross_site_pct'],score-old,(score/old-1)*100])
            for row in p['scenarios']:metrics.append([m,row['scenario_id'],row['train_source'],row['test_source'],budget,row['hits'],row['targets'],row['success_rate_pct']])
    evaluation.write_csv(leet.REPORTS/'metrics.csv',['method','scenario_id','training_source','test_source','budget','hits','targets','success_rate_pct'],metrics)
    evaluation.write_csv(leet.REPORTS/'comparison.csv',['method','budget','eight_scenario_mean_pct','same_site_mean_pct','cross_site_mean_pct','delta_vs_baseline_pp','relative_change_pct'],comparisons)
    groups=defaultdict(lambda:defaultdict(lambda:[0,0]))
    with (leet.REPORTS/'feature_profile.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['budget']!='10000000':continue
            v=groups[row['method']][row['dimension'],row['category']];v[0]+=int(row['hits']);v[1]+=int(row['targets'])
    figures=leet.REPORTS/'figures';figures.mkdir(exist_ok=True)
    evaluation.write_svg(figures/'overall_curves.svg','B: original PCFG vs Leet joint masks',[{'name':m,'points':[(p['guesses'],p['overall_pct']) for p in s['average_curve']]} for m,s in summaries.items()])
    for dimension in ('length','composition','character_structure','adjacent_character_repeat','substring_repeat','leet_structure_training_frequency','contains_internal_leet'):
        bar_chart(figures/(dimension+'.svg'),'Leet PCFG feature profile: '+dimension,dimension,groups)
    runtimes={m:{} for m in METHODS}
    for source in exp.SOURCES:
        for method in METHODS:
            state_path=model.ARTIFACTS/'runs'/method/f'{source}.json' if method==leet.BASELINE else exp.paths(source)[0]
            state=json.loads(state_path.read_text(encoding='utf-8'))
            runtimes[method][source]={'generation':state['runtime'],'generation_and_evaluation_wall_seconds':state['wall_seconds'],'candidate_sha256':state['prefix_sha256'],'prefix_hashes':state['prefix_hashes'],'concurrent_with_other_run':state.get('concurrent_with_other_run',False)}
        runtimes[leet.METHOD][source]['training']=json.loads((leet.ART/'models'/source/'metadata.json').read_text(encoding='utf-8'))
    leet.save_json(leet.REPORTS/'runtime.json',{'methods':runtimes,'note':'New generation clocks include stdout/evaluator backpressure and the recorded concurrent run workload. Baseline times are imported historical measurements, not a controlled isolated speed comparison. Leet training cost includes rebuilding/checking original structure and terminal statistics, in addition to new model training; old baseline training peak memory was not recorded. Feature profiling may overlap generation. No GPU used.'})
    leet.save_json(leet.REPORTS/'environment.json',{'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'gpu_used':False,'dependencies':'Python standard library + pinned original PCFG code'})
    duplicates=[]
    for method in METHODS:
        for source in exp.SOURCES:
            path=model.ARTIFACTS/'runs'/method/f'{source}.json' if method==leet.BASELINE else exp.paths(source)[0]
            state=json.loads(path.read_text(encoding='utf-8'))
            seen=set();number=0
            with Path(state['guess_file']).open('rb') as stream:
                for number,line in enumerate(islice(stream,1000000),1):seen.add(line)
            if number!=1000000:raise ValueError('Incomplete duplication-check prefix')
            duplicates.append({'method':method,'source':source,'emitted':number,'unique':len(seen),'duplicate_lines':number-len(seen),'duplicate_pct':100*(number-len(seen))/number})
            del seen
    leet.save_json(leet.REPORTS/'generation_duplicate_check.json',{'test_targets_read':False,'prefix_only':1000000,'checks':duplicates})
    delta=by[leet.METHOD][10000000]['averages']['overall_pct']-by[leet.BASELINE][10000000]['averages']['overall_pct']
    best=max(METHODS,key=lambda m:summaries[m]['ranking_key'])
    text=['# B：Leet联合掩码PCFG实测','',f'按课程1000万→100万→1亿的排序，本轮最高为**{LABELS[best]}**。Leet在1000万次的八场景平均相对基线变化为**{delta:+.6f}个百分点**。','', '| 方法 | 100万 | 1000万 | 1亿 |','|---|---:|---:|---:|']
    for m in METHODS:text.append('| '+LABELS[m]+' | '+' | '.join(f"{by[m][b]['averages']['overall_pct']:.6f}%" for b in evaluation.CHECKPOINTS)+' |')
    changes=[b['success_rate_pct']-a['success_rate_pct'] for a,b in zip(by[leet.BASELINE][10000000]['scenarios'],by[leet.METHOD][10000000]['scenarios'])]
    improved=sum(v>0 for v in changes);declined=sum(v<0 for v in changes)
    text+=['',f'1000万次下，**{improved}/8个场景提升、{declined}/8个场景退步**，因此总体均值更高不能解释为逐场景稳定提升。两训练来源始终使用同一冻结方法。','', '| 方法（1000万次） | 同站均值 | 跨站均值 |','|---|---:|---:|']
    for m in METHODS:
        average=by[m][10000000]['averages']
        text.append(f"| {LABELS[m]} | {average['same_site_pct']:.6f}% | {average['cross_site_pct']:.6f}% |")
    text+=['', '这是一轮预先固定的单因素工程实验，没有测试集调参。负结果同样完整保留；提升仅限当前课程划分，不宣称普遍优于所有PCFG。','', '## 方法与复现边界','', '映射为0→o、1→i、3→e、4→a、5→s、7→t、@→a、$→s、!→i。只在先前识别流程留下的未分类片段中，折叠首尾均为ASCII字母的连续字母/Leet串；数字或符号后缀保持原样。键盘、邮箱、网站、年份和上下文模式保持原来的识别顺序。','', '多词检测器仍使用原始训练记录、原始阈值及算法。字母终结符使用折叠词形；一个联合掩码记录大小写或原位置的Leet字面字符。整体结构和终结符计数按新解析重新训练。生成复用固定的概率队列，针对掩码恢复输出；每条重复推导照常占预算。','', '掩码是按长度共享的位置变换，作用于其他词形时不保证替换位置仍对应同一个语义字母，可能产生不自然的拼写或重复；这是模型的显式假设，不将其说成语义验证。score/log_prob只返回规范解析的推导概率，不是所有歧义推导之和，得分为0不表示所有路径不可达。','', '代码参考Cpcfg的折叠/掩码思想；本实现的联合掩码不同于其分离的大小写与Leet掩码，也不同于TIFS论文的候选后处理。它不是论文完整复现。没有位置条件、Markov、外部词典或预训练模型。','', '## 训练与机械核验','']
    for source in exp.SOURCES:
        meta=runtimes[leet.METHOD][source]['training']
        text.append(f"- {source}：训练{meta['training_records']:,}条，Leet改变{meta['leet_changed_records']:,}条记录、{meta['leet_changed_sections']:,}个片段；训练及控制核验{meta['training_seconds']:.2f}秒，峰值{meta['peak_memory_bytes']/1048576:.1f}MiB，私有模型{meta['model_bytes']/1048576:.2f}MiB。关闭Leet后的结构及全部终结符概率逐项匹配基线。")
    text+=['','两来源均通过10万条合法性、前1000条重复生成一致性检查；新掩码展开器作用于原始语法时，10万条前缀与原始基线逐字节一致。config.json在新成绩产生前冻结；原有位置模型配置和结果未改动。','', '## 八场景（1000万次）','', '| 训练→测试 | 原始PCFG | Leet | 差值（百分点） |','|---|---:|---:|---:|']
    for a,b in zip(by[leet.BASELINE][10000000]['scenarios'],by[leet.METHOD][10000000]['scenarios']):
        text.append(f"| {a['train_source']}→{a['test_source']} | {a['success_rate_pct']:.3f}% | {b['success_rate_pct']:.3f}% | {b['success_rate_pct']-a['success_rate_pct']:+.3f} |")
    text+=['','## 能力画像','', 'feature_profile.csv保留各训练来源、测试来源、预算、类别的目标数与命中数。字符结构的小组按单测试集少于100个目标合并为other_small_groups，仅由分母决定。下面按八场景合并类别实例描述，官方总体成绩仍用八场景算术平均；完整命中总数在每个维度和计分点都独立重建了正式结果。','', '语法及频次画像统一使用新Leet解析器，两个猜测器采用相同的来源相关分组；它与旧位置模型的语法画像定义不同。通用字符结构、长度、组成及重复特征保持同一定义。画像只作解释，不反馈给训练、参数或规则选择。','']
    for dimension in ('length','composition','contains_internal_leet','leet_structure_training_frequency','adjacent_character_repeat','substring_repeat'):
        text+=['### '+dimension,'','| 类别 | 目标实例数 | 基线 | Leet | 差值（百分点） |','|---|---:|---:|---:|---:|']
        cats=sorted((cat for dim,cat in groups[leet.BASELINE] if dim==dimension),key=lambda c:-groups[leet.BASELINE][dimension,c][1])
        for cat in cats:
            h,n=groups[leet.BASELINE][dimension,cat];new,total=groups[leet.METHOD][dimension,cat]
            if n!=total:raise ValueError('Method profile denominators differ')
            text.append(f'| {cat} | {n} | {100*h/n:.3f}% | {100*new/n:.3f}% | {100*(new-h)/n:+.3f} |')
        text+=['']
    text+=['## 前100万输出的重复率','', '| 来源／方法 | 重复行数 | 重复比例 |','|---|---:|---:|']
    for row in duplicates:text.append(f"| {row['source']}／{LABELS[row['method']]} | {row['duplicate_lines']} | {row['duplicate_pct']:.4f}% |")
    text+=['', '该统计只描述前100万行，不外推1000万或1亿；重复行已在正式测评中占用预算，未事后去重重算成绩。','', '## 效率与交付','', 'runtime.json记录1M/10M/100M实测时间与生成进程峰值内存。新模型的训练时间含严格控制核验开销，基线生成时间来自历史运行；新生成可能并发，管道包含评测回压，画像也可能与生成重叠。因此这些时间不用于宣称单独算法的加速倍数。历史基线训练峰值未知。','', '全部完整候选、终结符词表、多词模型和日志留在D盘忽略目录；仓库只提交代码、结构/分组统计、配置及核验信息。复现步骤见src/models/pcfg/LEET_README.md。','', '## 来源','', '- [Leet Usage and Its Effect on Password Security，TIFS 2021](https://doi.org/10.1109/TIFS.2021.3050066)','- [Cpcfg固定工程参考](https://github.com/Cynosureprime/Cpcfg/tree/257922de4af2c53f6458a3286009646b074a6024)','- [固定上游PCFG实现](https://github.com/lakiw/pcfg_cracker/tree/'+model.COMMIT+')','']
    (leet.REPORTS/'analysis.md').write_text('\n'.join(text),encoding='utf-8',newline='\n')
    leet.save_json(leet.REPORTS/'verification.json',{'all_methods_ranking_ready':True,'best_method':best,'official_metric_rows':len(metrics),'full_streams_audited':4,'guesses_each':100000000,'feature_checks':proof['checks'],'feature_profile_sha256':proof['profile_sha256'],'frozen_config_sha256':model.sha256(leet.REPORTS/'config.json'),'data_fingerprint':summaries[best]['data_fingerprint'],'report_source_sha256':REPORT_SOURCE_SHA256,'improved_scenarios_10M':improved,'declined_scenarios_10M':declined})
    print(json.dumps({'best_method':best,'delta_10M_pp':delta,'report':str(leet.REPORTS/'analysis.md')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-runs',action='store_true')
    args=parser.parse_args()
    exp.freeze()
    if (leet.REPORTS/'analysis.md').exists():raise FileExistsError('Final analysis already exists')
    proof=profiles(args.wait_for_runs)
    finish(proof)
