"""Four-method comparison with verified reuse of common legacy profiles."""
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
import round3_model as r3
import round3_experiment as exp
import features
import evaluate_guesses as evaluation

REPORT_SHA=model.sha256(__file__)
DIMENSIONS=('length','composition','character_structure','adjacent_character_repeat','substring_repeat')
LABELS={leet.BASELINE:'原始PCFG',leet.METHOD:'Leet联合掩码',r3.INTERP:'基线＋Leet参数插值50:50',r3.CHUNK:'BPE4096 Chunk-PCFG'}


def labels_for_targets(targets):
    labels,index,groups,denominators={}, {}, [],Counter()
    for word,site in targets['lookup'].items():
        ids=[]
        for dimension,category in features.common_features(word).items():
            key=site,dimension,category
            if key not in index:index[key]=len(groups);groups.append(key)
            group=index[key];denominators[group]+=1;ids.append(group)
        labels[word]=tuple(ids)
    groups,denominators=features.compact_structure_groups(labels,groups,denominators)
    for site in range(4):
        for dimension in DIMENSIONS:
            assert sum(denominators[i] for i,key in enumerate(groups) if key[:2]==(site,dimension))==100000
    return labels,groups,denominators


def reuse_parent_profiles(writer,groups,denominators,fingerprint):
    path=leet.REPORTS/'feature_profile.csv'
    proof=json.loads((leet.REPORTS/'feature_verification.json').read_text(encoding='utf-8'))
    if model.sha256(path)!=proof['profile_sha256'] or proof['data_fingerprint']!=fingerprint:raise ValueError('Parent feature proof invalid')
    expected={(evaluation.SITES[site],dim,cat):denominators[i] for i,(site,dim,cat) in enumerate(groups)}
    formal={}
    for method in exp.OLD_METHODS:
        for source in exp.SOURCES:
            result=json.loads(exp.result_path(method,source).read_text(encoding='utf-8'))
            for point in result['checkpoints']:
                for row in point['scenarios']:formal[method,source,row['test_source'],point['guesses']]=row['hits']
    totals=defaultdict(lambda:[0,0]);keys=set();written=0
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['dimension'] not in DIMENSIONS:continue
            method,source,site=row['method'],row['training_source'],row['test_source']
            if method not in exp.OLD_METHODS or source not in exp.SOURCES:raise ValueError('Unknown reused method/source')
            budget=int(row['budget']);dimension,category=row['dimension'],row['category'];n,h=int(row['targets']),int(row['hits'])
            key=method,source,site,budget,dimension,category
            if key in keys or expected.get((site,dimension,category))!=n or not 0<=h<=n:raise ValueError('Reused category definition/denominator differs')
            keys.add(key);totals[key[:5]][0]+=n;totals[key[:5]][1]+=h
            writer.writerow([method,source,site,budget,dimension,category,n,h,100*h/n]);written+=1
    if len(totals)!=2*2*4*3*len(DIMENSIONS):raise ValueError('Missing parent grouped totals')
    for key,(n,h) in totals.items():
        if n!=100000 or h!=formal[key[:4]]:raise ValueError('Reused grouped hits do not reconstruct parent results')
    return {'parent_csv_sha256':proof['profile_sha256'],'category_denominators_equal':True,'formal_group_totals_equal':True,'reused_rows':written,'verified_group_totals':len(totals)}


def wait_run(method,source):
    last=0
    while True:
        path=exp.state_path(method,source)
        if path.exists():
            state=json.loads(path.read_text(encoding='utf-8'))
            if state['state']=='complete':return
            if state['state']=='failed':raise ValueError(f'Run failed: {method}/{source}')
        if time.monotonic()-last>=30:
            print(f'Waiting for completed stream: {method}/{source}',flush=True);last=time.monotonic()
        time.sleep(5)


def profile_new(method,source,labels,groups,denominators,writer):
    state=json.loads(exp.state_path(method,source).read_text(encoding='utf-8'))
    formal=json.loads(exp.result_path(method,source).read_text(encoding='utf-8'))
    if state['state']!='complete' or state['actual_guesses']!=100000000:raise ValueError('Incomplete new run')
    remaining,hits,digest=dict(labels),Counter(),hashlib.sha256();snapshots={};number=0
    expected={p['guesses']:p for p in formal['checkpoints']}
    with Path(state['guess_file']).open('rb') as stream:
        for number,line in enumerate(stream,1):
            digest.update(line);ids=remaining.pop(line[:-1],None)
            if ids is not None:hits.update(ids)
            if number in expected:
                for site in range(4):
                    for dimension in DIMENSIONS:
                        h=sum(hits[i] for i,key in enumerate(groups) if key[:2]==(site,dimension))
                        if h!=expected[number]['scenarios'][site]['hits']:raise ValueError('New grouped hits differ from official evaluation')
                snapshots[number]=dict(hits)
    if number!=100000000 or digest.hexdigest()!=state['prefix_sha256']:raise ValueError('New candidate bytes/count changed')
    for budget,snapshot in snapshots.items():
        for i,(site,dimension,category) in enumerate(groups):
            n,h=denominators[i],snapshot.get(i,0)
            writer.writerow([method,source,evaluation.SITES[site],budget,dimension,category,n,h,100*h/n])
    return {'method':method,'source':source,'saved_bytes_sha256_equal':True,'all_group_totals_reconstruct_official_hits':True,'groups':len(groups)}


def profiles(wait):
    output=r3.REPORTS/'feature_profile.csv'
    if output.exists():
        proof=json.loads((r3.REPORTS/'feature_verification.json').read_text(encoding='utf-8'))
        if proof['profile_sha256']!=model.sha256(output):raise ValueError('Feature CSV changed')
        return proof
    start=time.perf_counter();targets=exp.read_targets()
    print('Preparing shared explanatory labels',flush=True)
    labels,groups,denominators=labels_for_targets(targets);gc.collect()
    temporary=output.with_suffix('.csv.part');checks=[]
    with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['method','training_source','test_source','budget','dimension','category','targets','hits','success_rate_pct'])
        reused=reuse_parent_profiles(writer,groups,denominators,targets['data_fingerprint'])
        for method in r3.METHODS:
            for source in exp.SOURCES:
                if wait:wait_run(method,source)
                print(f'Profiling saved bytes: {method}/{source}',flush=True)
                checks.append(profile_new(method,source,labels,groups,denominators,writer))
    temporary.replace(output)
    proof={'data_fingerprint':targets['data_fingerprint'],'profile_sha256':model.sha256(output),'parent_profile_reuse':reused,'new_stream_checks':checks,'report_source_sha256_at_profile_start':REPORT_SHA,'elapsed_seconds_including_wait':time.perf_counter()-start,'peak_memory_bytes':model.peak_memory_bytes(),'no_feedback_to_generation':True}
    leet.save_json(r3.REPORTS/'feature_verification.json',proof)
    definitions={key:features.DEFINITIONS[key] for key in DIMENSIONS}
    definitions.update(denominator=features.DEFINITIONS['denominator'],rare_structure_grouping='Only character_structure categories with fewer than100 targets in a test site are pooled as other_small_groups, using denominators only. Definitions and denominators checked against reused profiles.',use='explanatory only, never parameter or candidate selection',grammar_scope='Only five common character dimensions compared; BPE canonical training templates are separately reported, not equated with original/Leet templates.')
    leet.save_json(r3.REPORTS/'feature_definitions.json',definitions)
    return proof


def bars(path,dimension,groups):
    cats={category:n for (dim,category),(h,n) in groups[leet.BASELINE].items() if dim==dimension}
    categories=sorted(cats,key=lambda c:-cats[c])[:12]
    if dimension=='length':categories=['1-4','5-8','9-12','13-16','17-24','25-32']
    colors=('#2563eb','#e8790a','#059669','#9333ea')
    data={m:{cat:100*groups[m][dimension,cat][0]/groups[m][dimension,cat][1] if groups[m][dimension,cat][1] else 0 for cat in categories} for m in exp.ALL_METHODS}
    ceiling=max((data[m][c] for m in exp.ALL_METHODS for c in categories),default=1)*1.15 or 1
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="620" viewBox="0 0 1120 620">','<rect width="100%" height="100%" fill="white"/>',f'<text x="80" y="30" font-family="Arial" font-size="20">PCFG comparison: {dimension}</text>','<text x="80" y="53" font-family="Arial" font-size="12">Pooled category hit rates across 8 scenarios at10M; official ranking uses the scenario macro mean.</text>']
    for i in range(6):
        y=395-310*i/5
        parts.extend([f'<path d="M80 {y} H1075" stroke="#e2e8f0"/>',f'<text x="70" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{ceiling*i/5:.1f}%</text>'])
    slot=995/max(1,len(categories));bw=slot*.19
    for i,category in enumerate(categories):
        center=80+(i+.5)*slot
        for j,m in enumerate(exp.ALL_METHODS):
            value=data[m][category];height=310*value/ceiling
            parts.append(f'<rect x="{center+(j-2)*bw:.2f}" y="{395-height:.2f}" width="{bw-1:.2f}" height="{height:.2f}" fill="{colors[j]}"><title>{m}: {value:.5f}%</title></rect>')
        parts.append(f'<text transform="translate({center:.2f},415) rotate(-30)" text-anchor="end" font-family="Arial" font-size="12">{escape(category)}</text>')
    for i,m in enumerate(exp.ALL_METHODS):parts.append(f'<text x="80" y="{528+i*20}" fill="{colors[i]}" font-family="Arial" font-size="14">{m}</text>')
    parts.append('</svg>');path.write_text('\n'.join(parts),encoding='utf-8',newline='\n')


def finish(proof):
    if model.sha256(__file__)!=REPORT_SHA:raise ValueError('Report source changed during process; reuse audited CSV in a fresh process')
    summaries=exp.summarize()
    if proof['data_fingerprint']!=summaries[r3.INTERP]['data_fingerprint'] or len(proof['new_stream_checks'])!=4:raise ValueError('Incomplete profile/evaluation proof')
    by={m:{p['guesses']:p for p in s['checkpoints']} for m,s in summaries.items()};metrics=[];comparison=[]
    for m,s in summaries.items():
        for p in s['checkpoints']:
            n=p['guesses'];a=p['averages'];old=by[leet.BASELINE][n]['averages']['overall_pct'];prior=by[leet.METHOD][n]['averages']['overall_pct']
            comparison.append([m,n,a['overall_pct'],a['same_site_pct'],a['cross_site_pct'],a['overall_pct']-old,a['overall_pct']-prior])
            for row in p['scenarios']:metrics.append([m,row['scenario_id'],row['train_source'],row['test_source'],n,row['hits'],row['targets'],row['success_rate_pct']])
    evaluation.write_csv(r3.REPORTS/'metrics.csv',['method','scenario_id','training_source','test_source','budget','hits','targets','success_rate_pct'],metrics)
    evaluation.write_csv(r3.REPORTS/'comparison.csv',['method','budget','eight_scenario_mean_pct','same_site_mean_pct','cross_site_mean_pct','delta_vs_baseline_pp','delta_vs_leet_pp'],comparison)
    groups=defaultdict(lambda:defaultdict(lambda:[0,0]))
    with (r3.REPORTS/'feature_profile.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['budget']!='10000000':continue
            v=groups[row['method']][row['dimension'],row['category']];v[0]+=int(row['hits']);v[1]+=int(row['targets'])
    folder=r3.REPORTS/'figures';folder.mkdir(exist_ok=True)
    evaluation.write_svg(folder/'overall_curves.svg','B: original, Leet, interpolation and raw BPE PCFG',[{'name':m,'points':[(p['guesses'],p['overall_pct']) for p in s['average_curve']]} for m,s in summaries.items()])
    for dimension in DIMENSIONS:bars(folder/(dimension+'.svg'),dimension,groups)
    runtimes={m:{} for m in exp.ALL_METHODS};duplicates=[]
    for m in exp.ALL_METHODS:
        for source in exp.SOURCES:
            state=json.loads(exp.state_path(m,source).read_text(encoding='utf-8'))
            runtimes[m][source]={'generation':state['runtime'],'generation_and_evaluation_wall_seconds':state['wall_seconds'],'candidate_sha256':state['prefix_sha256'],'prefix_hashes':state['prefix_hashes'],'concurrent':state.get('concurrent_with_other_source',state.get('concurrent_with_other_run',False))}
            seen=set();count=0
            with Path(state['guess_file']).open('rb') as stream:
                for count,line in enumerate(islice(stream,1000000),1):seen.add(line)
            if count!=1000000:raise ValueError('Short duplicate audit prefix')
            duplicates.append({'method':m,'source':source,'prefix':count,'duplicate_lines':count-len(seen),'duplicate_pct':100*(count-len(seen))/count})
    training={s:json.loads((r3.ART/'models'/s/'metadata.json').read_text(encoding='utf-8')) for s in exp.SOURCES}
    leet.save_json(r3.REPORTS/'runtime.json',{'methods':runtimes,'chunk_training':training,'interpolation_training':'Reuses two previously trained models; no separate model fitting, but requires both parent artifacts. Construction/loading included in generator load time.','note':'Prior timings are historical. New source workers and profiling may overlap. Generator clocks include evaluator/stdout backpressure; no controlled isolated speed claim. Chunk training includes BPE and lossless counting. No GPU used.'})
    leet.save_json(r3.REPORTS/'generation_duplicate_check.json',{'test_targets_read':False,'prefix_only':1000000,'checks':duplicates})
    leet.save_json(r3.REPORTS/'environment.json',{'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'tokenizers_version':r3.dependency.VERSION,'gpu_used':False})
    best=max(exp.ALL_METHODS,key=lambda m:summaries[m]['ranking_key'])
    text=['# B：概率插值与Chunk-PCFG新一轮实验','',f'按课程1000万→100万→1亿的优先级，本轮四种方法最高为**{LABELS[best]}**。两种新方法均已完成两训练来源、四测试集和三个计分点；没有根据测试成绩调权或搜索词表规模。','', '| 方法 | 100万 | 1000万 | 1亿 |','|---|---:|---:|---:|']
    for m in exp.ALL_METHODS:text.append('| '+LABELS[m]+' | '+' | '.join(f"{by[m][n]['averages']['overall_pct']:.6f}%" for n in evaluation.CHECKPOINTS)+' |')
    text+=['','## 两项预先固定的新方法','', '参数插值：对原始PCFG和Leet的结构概率、同名条件终结符分布分别按50:50插值；支持集合取并集，仅一方存在的条件表使用该方归一化分布。结果仍是一个PCFG，避免把两份完整字典简单拼接。它不是完整口令概率的混合，也不是Markov-PCFG联合模型。两训练来源使用同一固定权重。','', 'Chunk-PCFG：各自只用100万训练记录训练原始BPE，词表上限4096、最小频次5，单线程，无标准化、预切分、特殊词或dropout。学习的片段可跨字母、数字、符号类别；按L/U/D/S单类和DM/TM/FM混合类别及长度学习模板与终结符。直接保留片段大小写，不再单独学习大小写掩码。','', 'Chunk方法参考CCS2021的片段建模思想，但采用固定词表规模，未复现PwdSegment的平均长度停止规则。全部候选实际生成并逐行测评，未用蒙特卡洛估计代替。两个新方法均按推导概率降序输出，重复候选照常占预算；没有对字符串的所有歧义推导求和后排序。','', '## 场景差异（1000万次）','', '| 训练→测试 | 基线 | Leet | 参数插值 | Chunk |','|---|---:|---:|---:|---:|']
    for i,a in enumerate(by[leet.BASELINE][10000000]['scenarios']):text.append(f"| {a['train_source']}→{a['test_source']} | "+' | '.join(f"{by[m][10000000]['scenarios'][i]['success_rate_pct']:.3f}%" for m in exp.ALL_METHODS)+' |')
    text+=['','| 方法 | 相对基线提升／退步场景数 | 同站均值 | 跨站均值 |','|---|---:|---:|---:|']
    for m in exp.ALL_METHODS:
        deltas=[b['success_rate_pct']-a['success_rate_pct'] for a,b in zip(by[leet.BASELINE][10000000]['scenarios'],by[m][10000000]['scenarios'])]
        avg=by[m][10000000]['averages']
        text.append(f"| {LABELS[m]} | {sum(d>0 for d in deltas)}／{sum(d<0 for d in deltas)} | {avg['same_site_pct']:.6f}% | {avg['cross_site_pct']:.6f}% |")
    text+=['','总体均值与逐场景稳定性分别报告；没有按测试站点或已知成绩选择不同权重或方法来重组新成绩。所有负结果保留。连续使用同一课程划分的探索性结果不能单独证明对未知网站普遍有效。','', '## 训练、效率与机械检查','']
    for source,meta in training.items():text.append(f"- {source}：BPE及计数{meta['training_seconds']:.2f}秒，峰值{meta['peak_memory_bytes']/1048576:.1f}MiB，模型{meta['model_bytes']/1048576:.2f}MiB；{meta['structure_types']:,}种模板，平均每条{meta['chunks_per_password_mean']:.3f}个片段。全部100万训练记录均无损还原，包括大小写及前后空格。")
    text+=['', '每个新方法和来源都通过10万条合法输出与前1000条重复一致性检查；插值权重端点1和0分别与原始PCFG、Leet的10万条前缀逐字节一致。配置、模型、代码和依赖在新成绩产生前冻结。','', '先单独初始化评测视图，再由工作进程只读加载，避免公共清单并发写入。每路完整1亿候选均与保存字节SHA核验；每个维度的分组命中独立重建正式成绩。baseline/Leet的五项通用画像仅在原CSV哈希、类别分母和正式总分均核对后复用。','', 'runtime.json给出训练、加载、生成、管道评测计时及峰值内存。旧方法计时来自历史运行，新来源工作进程和画像可能并发，不能当作隔离条件下的算法速度对照。插值不新增拟合，但依赖两套已训练父模型；Chunk使用新CPU分词库，不下载预训练模型或额外语料。','', '## 五个通用特征维度（1000万次）','', '类别内按八场景目标实例合并计算，仅用于画像；官方排名仍用八场景算术平均。只比较长度、字符组成、字符结构、相邻重复、重复子串；BPE训练模板另存统计，不与旧语法模板直接等同。细字符结构类别按单测试集目标数少于100合并，合并仅依据分母。','']
    for dimension in DIMENSIONS:
        text+=['### '+dimension,'']
        sizes={cat:n for (dim,cat),(h,n) in groups[leet.BASELINE].items() if dim==dimension}
        cats=sorted(sizes,key=lambda c:-sizes[c])[:12]
        text+=['| 类别 | 目标实例数 | 基线 | Leet | 参数插值 | Chunk |','|---|---:|---:|---:|---:|---:|']
        for cat in cats:
            n=sizes[cat]
            if any(groups[m][dimension,cat][1]!=n for m in exp.ALL_METHODS):raise ValueError('Feature denominators differ')
            text.append(f'| {cat} | {n} | '+' | '.join(f'{100*groups[m][dimension,cat][0]/n:.3f}%' for m in exp.ALL_METHODS)+' |')
        text+=['']
    text+=['## 前100万输出重复率','', '| 来源／方法 | 重复行数 | 重复比例 |','|---|---:|---:|']
    for row in duplicates:text.append(f"| {row['source']}／{LABELS[row['method']]} | {row['duplicate_lines']} | {row['duplicate_pct']:.4f}% |")
    text+=['','只检查100万前缀，不外推更大预算；重复行已计入正式预算，没有事后去重重算。完整候选、词表、BPE模型、依赖二进制和日志留在D盘忽略目录，Git仅包含代码和聚合统计。复现说明见src/models/pcfg/ROUND3_README.md。','', '## 参考','', '- [Chunk-Level Password Guessing，CCS2021](https://doi.org/10.1145/3460120.3484743)','- [tokenizers固定版本0.22.1](https://pypi.org/project/tokenizers/0.22.1/)','- [固定上游PCFG代码](https://github.com/lakiw/pcfg_cracker/tree/'+model.COMMIT+')','']
    (r3.REPORTS/'analysis.md').write_text('\n'.join(text),encoding='utf-8',newline='\n')
    leet.save_json(r3.REPORTS/'verification.json',{'all_methods_ranking_ready':True,'best_method':best,'metric_rows':len(metrics),'new_full_streams_audited':4,'guesses_each':100000000,'new_profile_checks':proof['new_stream_checks'],'parent_profile_reuse':proof['parent_profile_reuse'],'feature_profile_sha256':proof['profile_sha256'],'frozen_config_sha256':model.sha256(r3.REPORTS/'config.json'),'report_source_sha256':REPORT_SHA,'data_fingerprint':summaries[best]['data_fingerprint']})
    print(json.dumps({'best_method':best,'ranking_keys':{m:summaries[m]['ranking_key'] for m in exp.ALL_METHODS},'report':str(r3.REPORTS/'analysis.md')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait-for-runs',action='store_true');args=parser.parse_args()
    exp.freeze()
    if (r3.REPORTS/'analysis.md').exists():raise FileExistsError('Final report exists')
    proof=profiles(args.wait_for_runs);finish(proof)
