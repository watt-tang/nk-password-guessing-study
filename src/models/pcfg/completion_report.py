"""Assemble the complete B handoff after formal, profile and clean rebuild checks."""
from collections import Counter,defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import model
import leet_model as leet
import round3_experiment as parent
import completion_model as cm
import completion_experiment as exp
import completion_profiles as profiles
import evaluate_guesses as evaluation

METHODS=(*model.METHODS,leet.METHOD,*cm.r3.METHODS,cm.METHOD)
LABELS={model.METHODS[0]:'原始PCFG',model.METHODS[1]:'位置条件PCFG',model.METHODS[2]:'位置条件＋回退',leet.METHOD:'Leet联合掩码',cm.r3.INTERP:'50:50参数插值',cm.r3.CHUNK:'BPE4096片段PCFG',cm.METHOD:'结构先验10%平滑'}


def result_path(method,source):
    if method==cm.METHOD:return exp.paths(source)[2]/'result.json'
    if method in model.METHODS:return parent.original.REPORTS/'runs'/method/source/'result.json'
    return parent.result_path(method,source)


def chart(path,dimension,pooled):
    methods=profiles.METHODS
    sizes={cat:n for (d,cat),(h,n) in pooled[methods[0]].items() if d==dimension}
    cats=sorted(sizes,key=lambda c:-sizes[c])[:12]
    maximum=max((100*pooled[m][dimension,c][0]/sizes[c] for m in methods for c in cats),default=1)*1.15 or 1
    colors=('#2563eb','#059669','#b45309');parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="660" viewBox="0 0 1200 660">','<rect width="1200" height="660" fill="white"/>',f'<text x="80" y="32" font-family="Arial" font-size="20">Canonical PCFG comparison: {escape(dimension)}</text>','<text x="80" y="54" font-family="Arial" font-size="12">Pooled category hit rates at10M; official ranking uses eight-scenario macro means.</text>']
    for i in range(6):
        y=400-310*i/5;parts.extend([f'<path d="M80 {y} H1150" stroke="#ddd"/>',f'<text x="70" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{maximum*i/5:.2f}%</text>'])
    slot=1070/max(1,len(cats));width=slot*.25
    for i,c in enumerate(cats):
        center=80+(i+.5)*slot
        for j,m in enumerate(methods):
            h,n=pooled[m][dimension,c]
            if n!=sizes[c]:raise ValueError('Unequal plot denominator')
            value=100*h/n;height=310*value/maximum
            parts.append(f'<rect x="{center+(j-1.5)*width:.2f}" y="{400-height:.2f}" width="{width-1:.2f}" height="{height:.2f}" fill="{colors[j]}"><title>{m}: {value:.6f}%</title></rect>')
        parts.append(f'<text transform="translate({center:.2f},420) rotate(25)" font-family="Arial" font-size="11">{escape(c)}</text>')
    for j,m in enumerate(methods):parts.append(f'<text x="80" y="{582+j*21}" fill="{colors[j]}" font-family="Arial" font-size="14">{m}</text>')
    parts.append('</svg>');path.write_text('\n'.join(parts),encoding='utf-8',newline='\n')


def main():
    exp.freeze();root=cm.REPORTS
    if (root/'analysis.md').exists():raise FileExistsError('Final completion report exists')
    data=json.loads((root/'data_verification.json').read_text(encoding='utf-8'))
    clean=json.loads((root/'clean_reproduction.json').read_text(encoding='utf-8'))
    if not data['all_six_files_replayed_byte_for_byte'] or not data['shared_manifest_unchanged'] or len(clean['checks'])!=14 or not all(r['fresh_model_prefix_exactly_equal'] for r in clean['checks']):raise ValueError('Missing data/clean reproduction proof')
    summaries={};metrics=[];expected={}
    for method in METHODS:
        results=[json.loads(result_path(method,s).read_text(encoding='utf-8')) for s in exp.SOURCES]
        s=evaluation.combine_results(*results)
        if not s['ranking_ready']:raise ValueError('Missing formal budget')
        summaries[method]=s
        for point in s['checkpoints']:
            for row in point['scenarios']:
                expected[method,row['train_source'],row['test_source'],point['guesses']]=row['hits']
                metrics.append([method,row['scenario_id'],row['train_source'],row['test_source'],point['guesses'],row['hits'],row['targets'],row['success_rate_pct']])
    if len(metrics)!=168 or len({s['data_fingerprint'] for s in summaries.values()})!=1:raise ValueError('Wrong score cardinality/fingerprint')
    evaluation.write_csv(root/'all_methods_metrics.csv',['method','scenario_id','training_source','test_source','budget','hits','targets','success_rate_pct'],metrics)
    leet.save_json(root/'all_methods_summary.json',summaries)
    totals=defaultdict(lambda:[0,0]);pooled=defaultdict(lambda:defaultdict(lambda:[0,0]));keys=set();checks=[];count=0
    with (root/'feature_profile.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out,lineterminator='\n');writer.writerow(['method','training_source','test_source','budget','dimension','category','targets','hits','success_rate_pct'])
        for source in exp.SOURCES:
            path=root/'profiles'/f'{source}.csv';proof=json.loads(path.with_suffix('.verification.json').read_text(encoding='utf-8'))
            if proof['csv_sha256']!=model.sha256(path) or proof['report_source_sha256']!=model.sha256(HERE/'completion_profiles.py'):raise ValueError('Stale profile bytes/code')
            checks.extend(proof['checks'])
            with path.open(encoding='utf-8-sig',newline='') as stream:
                for row in csv.DictReader(stream):
                    m,site,dim,cat=row['method'],row['test_source'],row['dimension'],row['category'];budget=int(row['budget']);n,h=int(row['targets']),int(row['hits'])
                    key=m,source,site,budget,dim,cat
                    if key in keys or not 0<=h<=n or n<=0 or not math.isclose(float(row['success_rate_pct']),100*h/n,abs_tol=1e-8):raise ValueError('Invalid profile row')
                    keys.add(key);totals[key[:5]][0]+=n;totals[key[:5]][1]+=h;count+=1
                    writer.writerow([m,source,site,budget,dim,cat,n,h,100*h/n])
                    if budget==10000000:pooled[m][dim,cat][0]+=h;pooled[m][dim,cat][1]+=n
    if len(totals)!=648 or len(checks)!=6:raise ValueError('Missing profile group totals')
    for key,(n,h) in totals.items():
        if n!=100000 or h!=expected[key[:4]]:raise ValueError('Profile totals differ from official results')
    definitions={k:features for k,features in __import__('features').DEFINITIONS.items() if k in profiles.DIMENSIONS}
    definitions.update(grammar_structure='Source-specific canonical Leet parser, same grouping for original/interpolation/structure-smoothed guessers. Not a marginal reachability bound.',grammar_training_frequency='Canonical source Leet structure occurrence count: unseen,1-4,5-49,50+,unsupported.',alpha_fragment_training_frequency='Minimum source training count over canonical A fragments after Leet folding; no_alpha/unseen/1-4/5-49/50+. This is alphabetic terminal frequency, not capitalization-mask frequency.',numeric_fragment_training_frequency='Minimum source training count over canonical D/Y fragments; no_numeric/unseen/1-4/5-49/50+. Not all vocabulary frequency.',rare_grouping='Only canonical grammar and common character structure categories smaller than100 targets per source/test site are pooled, using denominators only.',denominator='Targets within this site/category; each dimension partitions100k targets.',no_feedback_to_generation=True)
    leet.save_json(root/'feature_definitions.json',definitions)
    figures=root/'figures';figures.mkdir(exist_ok=True)
    evaluation.write_svg(figures/'overall_curves.svg','Member B: seven fixed PCFG methods',[{'name':m,'points':[(p['guesses'],p['overall_pct']) for p in s['average_curve']]} for m,s in summaries.items()])
    for dimension in profiles.DIMENSIONS:chart(figures/(dimension+'.svg'),dimension,pooled)
    teacher=[[3.932,1.983,.578,5.363,2.174,3.301,.703,4.020],[12.738,6.068,1.765,11.050,6.348,7.905,1.942,9.898],[21.094,10.529,3.973,16.973,12.753,12.574,4.925,17.605]]
    teacher_rows=[]
    for values,point in zip(teacher,summaries[leet.BASELINE]['checkpoints']):
        for reference,row in zip(values,point['scenarios']):teacher_rows.append([row['scenario_id'],row['train_source'],row['test_source'],point['guesses'],reference,row['success_rate_pct'],row['success_rate_pct']-reference])
    evaluation.write_csv(root/'teacher_reference_comparison.csv',['scenario_id','training_source','test_source','budget','course_reference_pct','our_pure_pcfg_pct','delta_pp_not_a_controlled_implementation_comparison'],teacher_rows)
    best=max(METHODS,key=lambda m:summaries[m]['ranking_key'])
    text=['# B阶段完善与交付结果','',f'七种固定PCFG方法已各完成八场景、三个预算。按课程1000万→100万→1亿的优先级，最高为**{LABELS[best]}**。新增结构平滑、主模型专属画像、原始路径准备、只读数据复算与干净重训核验均已完成。','', '| 方法 | 100万 | 1000万 | 1亿 |','|---|---:|---:|---:|']
    for m in METHODS:text.append('| '+LABELS[m]+' | '+' | '.join(f"{p['averages']['overall_pct']:.6f}%" for p in summaries[m]['checkpoints'])+' |')
    text+=['','## 新增结构级实验','', '在插值PCFG的已见结构向量上，按产生式展开项数k建立位置标签边缘分布，并将其乘积在同k的有效结构支持内归一化，得到保留P(k)的回退先验Q。新结构概率固定为0.90P+0.10Q，全部终结符表原样保留。权重对两训练来源一致，正式分数产生前冻结；没有测试调权或验证集。','', '这是整体结构先验的低频平滑实验，与原数字/年份位置终结符回退不同；它不创造训练未见整体结构。成功或失败均保留，不能把新增实验自动解释为更好模型。排序仍按推导概率，重复输出计预算。','', '## 同站与跨站（1000万次）','', '| 方法 | 同站均值 | 跨站均值 | 相对原始基线提升／退步场景数 |','|---|---:|---:|---:|']
    base=summaries[leet.BASELINE]['checkpoints'][1]
    for m in METHODS:
        point=summaries[m]['checkpoints'][1];a=point['averages'];d=[b['hits']-c['hits'] for b,c in zip(point['scenarios'],base['scenarios'])]
        text.append(f"| {LABELS[m]} | {a['same_site_pct']:.6f}% | {a['cross_site_pct']:.6f}% | {sum(v>0 for v in d)}／{sum(v<0 for v in d)} |")
    text+=['','## 主模型专属画像','',f'补充原始、插值和结构平滑三模型的九维画像，共{count}行，648组站点/预算/维度总数均重建正式命中。六路完整1亿候选独立读取并校验SHA。语法模板与结构频次使用相同的来源相关Leet规范解析；字母片段与D/Y片段频次分开定义，分母为类别内目标数。规范解析未见不等于字符串在所有推导中不可达。画像不参与生成选择。','']
    for dimension in ('grammar_structure','grammar_training_frequency','alpha_fragment_training_frequency','numeric_fragment_training_frequency'):
        text+=['### '+dimension,'','| 类别 | 八场景目标实例数 | 原始 | 插值 | 结构平滑 |','|---|---:|---:|---:|---:|']
        sizes={c:n for (d,c),(h,n) in pooled[leet.BASELINE].items() if d==dimension}
        for c in sorted(sizes,key=lambda c:-sizes[c])[:12]:text.append('| '+c+' | '+str(sizes[c])+' | '+' | '.join(f'{100*pooled[m][dimension,c][0]/pooled[m][dimension,c][1]:.4f}%' for m in profiles.METHODS)+' |')
        text+=['']
    text+=['## 数据、复现与资源','', '四份原始pickle已放到文档规定路径，六份数据从原始记录完整只读重放，逐字节匹配，历史共享清单未重写。数据来源和清洗、排序、独立种子、去交集与重复频次均保持课程要求。','', '干净工作副本只复制源码、固定上游源码、固定CPU依赖及经哈希核验的两份训练文件，不复制任何Rules、学习计数、BPE词表或候选；没有测试文件。每来源从头训练基线、位置、Leet与BPE，七方法共14路各10万条前缀与正式候选完全一致。这证明源码重训及前缀复现，不声称又跑了一遍全部1亿预算。','', '| 基线重新训练来源 | 训练秒数 | 训练进程峰值MiB |','|---|---:|---:|']
    for row in clean['baseline_resource_remeasurements']:text.append(f"| {row['source']} | {row['training_seconds']:.2f} | {row['trainer_process_peak_memory_bytes']/1048576:.2f} |")
    text+=['','历史基线峰值null保留，以上为干净任务中在实际训练进程内补测的新记录。干净重训任务顺序执行；正式结构生成/评测及画像可能并发，且计时包含输出回压，不能用两类计时推导隔离算法加速比。','', '原始/Leet普通PCFG不支持邮箱和网站W/E结构；输入仍完整读取100万条。Leet可支持训练结构记录为RockYou998975、000webhost998052，属于模型覆盖边界；BPE另核验了全部100万记录的无损还原。','', '## 课程参考、评分接口与交付范围','', 'teacher_reference_comparison.csv明确列出课件参考与本项目纯PCFG差异。课件PCFG约7.21%，本项目固定Weir纯PCFG为7.008750%；未取得教师完整实现与配置，不能声称精确复现其参考数值。当前改进与本项目同口径基线比较。','', '给C的score/log_prob仍是规范解析推导概率，不是所有歧义推导之和；需要分项计权时取base/grammar，避免再次乘结构先验。三模型轮转融合属于小组后续融合基线，不替代B个人交付，也不等于C的联合概率模型。','', '课件不设验证集；没有新增课程数据划分。连续固定测试划分上的多轮结果属于探索实验，不能宣称对未知网站普遍有效，也不能按测试站点选择不同模型重组成新分数。','', '复现入口见src/models/pcfg/DELIVERY_README.md，方法说明与B汇报提纲另附。member_B_丁子昂.zip是B的本地交接包，不是含全组方法的最终提交包。原始数据、学习词表、完整候选、缓存与依赖二进制均留D盘忽略目录；推送只包含代码和聚合说明。','']
    (root/'analysis.md').write_text('\n'.join(text),encoding='utf-8',newline='\n')
    verification={'all_methods':list(METHODS),'unique_metric_rows':len(metrics),'profile_rows':count,'profile_group_totals':len(totals),'new_full_100M_streams':2,'profile_full_stream_checks':checks,'feature_profile_sha256':model.sha256(root/'feature_profile.csv'),'frozen_config_sha256':model.sha256(root/'config.json'),'source_hashes':exp.hashes(),'data_fingerprint':summaries[best]['data_fingerprint'],'clean_prefix_checks':len(clean['checks']),'raw_six_file_replay_passed':True,'best_method':best,'report_source_sha256':model.sha256(__file__)}
    leet.save_json(root/'verification.json',verification)
    print(json.dumps({'best_method':best,'ranking_keys':{m:s['ranking_key'] for m,s in summaries.items()},'profile_rows':count}),flush=True)


if __name__=='__main__':main()
