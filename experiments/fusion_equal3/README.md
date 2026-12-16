# 独立共享方案：三模型等比例融合

**供小组第二阶段优先评估。当前固定课程划分上，1000万次八场景均值为8.246375%，1亿次为17.309500%；两档均高于本次核对的A、B、C个人方案。**

这是一份独立于成员B交付的实验。代码与复现入口放在本目录，聚合成绩和对比说明放在[小组融合报告](../../reports/group_fusion_equal3/README.md)。B个人PCFG仍以[src/models/pcfg](../../src/models/pcfg/DELIVERY_README.md)和[reports/member_B](../../reports/member_B/completion/analysis.md)为准，不把此融合写进B的个人成绩表。

## 结果与适用范围

| 方案 | 100万 | 1000万（主计分点） | 1亿 |
|---|---:|---:|---:|
| A改进Markov | 2.097375% | 5.460125% | 10.505875% |
| B结构平滑PCFG | 2.730875% | 7.282375% | 12.986750% |
| C开放词表联合模型 | 2.968875% | 7.555625% | 12.470125% |
| **FusionEqual3** | **2.305500%** | **8.246375%** | **17.309500%** |

1000万次相对当前该档最好的C增加0.690750个百分点，相对提升9.14%；1亿次相对该档最好的B增加4.322750个百分点，相对提升33.29%。100万次低于B/C，且1000万次相对C仍有3个场景退步；不宣称所有预算、所有场景都领先。

对比的是2026年12月16日核对的固定提交，版本及源文件指纹见[来源记录](../../reports/group_fusion_equal3/source_versions.json)。A/C成绩来自其提交CSV，本次未重新训练队友实现。融合正式成绩为已有1亿实验；本次重新核对文件行数与SHA，并通过下述隔离复现核验接续原算法。

## 方法

按固定顺序轮流输出：**原始PCFG → OMEN4 → LearnedAffix**，比例1:1:1。三路共享总预算；例如1000万次取PCFG的3,333,334条和另外两路各3,333,333条，所有重复输出继续计次，测试目标最多命中一次。每个训练来源只有一条顺序，同时评价四个测试站点。

- 原始PCFG：固定Weir实现、coverage=1.0、原大小写逻辑、true_prob_order；不启用OMEN基础产生式。
- OMEN4：可打印ASCII、最大长度32、IP+CP+LN分级，不包含EP得分；短于四元上下文要求的训练样本不产生转移统计。
- LearnedAffix：从对应训练集学习最长字母词根及联合前缀/大小写/后缀，按频次数乘积枚举。只支持长度至少3的字母词根及lower/upper/title三种大小写模式。

融合没有直接使用当前A、B、C三人的最优模型，不是C要求的联合概率模型，也没有完整复现GuessFuse论文算法。上游源码固定为[lakiw/pcfg_cracker@b04bbda](https://github.com/lakiw/pcfg_cracker/tree/b04bbdadfe8928fd1287fa73ad1aa46a297ff83a)，不提取预训练Rules，不增加外部词典。

## 从新克隆复现

使用Python3.12，在D盘仓库根目录执行。需要根项目按课件准备的六份data/processed文件；已有文件不重新划分，prepare只校验并复制匹配的字节。所有学习模型、候选、日志和下载写入本模块忽略目录artifacts，不依赖成员B目录、旧电脑路径或历史候选。

```powershell
# 将python替换为本机Python3.12；本工作区为..\.tools\python312\python.exe
python experiments/fusion_equal3/run.py prepare
# 网络受限时，使用已下载的相同提交ZIP（SHA会被检查）
python experiments/fusion_equal3/run.py prepare --archive D:/path/pcfg_cracker-b04bbdadfe8928fd1287fa73ad1aa46a297ff83a.zip

# 两来源各自从头拟合PCFG、OMEN4、词根词缀。顺序执行。
python experiments/fusion_equal3/run.py train --source rockyou
python experiments/fusion_equal3/run.py train --source 000webhost

# 只生成100万条并核对历史前缀SHA；不打开测试文件。
python experiments/fusion_equal3/run.py smoke --source rockyou
python experiments/fusion_equal3/run.py smoke --source 000webhost

# 完整正式复现：每来源总预算1亿，自动记录1M/10M/100M。
python experiments/fusion_equal3/run.py evaluate --source rockyou --budget 100000000
python experiments/fusion_equal3/run.py evaluate --source 000webhost --budget 100000000
python experiments/fusion_equal3/run.py summarize --budget 100000000
```

prepare的两条写法任选其一。无GPU或Python第三方包要求；需要固定上游源码。新工作区可以用较小预算1000000先复核命中，不能把它标成完成全部课程预算。每次正式结果目录拒绝覆盖；重复整个实验应使用新的独立克隆，不删除或改写历史冻结材料。不要同时运行本入口的多个prepare/train/evaluate任务，它们共享隔离工作区的准备状态。

## 验证与历史证据

```powershell
python -m unittest discover -s experiments/fusion_equal3 -p test_replay.py -v
python experiments/fusion_equal3/verify_report.py
# 必须先prepare；旧算法测试在已准备的隔离副本运行。
python -m unittest discover -s experiments/fusion_equal3/artifacts/workspace/scripts -p test_alternative_models.py -v
```

[provenance.json](provenance.json)记录历史源码原字节SHA；run.py只处理路径适配、准备、进程编排和计数核验，不更改这些历史文件。[historical_reference.json](historical_reference.json)给出可公开核验的候选前缀哈希及聚合命中数；其中没有候选明文。run.py会核对每个已到达的参考前缀；正式计分还核对对应历史命中数。

原1000万互补性分析独立重建全部八场景成绩；两路完整1亿候选的保存字节SHA及行数在2026年12月16日重新核对。移植后的新训练与前缀核验范围以[交付验证](../../reports/group_fusion_equal3/replay_verification.json)为准，不把小预算复现写成重新跑完1亿。

## 后续小组工作

将本方案纳入全组总对照，补充与真实A/B/C接口对接后的消融、统一能力画像、资源比较。1000万成绩出来后才决定给既有融合追加1亿计算，虽然没有改比例或顺序，仍属于固定测试划分上的探索选择。不能把测试集继续当验证集搜索比例，也不能按测试站点选不同方案拼成一个分数。课件PassLLM数值仅作参考，本方案没有证明超过它。
