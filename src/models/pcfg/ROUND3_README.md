# B：固定概率插值与BPE片段PCFG

两项独立实验：`PCFG_Interp50`对原始PCFG与Leet的结构、同名条件终结符概率各按50:50插值，缺失的条件表用已有一方的归一化表；`PCFG_BPE4096`只用本训练来源学习原始BPE片段，再构建片段类型/长度PCFG。前者是PCFG参数插值，不是完整口令概率混合，也不是Markov联合模型。

BPE词表上限4096、最小频次5，初始字母表覆盖可打印ASCII；无标准化、预切分、特殊词、dropout、预训练模型或额外语料。分词保留大小写和全部空格。L/U/D/S表示单类片段，DM/TM/FM表示含2/3/4种字符类别的片段，标签附长度。没有单独的大小写掩码。它是受[CCS2021](https://doi.org/10.1145/3460120.3484743)启发的固定词表工程变体，未复现PwdSegment平均长度停止规则。

## 准备与执行

在当前D盘团队仓库根目录，用Python3.12；本机将`python`替换为`..\.tools\python312\python.exe`。本轮依赖上一轮已冻结的基线/Leet工作区（包括原始配置、模型、元数据、候选和结果），并严格检查其哈希；从零复现须先按原README和LEET_README建立控制实验，使用独立报告工作副本。

Windows x64依赖脚本从官方PyPI下载tokenizers0.22.1的abi3轮子、校验SHA256及解压路径，安装到仓库上一级D盘`.tools/lib/tokenizers-0.22.1`。不安装到系统Python、不写C盘缓存；版本和文件哈希进入冻结配置。该脚本针对当前Windows环境，其他平台需要相应CPU轮子和独立环境指纹。

```powershell
python src/models/pcfg/round3_dependency.py
python -m unittest discover -s src/models/pcfg -p "test_*.py" -v
python src/models/pcfg/round3_cli.py train --source rockyou
python src/models/pcfg/round3_cli.py train --source 000webhost
python src/models/pcfg/round3_experiment.py smoke
python src/models/pcfg/round3_experiment.py freeze
python src/models/pcfg/round3_experiment.py prepare
```

`prepare`必须单独完成：它初始化并核查公共评测视图一次，后续工作进程只读加载。然后可以各开一个进程执行：

```powershell
python src/models/pcfg/round3_experiment.py worker --source rockyou --concurrent
python src/models/pcfg/round3_experiment.py worker --source 000webhost --concurrent
```

每个来源顺序运行两种新方法，各输出1亿候选。也可以用`run --method PCFG_Interp50 --source rockyou`逐路执行。生成向stdout只写ASCII/LF候选，正式保存由实验程序二进制管道处理；不要用PowerShell文本重定向保存。

全部完成后执行`python src/models/pcfg/round3_report.py`，或在进程已启动后用`--wait-for-runs`等待并生成画像。长时间报告进程启动后不要修改其源码；它会检查加载时指纹。已生成的报告不静默覆盖。正式模型、配置和未完成运行均拒绝覆盖。

## 交付与解释

本次完整测评中，参数插值在100万／1000万／1亿次预算下的八场景均值为2.688375%／7.263375%／12.971000%，三个点均略高于Leet；BPE变体对应为1.783875%／4.499250%／9.280000%。当前可将插值作为B的主结果，保留BPE为负结果对照。1000万次时插值相对原始基线仅3个场景提升、5个下降，不能据总体均值宣称所有场景均改进。详见[完整分析](../../../reports/member_B/round3/analysis.md)。

`reports/member_B/round3/`含四方法96项成绩、比较表、五个通用特征维度CSV、配置、训练结构统计、资源记录、曲线、分析及核验文件。旧基线/Leet通用画像仅在SHA、类别定义/分母和正式命中总数全部核对后复用。四路新1亿候选的分组命中独立重建正式成绩。

`final_audit.json`另行检查96项正式成绩、11064行特征记录和480个维度总数，以及配置、代码和CSV哈希。两种新方法中途读取的1000万条前缀，都与最终保存流的哈希和前两个正式计分点完全一致，分别记录在`prefix_recheck_verification.json`和`chunk_prefix_recheck_verification.json`。

模型、BPE分词器词表、候选和日志位于忽略目录`src/models/pcfg/artifacts/round3/`，依赖轮子/二进制在D盘工具目录，不提交Git。所有输出行均占预算，包括重复推导；排序按推导概率，不是字符串所有歧义推导的边缘概率。评分接口仍是规范解析概率，不等于绝对覆盖能力。

`Round3Grammar(source, method).score()`对插值模型使用Leet规范解析，对Chunk模型使用该来源BPE的确定性分词；两者都不对其他分段求和。联合模型若需其他推导，应从`grammar`和`base`取分项概率。

插值复用两个父模型，须计入前置模型成本；BPE训练记录包含分词训练及无损计数。新来源工作进程和画像可能并发、管道有评测回压，旧模型计时来自历史运行，不能据此推断隔离算法加速比。
