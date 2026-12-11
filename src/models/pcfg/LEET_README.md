# B：Leet联合掩码PCFG

本轮是独立于上轮位置条件模型的工程变体。固定常见Leet映射，仅处理首尾为ASCII字母的内部连续字母/Leet串，并保留已有的键盘、邮箱、网站、年份、上下文识别顺序。原始多词检测器不变；按新解析重新统计结构、词形与联合大小写/字面替换掩码。

仅使用各自训练来源，没有外部词典、Markov或参数扫描。位置掩码在新词上不保证语义字母对应；可能输出不自然的拼写或重复。概率有序生成按推导概率排列，不合并同一字符串的多条推导。`LeetGrammar.score()`返回规范解析概率，0分不等于模型绝对不可达。

参考：[TIFS 2021 Leet论文](https://doi.org/10.1109/TIFS.2021.3050066)、[Cpcfg固定版本](https://github.com/Cynosureprime/Cpcfg/tree/257922de4af2c53f6458a3286009646b074a6024)。本轮采用联合掩码，不是该论文或Cpcfg的完整复现。实际枚举使用README.md所列固定Weir源码。

## 运行

在仓库根目录、Python3.12执行；本机用`..\.tools\python312\python.exe`替代`python`。先按原README准备固定源码、课程数据和两套纯PCFG基线。基线完整结果与候选用于严格对照核验；路径见`leet_experiment.py`。本轮原始基线复用已完整验证的1亿候选，不再次生成。

本轮实验驱动还会验证上一轮的完整冻结配置，因此需要旧工作区的两份位置统计模型及元数据、基线运行状态与候选，只有基线Rules文件还不够。从零复现时应先按原README建立该控制工作区，并按其说明使用独立报告副本；Leet训练、评分及生成模型本身不使用位置条件。

```powershell
python -m unittest discover -s src/models/pcfg -p "test_*.py" -v
python src/models/pcfg/leet_cli.py train --source rockyou
python src/models/pcfg/leet_cli.py train --source 000webhost
python src/models/pcfg/leet_experiment.py smoke
python src/models/pcfg/leet_experiment.py freeze
python src/models/pcfg/leet_experiment.py batch
python src/models/pcfg/leet_report.py
```

两路正式运行可分别执行`leet_experiment.py run --source rockyou --concurrent`与`--source 000webhost --concurrent`；该标记只记录并发负载，不改变候选。此时报告可用`leet_report.py --wait-for-runs`等待正式流完成。计时包含管道回压和并发影响，不是隔离速度测试。

应错开初始化：等首路输出`Formal Leet run`后再启动另一路，再启动报告程序。公共路径适配器初始化会写同一个临时清单；同时初始化可能产生文件锁冲突。默认`batch`顺序运行可避免此问题。模型和公共评测器保持原样。

模型、候选和日志保存在忽略目录`src/models/pcfg/artifacts/leet/`；汇总交付物在`reports/member_B/leet/`：`metrics.csv`（48项，含基线）、`comparison.csv`、`feature_profile.csv`、`config.json`、`runtime.json`、`analysis.md`及核验/训练/图表文件。

所有数据写在本工作区D盘；原有冻结生成器、评测器和报告不变。新方案在正式评测前冻结代码、数据及模型哈希。拒绝覆盖已存在的模型或未完成实验；复现应使用独立输出副本，不能修改已记录的配置或哈希来绕过检查。基线缺失时，需先按旧README从头构建对应的控制实验。

## 评分接口

```python
from leet_model import LeetGrammar
grammar = LeetGrammar("rockyou")
canonical_probability = grammar.score("SyntheticExample17")
# grammar.base / grammar.grammar 可供联合模型逐项取概率。
```

候选由`leet_cli.py generate --source rockyou --limit 1000000 --runtime <本地JSON路径>`向stdout输出ASCII/LF二进制流；正式保存使用实验程序的二进制管道，避免PowerShell文本重定向改变编码。
