# B：位置条件 PCFG 与低频回退

完整B交付、数据路径准备和干净重训入口见 [DELIVERY_README.md](DELIVERY_README.md)，最终七方法对照与专属画像见 [完善报告](../../../reports/member_B/completion/analysis.md)。本页保留最早位置实验的复现步骤。

独立的下一轮Leet联合掩码实验见 [LEET_README.md](LEET_README.md)，其模型、冻结配置和报告单独保存。

固定50:50参数插值与原始BPE片段PCFG的后续对照见 [ROUND3_README.md](ROUND3_README.md)。

本模块保留固定 Weir PCFG 的分段、结构分布与概率枚举，只改变数字 `D` 和年份 `Y` 终结符的位置条件概率。比较原始 PCFG、位置条件版和位置条件加回退版，均使用课程两份独立训练集和同一评测口径。

回退强度预先固定为 `1000`。`C` 大小写节点不占物理位置；独占整个口令的单个数字或年份片段不变。没有 Markov、额外词典或根据测试集调整的规则。`log_prob()` 返回规范解析的推导概率，而非同一字符串所有歧义推导之和；生成时仍按推导概率输出并保留重复。

## 环境及数据

- Python 3.12，标准库；Windows、Linux 均提供峰值内存读取。
- 所有命令在团队仓库根目录执行。
- 本机便携解释器为 `..\.tools\python312\python.exe`。以下 `python` 请替换为该路径，或使用其他已安装的 Python 3.12。
- 输入采用团队命名：`data/processed/train/{source}_train.txt`、`data/processed/test/{site}_test.txt`，SHA256 必须与 `reports/dataset_manifest.json` 相符。
- `artifacts/` 和 `vendor/` 被本模块 `.gitignore` 排除。模型词表、位置计数、完整候选及临时评测视图只保留本地。

## 从头运行

下载并核对固定源码，仅提取 `upstream.json` 声明的代码，不提取预训练 Rules：

```powershell
python src/models/pcfg/bootstrap.py sources
```

离线可增加 `--archive` 指向相同提交的原始ZIP。来源与许可说明见 `UPSTREAM_NOTICE.txt`。

分别训练两套纯 PCFG 基线；已经存在的模型拒绝覆盖：

```powershell
python src/models/pcfg/bootstrap.py train-baseline --source rockyou
python src/models/pcfg/bootstrap.py train-baseline --source 000webhost
```

训练位置统计。先复用相同的上游多词识别器，再按相同检测顺序解析全部训练记录；导出的结构概率和全局数字/年份概率必须逐项匹配基线：

```powershell
python src/models/pcfg/cli.py train --source rockyou
python src/models/pcfg/cli.py train --source 000webhost
python -m unittest discover -s src/models/pcfg -p "test_*.py" -v
python src/models/pcfg/experiment.py smoke
python src/models/pcfg/experiment.py freeze
python src/models/pcfg/experiment.py batch --budget 100000000
python src/models/pcfg/features.py
python src/models/pcfg/report.py
```

本轮在训练环节复用并完整核对了此前已训练的基线文件，没有再次训练原始基线；但六路完整候选均由当前可提交接口重新生成。与此前基线的前10万条及完整1亿条字节、三个计分点均作一致性检查。

冻结配置记录代码、数据清单和位置模型哈希。成品输出不会被静默覆盖；已完成且哈希一致的正式运行可复用。重现实验应使用独立的输出工作副本，保留或先归档本轮报告和冻结配置。不要为了通过检查而修改旧结果或配置中的哈希。团队数据清单含环境信息；若重新生成清单，即使六个数据哈希相同，也应登记为新的实验配置。

## 供 C 复用的接口

下载源码并准备模型后，可将本目录加入 `sys.path`：

```python
from model import PositionGrammar
pcfg = PositionGrammar("rockyou", "PCFG_Position_Backoff")
probability = pcfg.score("syntheticExample12")
log_probability = pcfg.log_prob("syntheticExample12")
# pcfg.base: 结构概率与展开项；pcfg.grammar: 分组终结符概率表。
```

上述字符串仅为人工构造示例。语法提取可用 `parse_sections(word, detector)`，返回片段与类型；多词识别器必须使用对应训练来源的已保存模型。
`score()` 已包括结构先验与全部终结符/大小写概率。C若另行组合结构先验，应使用分项接口核对，避免重复计权。
同一字符串可能由其他结构生成，因此规范解析得分为0不等于所有推导都不可达；规范结构画像同样不能直接当作模型绝对覆盖上限。

有序候选生成通过CLI输出ASCII/LF字节流，标准输出只有候选，性能统计写入本地JSON：

```powershell
python src/models/pcfg/cli.py generate --source rockyou --method PCFG_Position_Backoff --limit 1000000 --runtime src/models/pcfg/artifacts/custom_runtime.json
```

Windows PowerShell普通重定向可能改变文本编码；正式实验应使用 `experiment.py` 的二进制管道，不用终端文本重定向保存候选。

## 交付

`reports/member_B/` 中：

- `config.json`：冻结参数与哈希。
- `metrics.csv`：三方法各24项成功率。
- `comparison.csv`：八场景、同站及跨站平均对照。
- `feature_profile.csv`、`feature_definitions.json`：分组统计与规则。
- `runtime.json`：训练、完整生成时间、模型大小与峰值内存；未记录的历史训练峰值明确为null。
- `environment.json`：Python、操作系统及CPU环境；本轮未使用GPU。
- `analysis.md`、`figures/`：结论、限制和曲线。
- `smoke_verification.json`、`feature_verification.json`、`verification.json`：机械检查、命中重建和字节核验。
- `scoring_api_verification.json`：仅使用生成候选进行的评分接口检查，不读取测试目标。

类别图合并类别内的命中和分母用于画像，总体排名采用八场景算术平均。语法结构分组依赖来源的多词模型；全组比较可使用固定的字符结构分组。数字片段频次仅指D/Y终结符，不泛称全部词汇频次。
为保持报告可读，单个测试集不足100个目标的细结构类别合并为 `other_small_groups`。这是只依据类别分母的离线报告合并，候选、命中及模型参数不受影响。

公共数据准备代码与公共评测规则未改动。本模块的 `evaluate_guesses.py` 是原有已验证评测器的私有、逐字节相同副本，路径适配单独放在 `data_adapter.py`。
