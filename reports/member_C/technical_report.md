# Hybrid Markov-PCFG 独立组件技术报告

本阶段在固定的四位二元符号空间内完成独立建模、适配、融合和评估。两个符号有 16 种四位组合，首位与末位确定四种结构，每种结构包含四个事件。训练、验证和最终评估使用已有样例中的独立手工频数表。旧版固定样例及其运行入口继续保留。[原有合成实验](synthetic_experiment.md) · [联合概率说明](model_notes.md)

## 模型与适配

### Markov

对每个位置分别统计 N-gram，阶数 $n\in\{1,2,3,4\}$，即最多使用 $n-1$ 个前缀符号。Lidstone 平滑在二元符号表上的形式为

$$
\widetilde p_i(x\mid h)=\frac{c_i(h,x)+\gamma}{c_i(h)+2\gamma}.
$$

空上下文使用该位置的平滑边缘分布。非空且未观测的上下文递归使用较短后缀。已观测的非空上下文按 $a=c_i(h)/(c_i(h)+\beta)$ 和 $1-a$ 加权本地平滑概率与后缀概率。$\beta=0$ 时仅未出现的上下文回退。各转移行在训练时缓存概率和对数概率，序列得分通过乘积或对数求和得到。阶数 1 至 4 分别缓存 4、10、18 和 26 个上下文。

由于事件长度固定且每个转移行和为 1，序列分布 $q(s)$ 在 16 个事件上归一化。适配器用 $q(s)/\sum_{t\in\mathcal S_z}q(t)$ 得到结构内条件概率。概率乘积中的结构边缘质量由 PCFG 先验决定，Markov 提供结构内事件的相对权重。[Markov 组件](../../src/models/markov_pcfg/markov.py)

### PCFG

开始符号选择 $z=(s_1,s_4)$，该结构固定两个外侧终结符，并为中间两个位置分别选择终结符。四种结构以 $(c(z)+\gamma)/(N+4\gamma)$ 估计先验。两个中间位置分别做 Lidstone 平滑。启用收缩时，位置分布按 $c(z)/(c(z)+\rho)$ 在结构内频率与跨结构频率之间插值，未见结构使用跨结构分布。$\rho=0$ 时，各结构的终结符独立平滑。两个位置概率的乘积给出结构内终结符条件概率。[PCFG 组件](../../src/models/markov_pcfg/pcfg.py)

### 接口与联合模型

`MarkovModel` 提供 `sequence_probability(event)`。`PCFGModel` 提供 `structure_probability(structure)` 和 `terminal_probability(event)`，其中终结符概率须在对应结构内归一化。`from_model` 将实现转换为沿用的概率表适配器。适配器核验有限事件空间和概率和，随后同一联合内核即可运行独立对照、概率乘积、对数线性融合及两项消融。测试通过替代实现验证了这一调用方式。未来的 A、B 对接需要为共同事件空间映射符号与结构，并核验概率定义。[接口与联合内核](../../src/models/markov_pcfg/probability.py)

复用 NLTK 3.9.2 的 `FreqDist` 和 `LidstoneProbDist`。训练、回退、收缩、适配及实验由 C 实现。[第三方来源与许可证](third_party.md)

## 验证与校准

每个训练来源使用自己的验证频数。先按独立模型的验证负对数似然选出 Markov 的 16 个组合之一，以及 PCFG 的 4 个组合之一。Markov 网格覆盖阶数 1 至 4、$\gamma\in\{0.5,1\}$、$\beta\in\{0,8\}$。PCFG 使用相同的 $\gamma$ 网格及 $\rho\in\{0,8\}$。损失相同时取网格中较早的组合。随后按 0.1 间隔扫描融合权重 $\lambda\in[0,1]$，再固定权重扫描温度 $T\in\{0.5,0.75,1,1.25,1.5,2\}$。温度并列最优时优先接近 1，距离仍相同则取较小值。所有参数冻结后才计算评估集指标。

设 $p_\lambda(s,z)$ 为归一化后的对数线性联合分布。温度校准计算

$$
p_{\lambda,T}(s,z)=\frac{p_\lambda(s,z)^{1/T}}{\sum_{(t,u)}p_\lambda(t,u)^{1/T}}.
$$

温度调整概率集中程度。正温度保持相对顺序和零概率支持集。两个来源上的结构先验对数跨度分别为 0.419 和 0.684，结构内条件概率对数跨度分别为 3.415 和 3.455。跨度差异表明两项的变化尺度不同。相对影响由验证选择的 $\lambda$ 控制，温度用于调整融合后的置信度。

## 合成结果

表中每格为四个合成评估集的等权平均，分别列出负对数似然和多类 Brier 分数。两项均越低越好。Brier 对单个观测计算 16 个类别上的平方误差之和，再按样本频数取平均。[逐场景指标和验证网格](../../results/markov_pcfg/synthetic_study.json)

| 方法 | 来源 A · NLL | 来源 A · Brier | 来源 B · NLL | 来源 B · Brier |
| --- | ---: | ---: | ---: | ---: |
| Markov | 3.234229 | 0.994677 | 3.202033 | 0.976460 |
| PCFG | 3.282610 | 0.985997 | 2.872240 | 0.946299 |
| 概率乘积 | 3.234645 | 0.994285 | 3.202608 | 0.976580 |
| 对数线性 | 3.223986 | 0.994118 | 3.185167 | 0.972811 |
| 去除 PCFG | 3.223986 | 0.994118 | 3.185167 | 0.972811 |
| 去除 Markov | 2.783247 | 0.938907 | 2.790030 | 0.939818 |
| 对数线性加温度校准 | 3.583692 | 1.028400 | 3.486574 | 0.989480 |

来源 A 选中 4-gram，来源 B 选中 3-gram。两者均选择 $\gamma=0.5$ 和 $\beta=0$，PCFG 均选 $\gamma=0.5$ 和 $\rho=0$。两个来源均选中 $\lambda=0$。由于四种结构支持集大小相同，去除 PCFG 的消融与该对数线性分布一致。概率乘积在两个来源的平均 NLL 都略高于独立 Markov。

去除 Markov 后，两组来源的四集平均 NLL 最低。在 `synthetic_a` 对 `heldout_a` 的评估中，独立 Markov 最低，NLL 为 2.277。在 `synthetic_b` 对 `heldout_b` 的评估中，对数线性与去除 PCFG 并列最低，NLL 为 2.333。结构内序列信息在与训练分布较接近的合成评估中仍有贡献。

温度 0.75 将两组验证 NLL 分别从 2.1273 降到 2.1215、从 2.2680 降到 2.2636。校准后，八个独立合成组合的 NLL 与 Brier 均升高。验证频数选择出的更集中分布在这些评估分布上放大了错误置信度。该结果应保留为校准未泛化的观测，不据此回调参数。

## 效率

在 Windows 11 AMD64、Python 3.12.3、NLTK 3.9.2 下，每项预热一次，分 7 组测量，每组执行 200 次，报告单次中位耗时。适配及融合阶段包含从已训练组件构建概率表及运行六项对照。Python 分配峰值通过独立一次训练、适配及融合测得，统计 `tracemalloc` 跟踪到的分配。[微基准结果和运行环境](../../results/markov_pcfg/synthetic_runtime.json)

| 固定样例阶段 | 来源 A | 来源 B |
| --- | ---: | ---: |
| Markov 拟合 | 305.519 µs | 252.554 µs |
| PCFG 拟合 | 108.484 µs | 118.870 µs |
| Markov 查询 16 个对数概率 | 49.299 µs | 49.892 µs |
| PCFG 查询 16 个联合概率 | 10.556 µs | 10.924 µs |
| 适配与融合 16 个事件 | 120.069 µs | 124.108 µs |
| Python 分配峰值 | 19,208 B | 15,952 B |

以上是 16 个抽象事件的本地微基准。计时随机器负载与解释器环境变化，分配峰值的口径限于 Python 跟踪到的堆分配。

## 复现

在仓库根目录使用 PowerShell。脚本使用内置合成频数，不需要课程数据或额外语料。

```powershell
$cStudyVenv = Join-Path $env:TEMP 'nk-markov-pcfg-study-venv'
py -3.12 -m venv $cStudyVenv
$cStudyPython = Join-Path $cStudyVenv 'Scripts\python.exe'
& $cStudyPython -m pip install -r configs/markov_pcfg/requirements.txt
& $cStudyPython -m unittest discover -s tests -v
& $cStudyPython -m src.models.markov_pcfg.study --output results/markov_pcfg/synthetic_study.json --benchmark-output results/markov_pcfg/synthetic_runtime.json
```

## 交付范围

前一阶段完成了独立模型与适配接口、概率正确性与校准测试、固定样例消融、本地效率测量和结果归档。其固定四位二元事件空间只用于组件单元验证，不代表真实口令实验。

## 真实课程数据：八场景猜测实验

2026-12-11 已读取课程正式划分文件，并在 tangjian 分支实际运行真实数据实验。六个处理后数据文件的 SHA-256 均与 reports/dataset_manifest.json 一致：两份训练集各 1,000,000 条，四份测试集各 100,000 条。未重新抽样，也未修改原始划分。

### 真实模型

真实口令按最大连续字符类别片段切分为小写字母 L、大写字母 U、数字 D 和其他可打印 ASCII 字符 S。PCFG 对训练中观察到的结构建模并提供结构先验；每个类别与长度下的终结符分布由字符级 1–4 阶 Markov N-gram 与 PCFG 片段频率做归一化几何融合。后缀回退和 Lidstone 平滑用于处理稀疏上下文。

每个训练来源先按不同口令分组，进行固定种子的内部 10% 验证划分，避免相同口令同时进入拟合子集和验证子集。用验证集选择 Markov 阶数和融合权重，随后使用完整 1,000,000 条训练记录重训。两个来源均选中 4-gram、Markov 融合权重 0.25、PCFG 终结符融合权重 0.75。

正式八场景结果采用 closed-vocabulary 终结符配置：结构和终结符片段均来自对应训练集的观察词表。对每个训练来源，候选生成器在该有限空间内按联合概率全局降序枚举 100,000,000 个不同候选；同一条候选序列同时评价四份测试集，不为测试来源单独调参。候选列表不落盘，结果文件仅保存聚合命中数和指标。

### 八个场景实测成功率

成功率定义为前 K 个不同候选中命中的不同测试口令数除以该测试集 100,000 条记录。每个测试口令最多计一次；生成器不产生重复候选。

| 场景 | 训练来源 | 测试来源 | 关系 | 1M | 10M | 100M |
|---:|---|---|---|---:|---:|---:|
| 1 | rockyou | rockyou | 同站 | 3.305% | 11.095% | 18.271% |
| 2 | rockyou | 000webhost | 跨站 | 1.583% | 5.575% | 10.454% |
| 3 | rockyou | taobao | 跨站 | 0.530% | 1.501% | 3.662% |
| 4 | rockyou | libero | 跨站 | 4.762% | 9.836% | 15.374% |
| 5 | 000webhost | rockyou | 跨站 | 1.639% | 5.861% | 12.706% |
| 6 | 000webhost | 000webhost | 同站 | 2.721% | 7.352% | 12.568% |
| 7 | 000webhost | taobao | 跨站 | 0.649% | 1.829% | 4.889% |
| 8 | 000webhost | libero | 跨站 | 3.036% | 8.926% | 17.986% |

| 猜测次数 | 八场景平均 | 同站平均 | 跨站平均 |
|---:|---:|---:|---:|
| 1M | 2.278% | 3.013% | 2.033% |
| 10M | 6.497% | 9.224% | 5.588% |
| 100M | 11.989% | 15.419% | 10.845% |

同站平均相对跨站平均分别高 0.980、3.636 和 4.574 个百分点。完整曲线、概率覆盖和参考基线比较见 [真实八场景报告](real_benchmark.md)、[JSON 指标](../../results/markov_pcfg/real_benchmark.json) 和 [CSV 指标](../../results/markov_pcfg/real_benchmark.csv)。

### 课程参考基线与限制

课程课件给出的八场景平均参考值为：PassLLM 4.220% / 10.950% / 20.630%，PCFG 2.760% / 7.210% / 12.550%，Markov 1.240% / 4.180% / 8.560%（依次对应 1M / 10M / 100M）。本次 C 模型实测 2.278% / 6.497% / 11.989%，高于课件 Markov 参考值，但低于课件 PCFG 和 PassLLM 参考值；因此不能将当前结果表述为超过 PCFG 或 PassLLM。

closed-vocabulary 模型在八个训练—测试组合上的概率支持覆盖率约为 9.17%–34.48%，说明大量测试片段不在训练终结符词表内。另做了 RockYou 训练源、每类每长度 2,000 个 Markov beam 片段的扩展试验：概率覆盖率略有上升，但 1M 排名命中未稳定提高（RockYou 测试 3,305 降至 3,150），故正式八场景结果保留 closed-vocabulary 配置。该消融已归档于 JSON。

这是一项真实数据的 C 模块独立评估，不等于 A、B 正式实现已经接入；A、B 代码接口对接和全组横向复测仍需在其实现提交后完成。课件参考基线来自课程材料，不是本次重新运行的代码结果。

### 复现真实八场景实验

在项目根目录使用 PowerShell。候选枚举器需要可用的 g++；Python 依赖见 configs/markov_pcfg/requirements.txt。

    $venv = Join-Path $env:TEMP 'nk-markov-pcfg-run-venv'
    py -3.12 -m venv $venv
    $python = Join-Path $venv 'Scripts\python.exe'
    & $python -m pip install -r configs/markov_pcfg/requirements.txt
    & $python -m unittest discover -s tests -v
    & $python scripts/run_markov_pcfg_benchmark.py --max-guesses 100000000

可选的 Markov beam 终结符扩展通过 --beam-width 2000 启用；默认 --beam-width 0 复现本报告正式结果。
