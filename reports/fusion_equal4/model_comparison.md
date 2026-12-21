# 双方源码梳理：Open-Vocab Markov-PCFG 与 FusionEqual3

本报告只读分析 tangjian 分支的开放词表 Markov-PCFG（下文简称 C/Open）与
`origin/丁子昂` 分支的 FusionEqual3（F3）。两者都使用课程固定的
RockYou、000webhost 训练集（各 1,000,000 条）和四份各 100,000 条不同口令的
测试集；每个训练来源产出一条全局候选顺序，同时对四个测试来源计分。

## 1. C：Open-Vocab Markov-PCFG

### 1.1 密码表示

按最大连续字符类别把口令切成 run，类别为小写 L、大写 U、数字 D、其他可打印
ASCII S。口令表示为结构 `z=((c_1,l_1),...,(c_k,l_k))` 和片段
`x=(x_1,...,x_k)`；每个片段属于类别 `c_i`、长度为 `l_i`。总长不超过 32。
实现见 [real_model.py](../../src/models/markov_pcfg/real_model.py) 的
`parse_password`，开放词表定义见 [open_vocab.py](../../src/models/markov_pcfg/open_vocab.py)。

### 1.2 归一化联合概率

C 是显式归一化的生成模型：

$$p_\theta(z,x)=p_\eta(z)\prod_{i=1}^{k}p_\rho(x_i\mid c_i,l_i).$$

**结构分布**（[open_vocab.py:243-391](../../src/models/markov_pcfg/open_vocab.py#L243-L391)）：

$$p_\eta(z)=(1-\eta)\frac{c(z)}{N}+\eta\,q_{\text{gram}}(z).$$

`q_gram` 是长度受限的 run-token Markov grammar：开始键概率、类别不同的相邻键转移
概率、结束概率都用平滑频数定义；对每个键做长度受限的 forward DP 求
`log_normalizer`，所以 `q_gram` 在整个合法结构空间上归一化。验证选出的
`eta` 为 0.08 (RockYou) / 0.20 (000webhost)。观察到的结构同时有经验项与语法项；
语法候选还包含最多 100,000 个通过带 admissible DP 上界的最优先队列精确取出的
未观察结构。

**终结符分布**（[open_vocab.py:89-240](../../src/models/markov_pcfg/open_vocab.py#L89-L240)、
[394-442](../../src/models/markov_pcfg/open_vocab.py#L394-L442)）：

$$q(x\mid c,l)=w\,q_{\mathrm{fwd}}(x\mid c,l)+(1-w)\,q_{\mathrm{rev}}(x\mid c,l),$$
$$p_\rho(x\mid c,l)=(1-\rho)\frac{c_{c,l}(x)}{\sum_{x'}c_{c,l}(x')}+\rho\,q(x\mid c,l).$$

正反向模型都是“键相关 + 类别级后缀回退”的字符 N-gram：每个字符位置条件于此前
最多 `order-1` 个字符，局部 Lidstone 平滑（gamma=0.25），短后缀回退
（全局回退强度 8、键级回退强度 24）。由于每一转移行在完整字符字母表上归一化，
正反向混合、经验/模型混合都在完整 `alphabet^{l}` 空间上归一化。因此训练中没出现
的片段仍可得到非零概率。验证选出的 `order` 为 6/7、`w=0.5`、`rho=0.90`。

**参数选择与数据隔离**：先按不同口令分组做固定种子 10% 内部 holdout，以去重
（每个不同口令同权）NLL 在网格上选择 `order,w,rho,eta`；最终模型仍用全部 100 万
记录重新拟合。逻辑在 [open_vocab.py:538-647](../../src/models/markov_pcfg/open_vocab.py#L538-L647)
与 [run_open_vocab_benchmark.py](../../scripts/run_open_vocab_benchmark.py)。

### 1.3 有限候选投影与枚举

概率模型定义在完整空间上，但实际候选词表是有限投影：每个 `(类别,长度)` 保留训练
观察到的片段，并加入正反向 beam 各前 5,000 个片段；结构词表为观察结构并加入语法
最可能的前 100,000 个结构。没有把被截掉的尾部质量重新归一到保留候选。C++ 枚举器
以对数概率为键，对每个结构维护一个笛卡尔积惰性游标（canonical parent 规则），
全局优先队列每次弹出当前最高概率候选；密码的 maximal-run 解析唯一，所以同一结构
内部 Cartesian tuple 不重复，跨结构也不会产生相同字符串。枚举器见
[candidate_enumerator.cpp](../../src/models/markov_pcfg/candidate_enumerator.cpp)。

正式归档结果：1M/10M/100M 八场景平均
**2.969% / 7.556% / 12.470%**。配置与逐场景结果在
[open_vocab_benchmark.json](../../results/markov_pcfg/open_vocab_benchmark.json)。

## 2. 丁子昂分支：FusionEqual3

F3 不是单一概率分布，而是一个**多生成器固定循环组合器**。代码与说明位于
`origin/丁子昂` 的 `experiments/fusion_equal3/` 和
`reports/group_fusion_equal3/`。本次只通过 `git show` 读取，不切换、不合并分支。

### 2.1 三个组件

1. **PCFG_Weir_pure_c1**：固定上游 `lakiw/pcfg_cracker@b04bbda` 的纯 PCFG 基线，
   coverage=1.0，保留大小写逻辑，`true_prob_order`，不启用 OMEN 基础产生式。
   它按 PCFG 文法推导概率排序候选。
2. **OMEN4**：固定上游 OMEN 的 4-gram 字符 Markov 候选生成器，覆盖 95 个可打印
   ASCII，最大训练/生成长度 32，按 `IP+CP+LN` 级别产生候选，不包含 `EP` 得分。
   训练中短于四元上下文的记录不能提供转移统计；它是级别/计数式的生成器，不是
   将整个密码空间归一化的联合概率模型。
3. **LearnedAffix**：对每条训练口令取最长 ASCII 字母 run（至少 3 个字符），
   转小写作词根；只接受 lower/upper/title 三种大小写模式；左右两侧的非词根
   内容作为前后缀。训练得到词根计数 `c_R(root)` 和联合模式
   `c_P(prefix, case, suffix)`。生成时按
   `c_R(root) * c_P(pattern)` 降序枚举，平局按 ASCII 稳定排序；这同样是**未
   归一化的启发式得分**。

### 2.2 融合顺序与概率含义

F3 对每个训练来源各自生成一条候选流，按固定周期

`PCFG → OMEN4 → LearnedAffix → PCFG → ...`

每周期每个组件各出一条候选。三路**共享**总物理预算（例如 1,000 万预算中每路
约 333 万条），**重复候选保留并照常计次**，同一测试口令最多命中一次。没有按测试
来源、测试命中或目标感知动态选择；没有组件间概率校准。

因此 F3 的“分数”在数学上是确定性候选排序，而不是一个统一概率 `p(x)`；也不存在
跨组件可解释的 NLL。它的优势是**不同归纳偏置的互补覆盖**：PCFG 管结构、OMEN 管
跨字符的变阶 N-gram、LearnedAffix 管词根-词缀组合。官方归档的八场景平均为
**2.306% / 8.246% / 17.310%**（1M/10M/100M），见
`reports/group_fusion_equal3/metrics.csv`。

## 3. 数学原理与技术创新对比

| 维度 | C Open-Vocab Markov-PCFG | FusionEqual3 |
|---|---|---|
| 模型类型 | 单一归一化生成模型（结构 × 片段条件分布） | 三个异构候选生成器的确定性并列组合 |
| 结构先验 | 经验结构 + 归一化 run-token Markov grammar，混合可解释 | Weir PCFG 语法；与 OMEN/词缀之间无联合结构概率 |
| 终结符 | 正反向字符 N-gram + 经验片段，完整字母表空间归一化 | PCFG 产生式/OMEN 级别/LearnedAffix 计数乘积，各自评分 |
| 未登录片段 | 有非零概率（完整空间归一化） | 由 OMEN/LearnedAffix 等候选生成器覆盖；无单一支持集 |
| 融合 | 概率层面的加权混合 `(1-mass)*empirical + mass*model`；联合概率分解 | 排序层面的固定 1:1:1 循环；重复保留、共享预算 |
| 数学不变量 | 可验证结构/终结符和为 1；NLL、coverage 有明确定义 | 无跨组件归一化；无法报告一个全局 NLL |
| 低预算 | 模型概率排序更精确；1M 与跨站多个场景领先 | 三路均分预算带来稀释；1M 只有少数场景领先 |
| 高预算 | 单模型 beam 词表限制尾部多样性 | 异构候选带来互补覆盖；100M 大涨 |
| 可解释性 | `eta/rho/order/w` 有概率含义，可用 holdout NLL 选择 | 组件可读、融合规则简单；权重/比例没有验证选择 |
| 代表性创新 | 开放词表双层归一化混合 + 精确联合概率枚举 | 将词根词缀、OMEN、PCFG 三路按共享预算组合为强基线 |

### 3.1 谁在哪些方面更强

- C 的主要理论优势是**概率定义完整、归一化可检验、可做 NLL 与校准分析**。
  它的 holdout 参数选择只见训练来源内部数据；1M 平均 2.969% 比 F3 的 2.306%
  高 0.663 个百分点，且 1M 时七个场景胜出。
- F3 的主要优势是**候选覆盖与互补性**：1 亿时八场景平均 17.310%，
  比 C 的 12.470% 高 4.839 个百分点；同站 RockYou→RockYou、RockYou→Libero
  等场景的尾部覆盖明显更强。它不是靠单一概率模型变好，而是靠组件多样性。
- 两者不互相替代：C 的强处是“校准的排序与开放词表概率”，F3 的强处是
  “多族候选的覆盖”；简单说 C 更懂概率，F3 更懂候选多样性。

## 4. 现有 24 项对照

完整 24 行表、八场景均值与 Wilson 区间在
[existing_comparison.md](existing_comparison.md) 及
[existing_24_cells.csv](../../results/fusion_equal4/existing_24_cells.csv)。
摘要（每格为对应 100,000 测试集上的命中率）：

| 预算 | C 八场景均值 | F3 八场景均值 | 差值 (C−F3) | C 胜/负场景数 |
|---:|---:|---:|---:|---|
| 1,000,000 | 2.969% | 2.306% | +0.663 pp | 7 / 1 |
| 10,000,000 | 7.556% | 8.246% | −0.691 pp | 3 / 5 |
| 100,000,000 | 12.470% | 17.310% | −4.839 pp | 2 / 6 |

## 5. 可信度、可复现性与局限

详细分析见 [credibility_and_limitations.md](credibility_and_limitations.md)。核心结论：
双方都使用一致的课程固定划分，数据 SHA 与划分可以被核对；C 有训练内 holdout
参数选择与可复现脚本，但 24 项比较、开放词表/beam 宽度选择是在同一固定测试集上
做过结果知情探索；F3 的 1 亿扩展同样是在看到 10M 结果后选择，且没有 holdout
校准/验证，候选重复计入预算。两者都不能表述为在未见解上预先注册的泛化胜利。

## 6. 给 FusionEqual4 的直接启示

1. 保留 C 的**归一化开放词表 + 精确概率排序**作为低预算主骨架；
2. 引入 F3 的**异构候选多样性**（尤其词根词缀和变阶字符 Markov），但去掉
   “重复也计入预算”的浪费；
3. 用**预算自适应的权重**而非全程 1:1:1，并显式报告权重是在固定测试划分上
   探索选择的；
4. 把融合后序列定位为**候选排序组合**而非假装是归一化联合概率；只有继承自 C
   的两个流内部有归一化概率语义。
