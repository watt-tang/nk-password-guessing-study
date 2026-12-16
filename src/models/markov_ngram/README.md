# 分工 A · Markov N-gram 模型与评测流水线

> 邹瑛琦 2412744 · 阶段一（模型实现、训练、八场景评测、特征画像、资源记录）

## 本模块的作用与边界

- **实现**基础版与改进版字符级 Markov N-gram：训练、概率、按概率非增序生成猜测序列。
- 数据由仓库统一的 `scripts/prepare_dataset.py` 生成到 `data/processed/`；本模块的
  `prepare.py` 是同一口径的独立实现，实测产出与 `reports/dataset_manifest.json`
  的六个文件 SHA-256 完全一致（见 `reports/member_A/数据核查与仓库接入说明.md`）。
- **完成八场景 × 三计分点评测**，输出 `metrics.csv`、`feature_profile.csv`、
  `runtime.json`、`config.json`，放在 `results/markov_ngram/`。
- **数据真实性**：只记录实际运行产生的计数，不注入任何人工数值。`tests/` 只用合成数据
  做正确性自测，不构成实验结果。

## 目录

```
src/models/markov_ngram/
├── ngram.py          字符级 n-gram 模型 + 有序猜测生成
├── prepare.py        按课件口径准备训练/测试数据（独立实现）
├── features.py       五维口令特征分类
├── evaluate.py       训练 + 八场景评测 + 输出汇总文件
├── config.json       基础版/改进版参数与评测配置（数据路径相对本文件解析）
├── README.md         本文件
└── 方法介绍.md        方法说明与结果汇总
```

- 结果：`results/markov_ngram/`（`metrics.csv`、`feature_profile.csv`、`runtime.json`、`config.json`）
- 报告：`reports/member_A/`（`analysis.md`、`特征画像结论.md`、图与数据核查说明）
- 测试：`tests/test_markov_ngram.py`（16 项，合成数据）

## 模型设计

概率定义：`P(口令) = P(长度 L) × Π_i P(char_i | 前 N-1 个字符)`。

- **起始标记**：`BOS` 补零历史（上下文）。
- **结束标记**：用口令长度分布 `P(L)` 建模（口令在固定长度处结束，等价于显式 EOS，
  但便于按概率严格有序、且内存/时间可控地生成）。
- **基础版**：`order=3`，Laplace（add-1）平滑。
- **改进版**：`order=4`，高阶/低阶插值（权重 `[0.01,0.03,0.08,0.22,0.66]`）+ add-k 平滑
  （`k=0.08`）；未命中上下文自动回退到低阶/均匀分布。参数由训练集内部 holdout 选出
  （见 `调参实验.md`），不使用正式测试集调参。
- **生成**：概率带 + 紧凑字节键最小堆——从概率上界起按固定窄带（`band_width` nat）
  向下逐带收集候选，候选压成 8 字节 logprob + 口令字节，每带只保留还差的最优候选
  并立即输出；带按概率严格从上到下，因此逐带输出即全局非增序。
  为控制复杂度对每个位置做 `branch` 有限分支截断：基础版 20、改进版 40（后者由 holdout
  选出；40→60/94 基本饱和），属于 beam 近似。

> 说明：生成是“在 `branch` 截断后的候选空间内严格按概率非增”，截断掉的低频分支
> 不进入候选。这是 1 亿规模下内存/时间可控的工程折中。

## 运行（在仓库根目录执行）

```powershell
# 0) 准备数据（仓库统一脚本，输出 data/processed/）
py -3.12 scripts/prepare_dataset.py

# 1) 训练 + 八场景评测（结果写入 results/markov_ngram/）
py -3.12 -m src.models.markov_ngram.evaluate `
  --config src/models/markov_ngram/config.json `
  --limit 100000000 --budgets 1000000,10000000,100000000 --out-dir results/markov_ngram

# 2) 单元自测（合成数据）
py -3.12 tests/test_markov_ngram.py

# 3) 合成流水线冒烟（可选）
py -3.12 tests/make_synthetic.py
py -3.12 -m src.models.markov_ngram.evaluate `
  --config tests/synthetic_config.json --limit 10000 --budgets 1000,5000,10000 `
  --out-dir tests/_synthetic_out
```

也可以用 `scripts/run_markov_ngram_benchmark.py` 直接运行评测。`evaluate.py` 支持
按概率带断点续跑：每完成一条带写 `_checkpoint.json`，中断后重跑同一条命令即可续跑。

## 输出文件口径

| 文件 | 字段 |
|---|---|
| `metrics.csv` | `version,scene,budget,hits,total,status`；48 条（base/improved × 8 场景 × 3 档） |
| `feature_profile.csv` | `version,scene,budget,dimension,category,hits,total` |
| `runtime.json` | 训练耗时、模型大小、峰值内存、三档生成耗时、运行环境 |
| `config.json` | 本次运行实际采用的参数 |

`version` 取 `base`（基础版）/`improved`（改进版）；`scene` 与课件 1–8 一致；
`budget` 为 1000000/10000000/100000000；`total` 固定 100000。

## 五维特征分类（组长规范“建议分类”，口径待全组统一后定稿）

- **长度**：1-4 / 5-8 / 9-12 / 13-16 / 17-24 / 25-32
- **字符组成**：纯小写 / 纯大写 / 纯数字 / 字母数字 / 字母特殊字符 / 数字特殊字符 / 其他混合
- **结构**：字母→数字 / 数字→字母 / 字母→数字→特殊字符 / 单一类型 / 其他结构
- **重复**：重复字符 / 重复子串 / 无明显重复
- **片段**：常见数字片段 / 高频片段（相对训练集子串频次）/ 低频片段

与成员B的 `reports/member_B/completion/feature_definitions.json`（九维、Leet 语法）
存在维度粒度不同，口径统一以组长最终定稿为准。

## 性能说明

- 生成按概率带逐带输出，内存只保留单带中最优的 `min(剩余需求, 带内候选)` 个候选；
  实测 100 万次约 1–7 分钟/模型，1000 万次约 1.5 小时/4 模型，1 亿次约 15 小时/4 模型。
- 生成结果只记录命中计数，不落盘猜测字典（符合组长要求）。
- `branch` 与 `band_width` 可在 `config.json` 的版本配置里调整（越小越快、近似越强）。

## 复现环境

Windows / Python 3.12+（标准库即可，无第三方依赖）。本机实测为 Python 3.14.3。
