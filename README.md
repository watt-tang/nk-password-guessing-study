# 口令猜测课程作业｜数据集准备

数据来源和划分规则见课程材料第 3、4 页。脚本只使用 Python 3.12 标准库。

## 生成和验证

在项目根目录执行。

```powershell
py -3.12 scripts/prepare_dataset.py
py -3.12 scripts/prepare_dataset.py --verify
```

第一条命令读取 `data/raw/` 的四个原始 pickle，先依次生成 RockYou、000webhost、Taobao 和 Libero 的测试集，再生成 RockYou 和 000webhost 的训练集。每份测试集抽取 100,000 种口令，每份训练集抽取 1,000,000 条记录。每次抽样独立使用种子 `20261106`。清洗只去掉行尾 CR 和 LF，保留大小写与普通空格。

第二条命令检查六个文件的记录数、格式、测试集唯一性和交集，并从原始 pickle 重新计算每一行，验证空格和训练集重复频次。两条命令均将统计和 SHA-256 写入 [dataset_manifest.json](reports/dataset_manifest.json)。终端和报告只显示统计信息。

## 原始数据来源

| 本地文件 | MAYA 仓库中的原始相对路径 |
| --- | --- |
| `data/raw/rockyou.pickle` | `datasets/en/gaming/rockyou.pickle` |
| `data/raw/000webhost.pickle` | `datasets/en/forum/000webhost.pickle` |
| `data/raw/taobao.pickle` | `datasets/zh/e-commerce/taobao.pickle` |
| `data/raw/libero.pickle` | `datasets/it/mail/libero.pickle` |

下载链接和引用信息见 [MAYA 官方 README](https://github.com/williamcorrias/MAYA-Password-Benchmarking#datasets) 和 [官方下载脚本](https://github.com/williamcorrias/MAYA-Password-Benchmarking/blob/e529a09585301ee7f8d53e9489615a057c499b6c/script/utils/download_raw_data.py)。四份数据在上游均标记为 `formatted`，使用压缩包中的原始 pickle 字节。原始数据和生成的口令字典应保留在本地，项目的 `.gitignore` 已排除这些文件。

完成数据验证后，MAYA 工作树中的无关文件已移入 Windows 回收站。保留了上游 Git 元数据、来源和引用说明、许可文件及下载代码。逐项清理记录见 [maya_cleanup.json](reports/maya_cleanup.json)。

## C 模块：Markov-PCFG 真实八场景实验

在数据集生成并验证后，C 模块可以直接运行课程要求的 8 个训练—测试组合，并在 1M、10M、100M 猜测点统计成功率。默认使用已验证的 closed-vocabulary Markov-PCFG 配置：

    $venv = Join-Path $env:TEMP 'nk-markov-pcfg-run-venv'
    py -3.12 -m venv $venv
    $python = Join-Path $venv 'Scripts\python.exe'
    & $python -m pip install -r configs/markov_pcfg/requirements.txt
    & $python -m unittest discover -s tests -v
    & $python scripts/run_markov_pcfg_benchmark.py --max-guesses 100000000

运行需要 Python 3.12 和可用的 g++。结果写入 results/markov_pcfg/real_benchmark.json、CSV 及 SVG 曲线，报告写入 reports/member_C/real_benchmark.md。原始口令和候选列表不会写入结果文件。可用 --beam-width 2000 试验 Markov beam 终结符扩展；默认 --beam-width 0 对应当前正式报告结果。详细方法、八场景结果、课件参考基线和限制见 [C 模块真实实验报告](reports/member_C/real_benchmark.md)。

## C 模块：开放词表 Markov-PCFG 改进版

在保留原始 closed-vocabulary 基线及其结果文件的基础上，新增开放词表模型。终结符概率由经验片段分布与位置/长度条件的正反向字符 Markov 分布混合；结构概率由经验结构分布与长度不超过 32 的 run-token Markov grammar 混合。未见片段和未见结构因此可以获得非零概率。参数在训练来源内部按不同口令去重的 holdout 上选择，最终模型仍使用完整 1,000,000 条训练记录重新拟合。

```powershell
$venv = Join-Path $env:TEMP 'nk-markov-pcfg-run-venv'
$python = Join-Path $venv 'Scripts\python.exe'
& $python -m unittest tests.test_markov_pcfg_open_vocab -v
& $python scripts/run_open_vocab_benchmark.py --max-guesses 100000000 --terminal-beam-width 5000 --structure-width 100000
```

改进版结果单独写入 `results/markov_pcfg/open_vocab_benchmark.json`、CSV 和 `reports/member_C/open_vocab_benchmark.md`，不会覆盖原始 `real_benchmark`。报告同时列出 24 个逐场景/逐预算指标相对课件最高基线的提升幅度，以及八场景平均值的 +20% 验收结果。

## 第二阶段：RFG-UCEM

`src/models/rfg_ucem/` 实现 RFG-UCEM（RFGuess-Dominant Unified Calibrated Expert Merge）。新增代码只负责候选流适配、排名分桶经验命中密度校准、RFGuess 主导融合、严格去重归并和报告生成；专家权重与既有生成器保持冻结。固定候选池且只按首次排名校准时不搜索温度，`q_m` 仅是经验命中密度排序分数。

配置见 `configs/rfg_ucem/config.json`。默认通过 `git:origin/zhanglutong:src/models/rfguess` 读取既有 RFGuess 实现；两个 joblib 权重、四份测试数据及 Open-Vocab／LearnedAffix 候选流须自行放在配置指定的本地位置，均不纳入 Git。依赖见 `configs/rfg_ucem/requirements.txt`。

```powershell
$env:PYTHONPATH = 'src'
py -3.12 -m unittest tests/test_rfg_ucem.py -v
py -3.12 scripts/run_rfg_ucem.py --config configs/rfg_ucem/config.json
# 可选：按同一配置额外生成 ablations.csv
py -3.12 scripts/run_rfg_ucem.py --config configs/rfg_ucem/config.json --ablations
```

正式结果写入 `results/rfg_ucem/`：`metrics.csv`、`comparison.csv`、`overlap.csv`、`feature_profile.csv`、`runtime.json`、`analysis.md`。模型权重、原始口令和完整候选字典均不提交；`--smoke-budget` 只用于管线验证，不能作为最终 1M/10M/100M 成绩。

先做资产盘点，不加载 RFGuess 权重：

```powershell
py -3.12 scripts/check_rfg_ucem_config.py --config configs/rfg_ucem/config.json
```

开发期 MC 融合估计（无需 10M 物理序列）：

```powershell
py -3.12 scripts/evaluate_rfg_ucem_mc_fusion.py --output-dir results/rfg_ucem --sample-size 10000 --seeds 20261106 20261107 20261108 --proxy-limit 100 --test-limit 1000 --progress-interval 30
```

MC 输出为 `metrics_mc.csv`、`comparison_mc.csv`、`overlap_mc.csv`、`runtime_mc.json`、`analysis_mc.md`，均标记 `method=MC_estimate`。MC 不能替代最终真实去重物理序列的直接枚举。

MC 运行时会在终端 stderr 打印来源／seed、阶段开始与完成、耗时，并每 30 秒对仍在执行的阶段打印心跳；可用 `--progress-interval 10` 调整，或用 `--no-progress` 关闭。RFGuess `sample_batch` 是一次性接口，阶段内只显示**已耗时**，不伪报候选条数或百分比。物理序列生成器已有输出条数、检查数、速度和 ETA 日志。

**重要：** `origin/zhanglutong` 的 `sample_batch` 返回候选与原始 logP 数组不对齐，且原始 logP 未计 END；`src/models/rfg_ucem/rfguess_proposal.py` 在不改冻结模型与采样分布的前提下按候选重新批量计算 proposal logQ，并处理 32 字符强制结束。旧版 `results/rfg_ucem/metrics_mc.csv` 等在修正前生成的文件不可作为有效结论。修正后的单 seed／10k／每测试集前 1000 条仅为 smoke；详见 `results/rfg_ucem/analysis_rfguess_proposal_fix.md`。全空间逆权重 ESS 仍可能接近 1；另报告逐测试阈值的排名贡献 ESS，不将其当成置信区间。

RFG-UCEM 的 `ExpertLookup` 对所有专家保留统一查询接口。Open-Vocab Markov-PCFG 与 LearnedAffix 使用已加载候选流的 rank/score；PassLLM、Improved Markov、PCFG-Weir/Struct10/BPE、OMEN4 当前由 `missing_lookup` 适配器显式返回 `available=false,status=missing_expert`，不会把“候选流前缀未出现”或“缺少入口”伪装成零分。`query_all()` 与 `availability_report()` 可用于审计每个专家状态。

## RFGuess 真实物理序列

真实序列生成器位于 `scripts/generate_rfguess_sequences.py`，只调用 `origin/zhanglutong` 的冻结 RFGuess 特征与概率接口，新增部分是可恢复的优先队列遍历、去重、断点和校验。配置见 `configs/rfguess_sequence/config.json`。

```powershell
$env:PYTHONPATH = 'src'
# 两个来源各生成 10k smoke；不会把 smoke 当作正式成绩
py -3.12 scripts/generate_rfguess_sequences.py --source all --max-guesses 10000 --batch-size 1024 --processes 4

# 正式物理序列（耗时较长，可用 checkpoint 续跑）
py -3.12 scripts/generate_rfguess_sequences.py --source all --max-guesses 100000000 --batch-size 1024 --processes 4 --force

# 生成完成后直接枚举四个测试集
py -3.12 scripts/evaluate_rfguess_real.py
```

输出为 `results/rfg_ucem/{rockyou,000webhost}/rfguess_sequence.txt` 及对应 metadata。真实评测表使用 `method=real_enumeration`；不足 1M/10M/100M 时标记 `truncated_sequence`，不会补行，也不会用 Monte-Carlo 替代。

**速度与内存说明（2026-12-20 优化）：** 旧配置 `batch_size=16`、`processes=4` 时，sklearn `predict_proba` 在
`n_jobs>1` 下走 joblib 多进程（loky），每 16 个前缀就做一次进程调度/森林数组搬运，10k 序列实测 303s
（rockyou，峰值 8.99GB）/414s（000webhost，峰值 11.53GB）。现在默认 `batch_size=1024`，且
`RFGuessEnumerator._expand_batch` 在 `processes>1` 时把 `predict_proba` 包在
`joblib.parallel_backend("threading")` 中，只保留一份森林、按树并行。批量展开**不改变输出顺序**
（`tests/test_generate_rfguess_sequences.py` 已有 batch 1 vs 4 的一致性测试）。请在服务器上用
`--max-guesses 10000` 对比新旧参数的实际耗时与内存；1e8 时优先队列堆仍会随预算增长，
若内存不够再考虑按概率阈值剪枝或改用已实现的 MC 估计（标注为估计值）。

RFGuess 历史 MC 报告中 10M 八场景平均 15.148% 使用了修正前采样 logP；它仅作为历史引用，不能直接与修正后 MC 估计做同口径显著性比较。`scripts/evaluate_rfg_ucem_mc_directional.py` 现为融合 MC 入口；不再依赖先生成完整物理序列。

```powershell
$env:PYTHONPATH = 'src'
py -3.12 scripts/evaluate_rfg_ucem_mc_directional.py `
  --sample-size 10000 `
  --seeds 20261106 `
  --proxy-limit 100 --test-limit 1000
```

输出标记为 `method=MC_estimate`；最终提交仍以真实物理序列直接枚举为准。不要把单 seed／测试子集 smoke 当正式成绩。
