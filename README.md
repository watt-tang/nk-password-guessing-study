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
