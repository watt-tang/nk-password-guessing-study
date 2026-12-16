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

## A 模块：Markov N-gram 真实八场景实验

成员 A（邹瑛琦 2412744）的完整个人交付见 [交付入口](reports/member_A/README.md)、
[模型与运行说明](src/models/markov_ngram/README.md) 与 [自动生成报告](reports/member_A/analysis.md)。
代码在 `src/models/markov_ngram/`，结果在 `results/markov_ngram/`，报告在
`reports/member_A/`，单元测试为 `tests/test_markov_ngram.py`。

```powershell
py -3.12 tests/test_markov_ngram.py
py -3.12 scripts/run_markov_ngram_benchmark.py `
  --config src/models/markov_ngram/config.json `
  --limit 100000000 --budgets 1000000,10000000,100000000 --out-dir results/markov_ngram
```

八场景均值（本人实测，改进版经训练集内部 holdout 调参）：1e6 基础版 1.574% / 改进版 2.244%；
1e7 4.312% / 6.900%；1e8 8.551% / 14.863%。结果文件与 `reports/dataset_manifest.json` 数据清单同源（六份
文件 SHA-256 一致，核查见 `reports/member_A/数据核查与仓库接入说明.md`）。原始口令与
完整猜测字典不进入版本库。五维特征分类口径以组长最终定稿为准。调参实验见
`reports/member_A/调参实验.md`，与其他方法对比见 `reports/member_A/与其他方法对比.md`。
