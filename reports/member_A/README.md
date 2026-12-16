# 分工 A · Markov N-gram 个人交付

> 邹瑛琦 2412744 · 《人工智能数据与模型安全》课程大作业 · 阶段一

## 入口

- 代码与运行说明：[`src/models/markov_ngram/README.md`](../../src/models/markov_ngram/README.md)
- 方法介绍：[`src/models/markov_ngram/方法介绍.md`](../../src/models/markov_ngram/方法介绍.md)
- 自动生成报告：[`analysis.md`](analysis.md)
- 特征画像结论：[`特征画像结论.md`](特征画像结论.md)
- 调参实验：[`调参实验.md`](调参实验.md)
- 与其他方法对比：[`与其他方法对比.md`](与其他方法对比.md)
- 五维特征定义：[`feature_definitions.json`](feature_definitions.json)
- 数据与仓库接入核查：[`数据核查与仓库接入说明.md`](数据核查与仓库接入说明.md)
- 结果文件：`results/markov_ngram/{metrics.csv, feature_profile.csv, runtime.json, config.json}`
- 测试：`tests/test_markov_ngram.py`（16 项，合成数据）

## 结果（本人实测，八场景均值）

| 预算 | 基础版 | 改进版（调参后） |
|---|---:|---:|
| 100 万次 | 1.574% | 2.244% |
| 1000 万次（主排名点） | 4.312% | 6.900% |
| 1 亿次 | 8.551% | 14.863% |

改进版在全部 8 个场景 × 3 档预算均优于基础版。课件基线（1.24% / 4.18% / 8.56%）
仅作参考，与本组实测分开标注。

## 复核

```powershell
# 在仓库根目录
py -3.12 tests/test_markov_ngram.py
py -3.12 scripts/run_markov_ngram_benchmark.py --config src/models/markov_ngram/config.json `
  --limit 1000000 --budgets 1000000,10000000,100000000 --out-dir results/markov_ngram
```

重新训练与评测需要 `data/processed/` 六份文件（`py -3.12 scripts/prepare_dataset.py`
生成；原始口令与完整猜测字典不进入版本库）。
