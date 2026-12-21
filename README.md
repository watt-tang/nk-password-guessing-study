# 口令猜测方法的设计与评估

最终模型为 **严格 M12 前缀门控融合模型**：在每个口令前缀位置，融合 PassLLM 与 RFGuess 的下一字符分布。训练来源为 RockYou、000webhost；每个模型分别在 RockYou、000webhost、Taobao、Libero 上评分，共八个场景。

| 预算 | 八场景平均成功率 |
|---:|---:|
| 100 万次 | 8.444875% |
| **1000 万次（主指标）** | **17.204875%** |
| 1 亿次 | 28.508750% |

成绩为**直接融合采样后的 Monte Carlo 排名估计**，不是相应预算的物理猜测序列逐条枚举。完整实验口径、外部资产哈希和复现步骤见 [运行说明](report/运行说明.md)；方法与八场景分析见 [方法介绍](report/方法介绍.md)。

## 环境与入口

- Python 3.12；融合推理使用支持 CUDA 的 PyTorch 环境。
- 依赖：`requirements-final.txt`。GPU 环境需单独安装适配 CUDA 的 PyTorch。
- 最终入口：`scripts/run_final_m12.py`；配置：`configs/final_m12.json`。
- M12 实现：`fusion_m12/04_scripts/`；PassLLM：`src/models/passllm/`；RFGuess：`src/models/rfguess/`。

两个专家的已有权重在最终融合中保持冻结。严格 M12 使用 RockYou **第 2930 步 final adapter**、000webhost **第 2175 步选定 adapter**，以及各自的 RFGuess 模型和 MLP 门控权重。

## 数据和外部资产

正式实验使用 `data/processed/train/` 下两份各 100 万条官方训练文件，以及 `data/processed/test/` 下四份各 10 万种官方测试口令。六份文件的固定 SHA-256 见[运行说明第 3 节](report/运行说明.md#3-官方数据准备与校验)。已有成品直接放入对应目录；需要从本地原始 pickle 重新生成时执行：

```powershell
py -3.12 scripts/prepare_dataset.py
py -3.12 scripts/prepare_dataset.py --verify
```

原始数据来自 [MAYA 数据集](https://github.com/williamcorrias/MAYA-Password-Benchmarking#datasets) 的 RockYou、000webhost、Taobao 和 Libero；数据准备脚本读取 `data/raw/` 下对应的四个 `.pickle` 文件。数据清洗、固定划分和六文件校验以[运行说明](report/运行说明.md)为准。

以下资产**不随 Git 仓库分发**，按 `configs/final_m12.json` 放置：

| 资产 | 路径 |
|---|---|
| Mistral-7B-v0.1 底模 | `external_assets/mistral-7b-v0.1/` |
| PassLLM 原始代码 | `external_assets/passllm_upstream/` |
| 两份 PassLLM adapter | `external_assets/passllm/rockyou/`、`external_assets/passllm/000webhost/` |
| 两份 RFGuess 模型 | `rfguess_rockyou.joblib`、`rfguess_000webhost.joblib` |
| 两份 M12 MLP 门控权重 | `external_assets/m12/gates/` |

底模、权重、原始口令和大规模猜测字典由 `.gitignore` 排除。RockYou 第 1900 步 best-loss adapter 位于 `external_assets/passllm/rockyou_best_loss_1900/`，仅用于对照，不替代第 2930 步 final 权重。

## 复现严格 M12

在仓库根目录执行：

```powershell
py -3.12 -m pip install -r requirements-final.txt
py -3.12 scripts/run_final_m12.py --check
py -3.12 scripts/run_final_m12.py --source rockyou
py -3.12 scripts/run_final_m12.py --source 000webhost
```

`--check` 核对六份官方数据哈希、外部资产路径和两个 PassLLM adapter 的 SHA-256。两次来源运行各采样 **100,000 条**，种子均为 **50001**，并用同一批样本计算四场景、三档预算的 MC 排名估计。输出目录为 `results/final_m12/`：

| 训练来源 | 采样流 | 四场景结果 |
|---|---|---|
| RockYou | `strict_m12_rockyou.jsonl.gz` | `strict_m12_rockyou_direct_mc8.json` |
| 000webhost | `strict_m12_000webhost.jsonl.gz` | `strict_m12_000webhost_direct_mc8.json` |

每档预算将两个结果文件中的八项 `budgets[预算].hits` 相加，再除以 `8 × 100000`，得到八场景平均成功率。历史严格 M12 三档总命中数依次为 **67,559、137,639、228,070**；重新运行以本次结果文件为准。

## 展示与补充实验

- 答辩 Beamer：[源码](report/beamer/slides.tex)、[PDF](report/beamer/defense.pdf)。
- 图表数据与绘图脚本：`report/beamer/metrics.csv`、`report/beamer/curves.py`、`report/beamer/figures.py`。
- 传统方法与补充对照代码见 `experiments/`，分析见 `reports/`。
