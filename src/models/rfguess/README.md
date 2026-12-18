# RFGuess 口令猜测（成员 E 任务）

对 Wang et al., *Password Guessing Using Random Forest*（USENIX Security 2023）trawling 批量猜测流程的复现与适配。

## 结果一览

**八场景平均成功率**（蒙特卡洛估计，1000 万次采样）：

| 计分点 | 八场景平均 | 同站平均 | 跨站平均 |
|---|---:|---:|---:|
| 100 万 | 6.94% | 8.45% | 6.43% |
| 1000 万 | **15.15%** | 19.00% | 13.86% |
| 1 亿 | 26.00% | 31.77% | 24.08% |

1000 万次八场景平均（课程排名主指标）**15.15%**，超过三个基线：PassLLM 10.95%、PCFG 7.21%、Markov 4.18%。

## 目录结构

```
rfguess_e/
├── rfguess.py            # 核心库：字符编码/26维特征/训练/平滑/采样/蒙特卡洛估计
├── prepare_splits.py     # 数据划分（与全组字节级一致）
├── train.py              # 训练（忠实论文参数 min_samples_leaf=10, max_features=0.8）
├── evaluate.py           # 蒙特卡洛评测（8场景×3计分点+曲线+特征画像）
├── deliver.py            # 汇总生成 metrics.csv / config.json / runtime.json
├── figures.py            # 图表
├── analysis.md           # 完整实验报告
├── config.json           # 模型与评测配置
├── runtime.json          # 训练/采样耗时与资源
├── data/                 # 6 份划分文件（train/test，SHA-256 与全组一致）
├── models/               # 训练配置 json（模型本体 9~16GB 在 GPU 服务器，未随附）
├── results/
│   ├── metrics.csv              # 24 个成功率（8场景×3计分点）
│   ├── metrics_{source}.csv     # 分训练来源
│   ├── curves_{source}.csv      # 7 档预算曲线
│   ├── feature_profile_{source}.csv  # 五维特征画像
│   └── summary.json             # 汇总数字
└── figures/              # success_curves / feature_profile / same_vs_cross
```

## 关键实现说明

- **26 维特征** = 6 阶前缀 ×（字符类型, 类内序号, 键盘行, 键盘列）+ 2 个位置特征。
- **96 类分类** = 95 个可打印 ASCII + 结束符 Es；add-δ 平滑 δ=0.001。
- **训练**：完整 100 万条/来源，30 棵 CART 树（gini），min_samples_leaf=10，max_features=0.8。
- **评测**：论文同款蒙特卡洛猜测次数估计（Dell'Amico & Filippone），1000 万次祖先采样；显式枚举 1 亿次在 RFGuess 生成速度（130~677 pw/s）下不可行。
- 训练/评测在 AutoDL GPU 服务器（192 核/1TB 内存）完成；随机森林为 CPU 计算，未用 GPU。

## 复现

见 `analysis.md` 第 10 节。核心命令：

```bash
python train.py --source rockyou --max-passwords 1000000 --min-samples-leaf 10 --max-features 0.8 --n-jobs 30
python evaluate.py --source rockyou --n-samples 10000000
```
