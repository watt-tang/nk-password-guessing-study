# RFGuess 真实物理序列评测

- method: `real_enumeration`
- 评测方式：逐行读取 RFGuess 真实去重物理序列，直接在四个测试集上计分。
- 实际只枚举每来源前 **10,000** 条，八场景平均 **0.086125%**；这是 10k smoke 的观测值，**不是** 10M 预算成绩。
- 若任一序列不足 100M，相关单元会标记 `truncated_sequence`，不会补行或改写为 Monte-Carlo 结果。

本报告与 `metrics_rfguess_real.csv` 不包含 Monte-Carlo 估计。
