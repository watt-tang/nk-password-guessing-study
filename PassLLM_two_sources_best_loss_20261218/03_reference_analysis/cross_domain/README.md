# PassLLM 跨域泛化统计归因

模型固定为 RockYou QLoRA 的 step 2930，未训练或修改。

## 核心结果

- 1000 万次 Monte Carlo 覆盖：RockYou 19.952%，000webhost 4.996%，Taobao 4.875%，Libero 22.097%。
- 最高与最低差距：17.222 个百分点，独立抽样 bootstrap 95% CI 为 16.944–17.514 个百分点。
- 字符级 top-1 准确率：RockYou 29.82%，000webhost 21.59%，Taobao 19.98%，Libero 28.39%。
- 字符级 ECE：RockYou 0.0585，000webhost 0.1216，Taobao 0.1178，Libero 0.0757。

结果表明，远域来源同时出现覆盖下降、字符预测准确率下降和约两倍的校准误差。四个来源不足以把性能差异完全归因于输入分布，因为数据集难度仍是混杂因素。

## 文件

- `cross_domain_metrics.json`：完整统计和置信区间。
- `figures/fig1_distribution_distance_heatmap.pdf/png`：分布差异热力图。
- `figures/fig2_reliability_curves.pdf/png`：字符级可靠性曲线。
- `figures/fig3_cross_domain_generalization.pdf/png`：跨域泛化对比。
- `figures/latex_includes.tex`：LaTeX 图片引用。
- `run_cross_domain_analysis.py`：冻结模型的概率校准与统计脚本。
- `figures/gen_fig*.py`：可复现绘图脚本。

## 评估口径

- 覆盖率来自修正后的完整 logits、float32 字符子集概率及 10 万 Monte Carlo 样本排名估计。
- 校准统计的预测单元是下一字符或 EOS，概率空间为 95 个可打印字符加 EOS。
- 置信度为 top-1 预测概率，正确性为 top-1 是否等于观察到的字符或 EOS。
