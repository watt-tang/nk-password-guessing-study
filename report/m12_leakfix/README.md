# M12 泄漏修复：重训与重评（2026-12-29）

> **状态：参考分支，不是统一评测的正式排名成绩。** 本分支在 `fix/seg-offset-leak`（`94b546b1…`，main `8702316` + 因果 seg_offset 修复）之后，仅追加本次重训、重评、RF 轻量优化记录与产物；不修改 main 或其他分支。

## 0. 结论

修复 `seg_offset` 泄漏并重训 RFGuess + 门控后，M12 的八场景均值从旧泄漏结果 **8.444875% / 17.204875% / 28.508750%** 降到 **3.453250% / 8.918375% / 17.450875%**（100万 / 1000万 / 1亿）。

- **旧 M12 的 24 项全部作废。** 旧 RFGuess 单模型的 24 项也因同一特征泄漏作废。
- 修复后主指标 8.918375% 低于 PassLLM 单模型 10.449500%；**原先“M12 第一”的结论不成立**，不再引用。
- 本结果是 **单 seed 的 MC 估计**，不是统一评测的逐条枚举成绩。ESS=1.0002 / 2.2135，方差很大，见 §4。

## 1. 泄漏与修复

原 `seg_offset(pw,i)` 用完整 `pw` 的 `_seg_starts(pw)` 计算片段内偏移：当 `i` 恰为字符类型切换点时返回 0，等于偷看了位置 i 的字符类型；采样路径只传前缀，因此永不出现这个 0。

- 全测试集 4,149,753 个位置（含 END）中 505,195 个（12.17%）的 seg_offset 发生变化；仅第 26 维变化，i=0 无变化。
- 修复的语义（两个实现等价）：**只用已生成的前缀**，即“前缀末尾同字符类型 run 的长度”（或对前缀调用原分段函数）。
- `fix/seg-offset-leak` 的实现：`prefix_seg_offset(pw,i)=seg_offset(pw[:i],i)`，并更新 `prefix_features`、`gate_feature_collection.py`、`evaluate_gated_fusion_mc.py`、`e_value_guard.py`；新增 `tests/test_rfguess_prefix_features.py`。
- 本次重训使用的是同一语义的独立工作副本（`_causal_seg_offset(pw[:i])`）；修复后的因果特征值一致。

## 2. 重训/重评流程（全部只用官方训练数据训练门控；没有用测试集调参）

服务器：AutoDL vGPU-32GB（实为 RTX 4080 32GB），16 核 / 62GB，150GB 数据盘；PyTorch 2.12.1+cu130。

1. 重训两个 RFGuess：`n_estimators=30, min_samples_leaf=10, max_features=0.8, random_state=20261106, n_jobs=16`。
   - RockYou：8,908,437 样本，build 37.7s，train 151.4s，peak RSS 17,038MB，模型 8,989,438,575 字节。
   - 000webhost：11,054,004 样本，build 46.9s，train 247.6s，peak RSS 25,899MB，模型 16,258,031,370 字节。
2. 重训两个门控：官方 1M train 按原规则 seed=20261220 抽 100k；特征位置 890,051 / 1,106,094；MLP 8→16→8→1 tanh、60 epochs（13.4s / 15.7s），最后 epoch 训练 NLL 1.93463 / 2.19826。
3. 用新 gate 覆盖 `external_assets/m12/gates/official_gate_*_mlp16x8_tanh.pt`（旧 gate 备份在 `gates_legacy_leaky/`；**旧 gate 不可用**）。
4. `python scripts/run_final_m12.py --source rockyou|000webhost`：每来源 100,000 条直接采样（seed=50001，4 个测试集用同一顺序），用新门控 + 新 RF 评分，做 MC 排名估计；两来源全程约 2h20min。

## 3. 修复后的 24 项（八场景 × 三预算，%）

| 场景 | 训练→测试 | 100万 | 1000万 | 1亿 |
|---:|---|---:|---:|---:|
| 1 | rockyou→rockyou | 4.526 | 16.209 | 33.166 |
| 2 | rockyou→000webhost | 1.258 | 3.983 | 8.973 |
| 3 | rockyou→taobao | 1.269 | 4.184 | 10.468 |
| 4 | rockyou→libero | 9.965 | 18.807 | 29.242 |
| 5 | 000webhost→rockyou | 2.143 | 6.946 | 16.259 |
| 6 | 000webhost→000webhost | 3.150 | 7.983 | 14.375 |
| 7 | 000webhost→taobao | 0.823 | 2.451 | 6.147 |
| 8 | 000webhost→libero | 4.492 | 10.784 | 20.977 |
| — | **八场景平均** | **3.453250** | **8.918375** | **17.450875** |
| — | 同站平均（1,6） | 3.838 | 12.096 | 23.7705 |
| — | 跨站平均 | 3.325 | 7.859167 | 15.344333 |

按 1000 万八场景平均（旧 RFGuess 已作废、新 RFGuess 单模型未重评）：
1. PassLLM 10.449500%；2. M12（修复后）8.918375%；3. FusionEqual3 8.246375%；4. Open-Vocab 7.555625%；5. PCFG Structure10 7.282375%；6. Improved Markov 6.900125%。

## 4. 必须保留的统计警示

- 单 seed=50001 的 **Monte Carlo 排名估计**，不是 1 亿条物理猜测流的统一评测。
- 诊断：RockYou 权重 ESS=1.000205、max_weight_fraction=0.999897；000webhost ESS=2.213513、max_weight_fraction=0.624421（几乎由一条样本贡献全部权重）。
- 因此不能把 8.918375% 讲成“已实测/确证”；也不能据这个单 seed 排名宣称稳定超过 FusionEqual3。
- 正式成绩要求见 `notes/score_protocol_2026-12-29.md`（需用实际有序猜测流经 `evaluate_guesses.py`，`ranking_ready=true`）。
- 修复后 RFGuess 单模型的独立 24 项**没有重评**（旧 15.148% 作废）。一个基于 M12 样本流的快速 IS 估计约 7.94%（ESS 同样低），详见 notes。

## 5. 目录

- `results/strict_m12_*_direct_mc8.json`：两来源 × 四场景的 MC 结果/diagnostics（主结果）。
- `results/strict_m12_*.json`：采样配置摘要（sample size/seed/gate path/stream sha）。
- `results/corrected_m12_summary.json`：汇总（含旧对旧差异、同站/跨站）。
- `metadata/official_gate_*_report.json`、`metadata/rfguess_*.json`：门控/RF 训练元数据。
- `metadata/rf_opt_measurements_2026-12-29.json`：RF 轻量优化（未进入 M12）。
- `artifacts/gates/*.pt`：新门控权重（~6KB，供复算；正式路径仍以 external_assets 为准）。
- `samples/strict_m12_*.jsonl.gz`：两来源 100k 的采样流（每个来源一条，含 password/log_probability，供复算）。
- `logs/`：RF 重训、gate 重训、最终 M12 运行日志（来自服务器）。
- `notes/`：过程记录原文（路径多按本地工作区；本 README 与 JSON 为准）。

复算示例（需要外部资产/数据/环境）：
```bash
python fusion_m12/04_scripts/evaluate_gated_fusion_direct_mc.py --source rockyou \
  --gate-model report/m12_leakfix/artifacts/gates/official_gate_rockyou_mlp16x8_tanh.pt \
  --sample-stream report/m12_leakfix/samples/strict_m12_rockyou.jsonl.gz \
  --output report/m12_leakfix/results/strict_m12_rockyou_direct_mc8.json
```

## 6. RF 轻量优化（独立于上面 M12 结果）

在 900k 训练 / 100k 验证（官方 1M train 内随机切分，seed=20261229）上试了 4 个配置：只有 `n_estimators 30→60` 一致改善验证 NLL：RockYou 2.264585→2.256819，000webhost 2.810628→2.792678；加权 NLL -0.522%，top-1 33.187%→33.268%。leaf5 的 NLL 变差，order8 收益约 0.09%。已用 60 树全 1M 重训并另存 `rfguess_opt60_*.joblib`（未覆盖 M12 权重）。

用 M12 样本流做 1/q 加权的快速 RF 单模型估计：修复后 30 树约 **7.94%**（10M 八场景平均）；60 树 **预计 ~8.0%（7.9–8.2%）**。测试集没有用于模型选择；该估计 ESS 极低，不能当正式成绩。

## 7. 下一步建议

- 若要冲 12%：现有 11 个枚举流同一笔 10M 预算的贪心混配只有约 8.65%（并集无预算约束的上界 14.23%）。必须有 **PassLLM 的有序候选流** 才能做候选级融合；该流目前在仓库中缺失（只有 MC 采样结果）。
- 在老师/组长确认 MC 估计口径前，所有数字只能标“修复后 MC 点估计”。
