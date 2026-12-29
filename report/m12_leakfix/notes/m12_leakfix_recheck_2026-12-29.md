# M12 泄漏修复后的重训与重评结果（2026-12-29）

## 结论先行

修复 `seg_offset` 的泄漏并重新训练 RFGuess + 门控后，M12 的八场景均值由修复前（泄漏）的 **8.444875% / 17.204875% / 28.508750%** 降为 **3.453250% / 8.918375% / 17.450875%**（100万 / 1000万 / 1亿）。

| 预算 | 修复前（旧泄漏结果） | 修复后 | 差 | 相对下降 |
|---|---:|---:|---:|---:|
| 100 万 | 8.444875% | 3.453250% | -4.991625 pp | 59.11% |
| 1000 万（主指标） | 17.204875% | 8.918375% | -8.286500 pp | 48.16% |
| 1 亿 | 28.508750% | 17.450875% | -11.057875 pp | 38.79% |

**旧 M12 的 24 项成绩全部作废。** 修复后主指标 8.918375% 已低于不受该特征影响的 PassLLM 单模型（10.449500%）；按现有数字，PassLLM 在三个预算上均排第 1。修复前“M12 排第一”的结论不成立。

## 这次做了什么（服务器：AutoDL vGPU-32GB，实为 RTX 4080 32GB，16核/62GB，150GB数据盘）

1. 上传 `m12_leakfix_work`（不含旧 joblib 与 base 的 tar 141,380,608 字节；SHA-256 与服务端一致），解压到 `/root/autodl-tmp/m12_leakfix_work/`。
2. 基础环境：PyTorch 2.12.1+cu130、Python 3.12、Windows 端已校验的 `external_assets`（两 adapter SHA 与预期一致）。Mistral-7B-v0.1 base 经 `hf-mirror.com` 下载，两片都做 SHA-256 对得上；六份数据哈希此前已对上。
3. 装齐 `requirements-final.txt`（缺的 transformers 4.55.4、peft 0.17.1、bitsandbytes 0.51.0 等）。
4. **重训 RFGuess（修好的 `seg_offset`）**，参数 `n_estimators=30, min_samples_leaf=10, max_features=0.8, random_state=20261106, n_jobs=16`：
   - RockYou：8,908,437 个样本，build 37.7s，train 151.4s，peak RSS 17,038MB，模型 8,989,438,575 字节。
   - 000webhost：11,054,004 个样本，build 46.9s，train 247.6s，peak RSS 25,899MB，模型 16,258,031,370 字节。
5. 重训门控：从官方 1M train 用 seed=20261220 抽 100k（与原来相同规则）；特征位置 RockYou 890,051 / webhost 1,106,094；按原配置 60 epochs 训练 MLP `8→16→8→1 (tanh)`：RockYou 13.4s、webhost 15.7s，最后 epoch 训练 NLL 1.93463 / 2.19826。
6. 把新的两个 `official_gate_*_mlp16x8_tanh.pt` 覆到 `external_assets/m12/gates/`（旧泄漏 gate 留在 `gates_legacy_leaky/`）。
7. 跑 `scripts/run_final_m12.py --source rockyou` 和 `--source 000webhost`：每个来源直接采样 100,000 条（seed=50001），对四个测试集逐前缀用新门控与新 RF 概率评分，再算 MC 排名。耗时约 2h20min（含两来源采样和四测试集评分）。`FINAL_M12_ALL_DONE`。

## 修复后的 24 项（八场景 × 三预算，%）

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

## 修复后的正确排名（按 1000 万八场景平均；旧 RFGuess15.148 因同源泄漏已作废，单模型新值未重评）

1. PassLLM — 10.449500%
2. M12（修正后）— 8.918375%
3. FusionEqual3 — 8.246375%
4. Open-Vocab Markov-PCFG — 7.555625%
5. PCFG Structure10 — 7.282375%
6. Improved Markov — 6.900125%

100万/1亿也均是 PassLLM 最高。M12 修复后 1000万仅比 FusionEqual3 高 0.672 百分点、1亿仅高 0.141 百分点。

## 必须保留的警示：这个 MC 估计的方差仍然很大

- 新结果仍为 **单 seed=50001 的 Monte Carlo 排名估计**，不是 1 亿条物理候选的逐条枚举。
- 诊断：RockYou 权重 **ESS=1.000205**、max_weight_fraction=0.999897（几乎一条样本贡献全部权重）；000webhost **ESS=2.213512**、max_weight_fraction=0.624421。
- 所以即使按修正后的代码重算，**点估计依然很脆弱**；不能把 8.918375% 讲成“已实测/已确证”。要称可信成绩至少还需多种子、方差验证；正式提交需老师/组长确认口径。
- 没有重评 RFGuess 单模型的 24 项。它的旧结果同样作废。

## 本地产物

- `m12_leakfix_work/remote_outputs_corrected_2026-12-29/` 下有：两个 `strict_m12_*_direct_mc8.json`、两个 `.json` 配置/summary、两条 100k 样本流（jsonl.gz）、`corrected_m12_summary.json`、新 gate 报告与 `.pt`、重训日志。
- `m12_leakfix_work/remote_outputs_corrected_2026-12-29/corrected_m12_summary.json` 是汇总。
- 服务器仍在跑（截至结果写完）；**请去 AutoDL 控制台点“关机”停止计费**。所有结果已下载，不需要再等。
