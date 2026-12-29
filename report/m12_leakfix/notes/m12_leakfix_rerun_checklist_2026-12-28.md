# M12 seg_offset 泄漏修复：要队友共享什么 + 服务器怎么租（2026-12-28）

结论：**不需要登录原服务器**——让队友把原 `external_assets` 打包共享，再租一台满足条件的服务器即可。但只改代码不够，必须重训 RFGuess、重训门控并重跑 M12。

## 一、必须向队友要的资产

路径以 main@8702316 的 `configs/final_m12.json` 为准（`external_assets_not_in_git`）。建议让队友把整个 `external_assets/` 目录压缩，附 SHA-256 清单。

| 资产 | 配置里的路径 | 说明 |
|---|---|---|
| Mistral-7B-v0.1 底模 | `external_assets/mistral-7b-v0.1/` | 需含 `config.json`、`model.safetensors.index.json` 和全部权重分片，约 14–15GB |
| PassLLM 上游代码 | `external_assets/passllm_upstream/` | 含 `src/search/search.py`、`src/utils/tokenize.py`；版本要与他们一致 |
| RockYou PassLLM adapter（**step 2930 final**） | `external_assets/passllm/rockyou/` | 含 `adapter_model.safetensors`、`adapter_config.json`；期望 SHA-256 `1a8ef2ff1207a92633f6cce6546e653d2c637b8dd9886d55e8ffe4acdbf58367` |
| 000webhost PassLLM adapter（**step 2175**） | `external_assets/passllm/000webhost/` | 期望 SHA-256 `e5a61b0cc435b9576a095374d504b34ae81502809930e67b614f1664c52c5450` |
| 官方数据六份 | `data/processed/train/*.txt`、`data/processed/test/*.txt` | 本地 `nk-password-guessing-study/data/processed/` 已有六份；`run_final_m12.py --check` 会验 SHA；如不一致再要 |
| 环境记录 | `requirements-final.txt` 之外：`pip freeze` / torch+CUDA 版本 | 尤其 PyTorch 的 CUDA 版本、transformers、peft、scikit-learn、numpy；`fusion_m12/04_scripts/check_environment.py` 的输出也行 |

**可选、仅用于对照/省时间（不用于新结果）**：
- 旧的两个 gate `.pt`：`external_assets/m12/gates/official_gate_{rockyou,000webhost}_mlp16x8_tanh.pt`（泄漏特征上训练的，修复后不能再用，只做 before 对照）。
- 旧的 gate 特征缓存 `runs/official_gate_{source}_features.npz`、gate 训练报告、`results/final_m12/strict_m12_*`（样本流 + 结果 JSON）。
- 旧 RFGuess 两个 `.joblib`（本地已有，无需再要；旧的也需重训后作废）。

不用要：`passllm/rockyou_best_loss_1900`（那是历史对照，不是 M12 实际使用的 2930）、FusionEqual3/FusionEqual4 的 artifact。

## 二、服务器怎么租

原环境记录：PassLLM 用 RTX 5080 16GB 显存（RockYou 训练约 22.05 小时）；RFGuess 训练在 192 核 / 1TB 内存环境，训练 606 / 779 秒，峰值 25.2 / 38.9GB。修复只需要重训 RFGuess 与门控，不需要重训 PassLLM。

- **CPU/内存**：RFGuess 重训建议至少 16–32 个逻辑核、64GB+ 内存（原峰值近 39GB）；如果原 192 核环境不稳定，安全起点是 32 核 / 64–128GB。
- **GPU**：门控特征采集、重训门控、M12 采样和评分需要 CUDA 显卡；至少 16GB 显存（原 RTX 5080 16GB），24GB 更稳。
- **磁盘**：底模约 15GB + RFGuess 25GB + adapter/数据/样本流/输出，建议留 100GB 以上。
- **系统/Python**：Linux + Python 3.12 + CUDA 版 PyTorch、`requirements-final.txt`。
- **时间预估**：RFGuess 重训两来源在 192核上合计约 23 分钟；门控特征采集、门控重训、重采样 10 万条 ×2 + 评分没有现成耗时，按小时到一天量级预留；不要先买最长周期。

## 三、顺序

1. 队友打包 `external_assets/` + 环境版本 + SHA；你放到 main 仓库根目录下。
2. 在专用机器上把 `data/processed` 六份放好，跑 `py -3.12 scripts/run_final_m12.py --check`，必须全部通过。
3. 在**新分支/工作副本**里修 `src/models/rfguess/rfguess.py` 的 `seg_offset`（只用前缀）并加 `prefix_features(pw,i)==prefix_features(pw[:i],i)` 测试。
4. 用同样超参重训两个 RFGuess；丢掉旧 gate feature 缓存，重采特征、重训两个 gate；重采样 M12 并重评。
5. 旧的 RFGuess 24 项和旧 M12 结果全部作废；PassLLM 不受影响；FusionEqual3、A/B/C 不受影响。

可直接发群里的话：

> 我们发现 seg_offset 用完整口令会被未来字符类型泄漏，得重训 RFGuess + 重训门控重跑 M12。麻烦把 external_assets 打包共享（mistral-7b-v0.1、passllm_upstream、passllm/rockyou（2930）、passllm/000webhost（2175）、m12/gates 两个 .pt），再给一下 gate 特征缓存、旧 final_m12 结果、pip freeze 和 CUDA/torch 版本。数据我们这边已有，先跑 run_final_m12.py --check。旧 gate 和旧 RF 只作对照，不用来出新成绩。
