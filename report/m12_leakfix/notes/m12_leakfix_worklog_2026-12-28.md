# M12 seg_offset 泄漏修复 · 本机已完成（2026-12-28）

- 修复工作副本：[m12_leakfix_work/](m12_leakfix_work/)（源自 main@8702316 的 tmp 快照，原快照未动）
- 改动文件：`m12_leakfix_work/src/models/rfguess/rfguess.py`、新增 `tests/test_rfguess_causal_features.py`
- 补丁：`m12_leakfix_work/seg_offset_leak_fix.patch`
- 详细说明：`m12_leakfix_work/修复说明_2026-12-28.md`

## 结果

- 修复后 4 条回归测试通过；同一测试在修复前 4 条全失败。
- 全测试集 4,149,753 个位置中 505,195 个（12.17%）的 seg_offset 改变；只改第 26 维；i=0 无变化。
- 六个官方数据文件 SHA-256 6/6 匹配；py_compile 通过。
- `run_final_m12.py --check` 只差 external_assets：底模、upstream、两个 adapter、两个 gate 等。

## 仍需

重训 RFGuess（两来源）→ 重采 gate 特征并重训两个 gate → 重采样 M12 → 重评。旧 RFGuess 和旧 M12 数字全部作废；PassLLM、FE3、A/B/C 不受影响。

## 20:40–21:06 更新：external_assets.zip 已到并提取

- external_assets.zip 105,517,620 字节，57 entries，testzip OK；解到 `m12_leakfix_work/external_assets/`。
- adapter SHA 两个都对上；gate 两个在；passllm_upstream 在；data 6/6 对上；RFGuess 两个 joblib 用硬链接补进副本根。
- 从 Hugging Face 下了 Mistral-7B-v0.1 到 `external_assets/mistral-7b-v0.1/`（9,942,981,696 + 4,540,516,344 bytes 两片，均 sha256 核对; 小文件 blobId 核对）。
- `run_final_m12.py --check` **passed**；`check_environment.py` **passed**。
- 仍缺：本机没有 torch/transformers/peft/safetensors 等包；没有 nvidia-smi/CUDA GPU；内存也不足 RFGuess 重训。下一步要租 GPU/内存服务器。
