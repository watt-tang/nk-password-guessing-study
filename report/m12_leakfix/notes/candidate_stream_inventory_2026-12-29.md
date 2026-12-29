# 仓库可用枚举候选流盘点与 10M 联合上限（2026-12-29）

范围：本地 `results/`、`nk-password-guessing-study/`、`branch_reviews/`、`m12_leakfix_work/` 全部递归查找。

## 有（11 个方法的两个来源 10M/100M 猜测流）
- FusionEqual3：`results/alternatives/guesses/FusionEqual3/{rockyou,000webhost}_{10000000,100000000}.txt`
- PCFG 系（`nk-password-guessing-study/src/models/pcfg/artifacts/`）：Structure10、Interp50、Leet_JointMask、Weir_pure_c1、Position_Backoff、Position、BPE4096（每种 2×100M）
- OMEN3、OMEN4、LearnedAffix：`results/alternatives/guesses/.../{rockyou,000webhost}_10000000.txt`

## 没有（确认不是路径问题）
- **PassLLM/白名单的有序 guesses 流**：`branch_reviews/.../passllm-two-sources-best-loss-...` 只有 adapter、训练元数据、validation 图和 evaluation_summary；没有 guess 文件或采样流文件。PassLLM 的评测是 MC sampling 的。
- **Open-Vocab 的 guesses 流**：`open_vocab_benchmark.json` 只有 checkpoint 命中数；`run_open_vocab_benchmark.py` 把 `*_open_vocab.tsv` 写在 `tempfile.TemporaryDirectory`，出数后自动删。可重跑，但耗时和代价不小。

## 联合检查（本地 CPU，未动服务器）
- 不限制预算：对 11 个方法各取前 10M 的命中**并集**：rockyou 训练源 15.035%，000webhost 训练源 13.424%，八场景平均 **14.23%**。这是无预算约束的极端并集上界，不可当10M成绩。
- 同一笔 10M 预算做贪心混配：rockyou 源 8.867%（8M PCFG_BPE4096 + 2M LearnedAffix），000webhost 源 8.434%（3.7M PCFG_Leet_JointMask + 4.3M OMEN4 + 2M OMEN3），八场景平均 **8.65%**。比 FusionEqual3 的 8.246% 略高，仍远低 12%。
- 因此：现有枚举流混配不能达到 12；必须有 PassLLM 的候选流（或新模型）。
