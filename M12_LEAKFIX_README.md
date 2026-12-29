# M12 泄漏修复后续工作（参考分支 `重做`）

本分支基于 `fix/seg-offset-leak`（main 8702316 + 因果 seg_offset 修复），追加 2026-12-29 的重训/重评结果。**旧 M12 / 旧 RFGuess 数字已作废。**

- 入口：[report/m12_leakfix/README.md](report/m12_leakfix/README.md)
- 新 M12 三档（单 seed MC）：**3.453250% / 8.918375% / 17.450875%**；ESS 1.00/2.21，不是统一评测正式成绩。
- 结果 JSON、门控、采样流、日志在 `report/m12_leakfix/`。
- 本分支不改 main 或其他分支。
