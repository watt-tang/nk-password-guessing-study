# B审查缺口闭环清单

本清单对应完善前的[审查快照](../requirements_audit_2026-12-12.md)。B个人范围的实现、实验、复现和交接材料已补齐；完整结论见[分析报告](analysis.md)。

| 原缺口 | 已完成的处理 | 证据 |
|---|---|---|
| 仓库预期原始pickle路径缺失 | 四文件按已有SHA复制到规定路径；新增只读完整数据复算命令，避免重写历史清单 | raw_path_verification.json、data_verification.json |
| 主模型缺PCFG专属画像 | 原始、插值、结构平滑三模型采用相同规范解析，增加语法模板、结构频次、字母及D/Y片段频次；九维共17451行，648组总数与正式分数一致 | feature_profile.csv、feature_definitions.json、profiles/*.verification.json、verification.json |
| 只有终结符上下文回退 | 增加固定10%结构先验平滑，两来源各生成1亿候选，24个新正式分数；权重在新成绩前冻结 | config.json、prior_statistics/、runs/PCFG_Structure10/、summary/ |
| 历史基线训练峰值缺失 | 在干净副本实际trainer进程内重新测量两来源：RockYou约136.84秒/698.96MiB，000webhost约221.72秒/1419.27MiB；保留历史null记录 | clean_reproduction.json |
| 缺干净环境验证 | 未复制学习模型或候选；两来源从源码重训基线、位置、Leet与BPE，7方法共14路各10万前缀逐字节匹配 | clean_reproduction.json |
| 课件基线参考差异不清楚 | 单列24项教师参考/本项目纯PCFG对照，并明确未知教师完整配置、不能声称精确复现 | teacher_reference_comparison.csv、analysis.md |
| 训练覆盖和评分接口边界 | 说明邮箱/网站结构不支持、完整100万输入与支持记录数区别；score为规范推导概率，C接口避免重复乘先验 | analysis.md、method_overview.md、DELIVERY_README.md |
| 此前另划验证集建议不属于课件流程 | 明确未新增课程验证集、未更改两训练文件、不用测试站点调权 | config.json、data_verification.json、analysis.md |
| 材料分散 | 汇总七方法168项成绩、曲线、方法原理、复现入口与六页B汇报提纲，生成B本地交接ZIP | all_methods_metrics.csv、analysis.md、method_overview.md、presentation_outline.md、handoff_manifest.json |

仍需正确保留的研究边界：结构平滑只覆盖训练已见结构；多轮固定划分结果不是未知站点普遍最优性的证明；计时口径不支持直接声称算法加速比。三模型融合另作小组第二阶段对照。组长仍须合并A/C/D/E、完成全组汇报和统一最终ZIP，不能把B交接包称为全组最终作业。

本次最终推送仅更新“丁子昂”个人分支，不合并主分支，不上传原始口令、学习词表、完整候选或依赖二进制。
