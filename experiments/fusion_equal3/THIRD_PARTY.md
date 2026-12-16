# 来源与复用范围

本目录historical保留此前独立课程实验的本地脚本，字节指纹在provenance.json。没有把本目录的新包装器宣称为论文原版算法。

实际统计训练与枚举依赖[lakiw/pcfg_cracker](https://github.com/lakiw/pcfg_cracker/tree/b04bbdadfe8928fd1287fa73ad1aa46a297ff83a)固定提交；下载ZIP后只提取upstream.json列出的源码和上游说明，不提取任何预训练Rules。上游作者、引用和许可信息以随源码保留的readme.md及上游仓库为准，不在此自行添加另一种许可证。

原始OMEN项目为[RUB-SysSec/OMEN](https://github.com/RUB-SysSec/OMEN)。本实验实际使用前述固定PCFG仓库内的Python OMEN实现，并明确采用IP+CP+LN、不使用EP。

LearnedAffix为本实验的简化词根/联合词缀频次组合。FusionEqual3为固定轮转基线，没有实现GuessFuse完整算法，不把参考研究的名称或数值当作本方案复现成果。
