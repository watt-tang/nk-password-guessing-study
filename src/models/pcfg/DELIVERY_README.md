# B个人交付与复现入口

本模块交付独立PCFG基线与六项工程对照：位置条件、位置回退、Leet联合掩码、基线/Leet50:50参数插值、BPE4096片段PCFG，以及固定10%结构先验平滑。每种方法有两个独立训练来源、八场景和三个预算；成绩与失败结果统一见[完成报告](../../../reports/member_B/completion/analysis.md)。

课件不设验证集。本项目没有增加课程数据划分或用测试集搜索权重。结构平滑只在父模型已见有效结构上重分配概率；它不是未见结构生成算法。给C的`score`是规范解析推导概率，分项概率从`base/grammar`取得，不能重复乘结构先验。

## 环境与数据准备

所有命令在D盘团队仓库根目录执行。Python3.12，本机解释器为`..\.tools\python312\python.exe`；下列`python`按本机路径替换。模型、原始数据、工具、缓存和ZIP均写D盘，不需要GPU。

1. 按仓库根README与课件下载四份MAYA原始pickle。`prepare-raw`接受包含`rockyou.pickle`等平铺文件的目录，也接受MAYA的`en/gaming/rockyou.pickle`等层级目录；仅在SHA256与已记录来源相同、目标不存在时复制，不覆盖不一致输入。
2. 当前工作区已有六份课程数据与冻结结果：使用只读`verify-data`，不要重新执行会覆盖共享清单的生成命令。首次克隆、尚无成品时，在准备原始文件后执行根目录`prepare_dataset.py`生成六文件；新运行的清单环境字段属于新实验记录，不能替换历史冻结配置中的哈希。
3. 上游固定源码、tokenizers CPU库分别准备到本模块忽略目录和仓库上一级D盘`.tools`。不使用预训练Rules、BPE词表或额外语料。

```powershell
python src/models/pcfg/completion_delivery.py prepare-raw --raw-root D:/人工智能数据与模型安全/data/raw
# 仅首次克隆且没有六份成品时运行：
python scripts/prepare_dataset.py
# 已有冻结实验的工作区用下面的只读检查：
python src/models/pcfg/completion_delivery.py verify-data
python src/models/pcfg/bootstrap.py sources
python src/models/pcfg/round3_dependency.py
python -m unittest discover -s src/models/pcfg -p "test_*.py" -v
```

`bootstrap.py sources`也支持`--archive`指定已下载的同一提交ZIP；仍逐项校验源码。`tokenizers0.22.1`安装脚本针对Windows x64，不向系统Python或C盘缓存安装；其他平台需相应CPU轮子及新的环境记录。

## 从干净工作副本重新训练

```powershell
python src/models/pcfg/completion_delivery.py clean-smoke
```

该命令在`artifacts/completion/clean/course_repo/`新建一次性D盘工作副本，拒绝覆盖现有副本。它只复制源码、固定上游源码、CPU依赖及经哈希核验的两份训练文件；不复制任何学习模型、词表、Rules或候选，也不复制测试文件。两来源顺序从头训练基线、位置、Leet、BPE，再生成七方法各10万条，核对共14个公开参考前缀SHA256。首次建立参考时对应已审计的正式候选流；推送后的公开`clean_reproduction.json`已含参考哈希，后续克隆不依赖旧私人候选。

两份基线的训练峰值在实际trainer进程内测量；顺序重训安排在正式生成与画像完成后。历史报告中的缺失峰值保留，新测值另存。该流程验证训练与候选前缀复现，不等同于重新测完每种方法的1亿候选。

若需重新产生全部正式分数，使用独立的实验输出副本，从新训练模型建立新的smoke/config/运行结果，不在历史报告目录覆盖运行。按原[位置实验README](README.md)、[Leet说明](LEET_README.md)、[插值/BPE说明](ROUND3_README.md)依次完成控制实验，再运行本次结构实验。新配置的资源/环境字段可以不同，成功率与候选前缀应通过核验；不要把新哈希写入旧冻结配置来绕过检查。

## 本次结构平滑与画像

在完整历史控制工作区中执行；每份成品拒绝静默覆盖：

```powershell
python src/models/pcfg/completion_experiment.py smoke
python src/models/pcfg/completion_experiment.py freeze
python src/models/pcfg/completion_experiment.py run --source rockyou
python src/models/pcfg/completion_experiment.py run --source 000webhost
python src/models/pcfg/completion_experiment.py summarize
python src/models/pcfg/completion_profiles.py --source rockyou
python src/models/pcfg/completion_profiles.py --source 000webhost
```

两生成来源可以并行，画像也可以等待正式结果，但先固定配置，工作进程只读加载已准备的评测视图。画像脚本长时间运行时不要修改源码；运行完成后核对源代码指纹。正式候选用二进制管道保存，不能使用Windows PowerShell普通文本重定向。

画像用同一来源的Leet规范解析定义三种比较模型的类别，补全语法模板、结构频次、字母片段频次与数字/年份频次。每维度分母为该测试站点该类别的目标数。罕见结构只按分母小于100合并。所有画像只用于解释，不用于候选筛选或权重选择。

完成数据复算、正式实验、画像和干净重训后：

```powershell
python src/models/pcfg/completion_report.py
python src/models/pcfg/completion_delivery.py package
```

`reports/member_B/completion/`包含168项七方法成绩、三模型九维画像、结构平滑配置、原始路径与数据核验、干净重训证明、新资源记录、课件参考差异表、图与分析。历史三个报告目录保留，用于查看每次改进及负结果。

## 交接与说明边界

本地B交接ZIP位于`src/models/pcfg/artifacts/completion/handoff/member_B_丁子昂.zip`，含B源码、固定上游源码及许可、运行说明、聚合结果与B汇报提纲；不含口令数据、学习词表、完整候选、缓存或依赖二进制。ZIP不提交Git，仓库中的`handoff_manifest.json`记录其文件清单和SHA256。它是给组长的B材料，不是全组最终提交包，组长仍需合并A/C/D/E和统一汇报。

课堂PCFG参考约7.21%与本项目纯PCFG7.008750%不是同一完整实现配置的严格复现；不能把分数差异写成数据清洗错误或伪称完全复现。普通PCFG不支持邮箱/网站结构，规范解析的0分也不是所有推导不可达。三模型轮转融合是后续小组对照，不是C的联合概率模型。
