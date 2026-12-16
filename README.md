# 口令猜测课程作业｜实验与数据

## 独立共享方案：三模型融合（小组第二阶段候选）

**请组内优先查看：[PCFG＋OMEN4＋词根词缀，固定1:1:1融合](experiments/fusion_equal3/README.md)。** 当前固定划分上，1000万次八场景均值为 **8.246375%**，1亿次为 **17.309500%**；两档高于本次核对的A/B/C个人方案。100万预算及部分场景存在退步，详见[完整对比与24项成绩](reports/group_fusion_equal3/README.md)。

此方案单独放在 `experiments/fusion_equal3/` 与 `reports/group_fusion_equal3/`，供全组选择第二阶段方案；不计入成员B个人PCFG任务，也不替代C的联合概率模型。

## 成员B个人交付

成员B的完整个人交付见 [PCFG交付入口](src/models/pcfg/DELIVERY_README.md) 与 [七方法实验及完善报告](reports/member_B/completion/analysis.md)。已有冻结实验的数据检查使用只读 `completion_delivery.py verify-data`，避免覆盖历史清单。

## 课程数据

数据来源和划分规则见课程材料第 3、4 页。脚本只使用 Python 3.12 标准库。

## 生成和验证

在项目根目录执行。

```powershell
py -3.12 scripts/prepare_dataset.py
py -3.12 scripts/prepare_dataset.py --verify
```

第一条命令读取 `data/raw/` 的四个原始 pickle，先依次生成 RockYou、000webhost、Taobao 和 Libero 的测试集，再生成 RockYou 和 000webhost 的训练集。每份测试集抽取 100,000 种口令，每份训练集抽取 1,000,000 条记录。每次抽样独立使用种子 `20261106`。清洗只去掉行尾 CR 和 LF，保留大小写与普通空格。

第二条命令检查六个文件的记录数、格式、测试集唯一性和交集，并从原始 pickle 重新计算每一行，验证空格和训练集重复频次。两条命令均将统计和 SHA-256 写入 [dataset_manifest.json](reports/dataset_manifest.json)。终端和报告只显示统计信息。

## 原始数据来源

| 本地文件 | MAYA 仓库中的原始相对路径 |
| --- | --- |
| `data/raw/rockyou.pickle` | `datasets/en/gaming/rockyou.pickle` |
| `data/raw/000webhost.pickle` | `datasets/en/forum/000webhost.pickle` |
| `data/raw/taobao.pickle` | `datasets/zh/e-commerce/taobao.pickle` |
| `data/raw/libero.pickle` | `datasets/it/mail/libero.pickle` |

下载链接和引用信息见 [MAYA 官方 README](https://github.com/williamcorrias/MAYA-Password-Benchmarking#datasets) 和 [官方下载脚本](https://github.com/williamcorrias/MAYA-Password-Benchmarking/blob/e529a09585301ee7f8d53e9489615a057c499b6c/script/utils/download_raw_data.py)。四份数据在上游均标记为 `formatted`，使用压缩包中的原始 pickle 字节。原始数据和生成的口令字典应保留在本地，项目的 `.gitignore` 已排除这些文件。

完成数据验证后，MAYA 工作树中的无关文件已移入 Windows 回收站。保留了上游 Git 元数据、来源和引用说明、许可文件及下载代码。逐项清理记录见 [maya_cleanup.json](reports/maya_cleanup.json)。
