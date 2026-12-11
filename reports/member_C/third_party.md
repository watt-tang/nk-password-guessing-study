# 开源组件与许可证

扩展实验依赖 NLTK 3.9.2，采用 Apache License 2.0。通过包接口复用 `FreqDist` 和 `LidstoneProbDist`，为 Markov 转移、PCFG 结构和终结符计算有限类别的平滑概率。项目未复制上游源文件，也无需下载 NLTK 语料。依赖版本固定在实验配置中。[概率模块源码](https://github.com/nltk/nltk/blob/3.9.2/nltk/probability.py) · [上游许可证](https://github.com/nltk/nltk/blob/3.9.2/LICENSE.txt) · [本地依赖配置](../../configs/markov_pcfg/requirements.txt)

参考了 NLTK `InterpolatedLanguageModel` 关于短上下文递归的接口结构，以及 `PCFG` 和 `induce_pcfg` 对产生式概率的处理。C 自行实现固定符号空间、按位置计数、回退与插值系数、缓存、语法结构、终结符收缩、适配协议，以及融合与评估。扩展实验所用的插值强度由 C 配置。[语言模型源码](https://github.com/nltk/nltk/blob/3.9.2/nltk/lm/models.py) · [PCFG 源码](https://github.com/nltk/nltk/blob/3.9.2/nltk/grammar.py)
