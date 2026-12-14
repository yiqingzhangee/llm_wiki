# 来源：e-means 与 PLSCAN 团伙发现适配核查

核查日期：2026-12-13。外部公开资料核查，不是 `raw/` 摄入。

完整报告：[e-means与PLSCAN团伙发现适配方案](../../../e-means与PLSCAN团伙发现适配方案-2026-12-13.md)。

## 方法与核读范围

| 来源 | 本轮读取内容 | 支持的事实与边界 |
|---|---|---|
| [e-means 论文](https://arxiv.org/abs/2611.09501) | 复用 [[来源-聚类算法近一年公开研究核查-2026]] 的方法与实验 | KMeans 优化效率；没有团伙发现验证 |
| [Faiss README 固定修订](https://github.com/facebookresearch/faiss/blob/2f25f0866f350703d185e7507d97ecb9ea37149e/contrib/e_means/README.md) | API、球面模式、采样、等容分配与 SSD 批次 | 最终指派、输入归一化、相似度/距离区别；批处理不是无限流更新 |
| [PLSCAN 论文](https://arxiv.org/abs/2512.16558) | 复用前轮第 6–13 页，复核第 11–12 页 | 高维空间树退化、尺度偏好、降维不确定性及稀疏图分量限制 |
| [PLSCAN sklearn 源码](https://github.com/jelmerbot/fast_plscan/blob/ff9a399a1f52190fe3dee3dd678772a34faf6104/src/fast_plscan/sklearn.py) | 参数校验、多尺度与指定尺度切分 | 最小簇大小不得小于 `min_samples`；多层可能为空或有并列峰 |
| [PLSCAN prediction 源码](https://github.com/jelmerbot/fast_plscan/blob/ff9a399a1f52190fe3dee3dd678772a34faf6104/src/fast_plscan/prediction.py) | `approximate_predict` 及强度计算说明 | 已有簇近似指派，不创建新簇；预计算模式不可用，多层目标需另处理 |
| [CopyCatch，WWW 2013](https://dl.acm.org/doi/10.1145/2488388.2488400) | 原论文 PDF 第 1–5 页 | 用户—目标时间协同；不同目标可有不同时间中心 |
| [SynchroTrap，CCS 2014](https://dl.acm.org/doi/10.1145/2660267.2660269) | 正式摘要 | 持续近时同步行为与相似聚类；未核读全文 |
| [FRAUDAR，KDD 2016](https://dl.acm.org/doi/10.1145/2939672.2939747) | 正式摘要 | 二部图密集块与正常外连伪装；未核读全文，不引用精确公式 |

## 核查纠正与适配边界

PLSCAN 已存在预测 API，不能再笼统写作“无法指派新样本”；准确边界是无法靠该 API 发现新团伙，且不自动指派到额外多层切分。

e-means 球面模式的 `assign` 输出相似度而非平方距离。训练采样留下的 `-1` 与 PLSCAN 密度噪声含义不同。等容分配改变自然大小，不宜默认作为团伙切分。

尚未找到二者直接验证团伙发现的可核验公开案例。重叠分桶、局部密度、关系降权、残余池、参数候选与上线条件为工程设计，未安装运行算法、未独立复现或校准业务阈值。

关联：[[基于行为表征的团伙候选发现与证据验证]]、[[来源-聚类算法近一年公开研究核查-2026]]、[[事件序列编码器的自监督联合预训练]]。
