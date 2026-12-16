# 来源：Leiden 与模块度分辨率限制核查

核查日期：2026-12-13。来源为公开原论文及官方文档，不是 `raw/` 摄入。

完整报告：[Leiden与Louvain的大社群倾向及分辨率限制核查](../../../Leiden与Louvain的大社群倾向及分辨率限制核查-2026-12-13.md)。

## 核查资料

| 来源 | 核读范围 | 支持与边界 |
|---|---|---|
| [Fortunato/Barthélemy，PNAS 2007](https://www.pnas.org/doi/10.1073/pnas.0605965104)／[原文](https://arxiv.org/html/physics/0607100v2) | 模块度、尺度与限制；正式发表元数据 | 全图规模可隐藏小模块；不是 Louvain 特有缺陷 |
| [Blondel 等，Louvain 2008](https://arxiv.org/abs/0803.0476) | 摘要及元数据 | 方法于 2008 年提出，晚于 PNAS 论文 |
| [Traag 等，Leiden 2019](https://www.nature.com/articles/s41598-019-41695-z) | 目标函数、弱连通、细化与保证 | 明确区分连通问题与模块度分辨率限制 |
| [Traag 等，CPM 2011](https://arxiv.org/html/1104.3083v2) | CPM、局部密度与无分辨率限制定义 | 固定局部参数的目标性质，不是永不合并或启发式全局最优保证 |
| [Lancichinetti/Fortunato，2011](https://arxiv.org/abs/1107.1155) | 正式元数据与摘要 | 异质大小反例中单一分辨率不能同时避免合并/拆分，未核读全部证明 |
| [leidenalg 参考](https://leidenalg.readthedocs.io/en/stable/reference.html) | 目标类、迭代、节点大小及保证 | 通用实现不保证 subpartition γ-density；两轮或一轮无改进不等于渐近保证 |
| [R igraph 官方文档](https://igraph.org/r/doc/cluster_leiden.html) | 目标、分辨率及节点权重缩放 | 独立核查 CPM/modularity 选择；接口依版本固定 |

## 证据与推导边界

合并增量及团块环条件采用统一无向边计数，是两个给定划分之间的解析比较，没有生成实验图或运行算法。公开定理需遵守目标、权重与迭代假设，不外推到任意负权、自定义约束或二部图。

团伙场景的构图检查、参数扫描与复核建议为工程归纳，未使用真实标签或验证业务收益。未修改原始资料、安装算法或提交推送 Git。

关联：[[Leiden社群发现与模块度分辨率限制]]、[[基于行为表征的团伙候选发现与证据验证]]、[[来源-e-means与PLSCAN团伙发现适配核查]]。
