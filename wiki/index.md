# Wiki 索引

**如何使用本索引**

- **Meta / 运维** — 本仓库与代理工作流如何组织（`CLAUDE.md`、摄入/查询/Lint）。**不是**来自 `raw/` 的主题知识。
- **领域知识** — 从 `raw/` 提炼的概念、实体、来源摘要与对比（论文、代码镜像等）。

流程说明见 [Wiki 运维](meta/wiki-operations.md) 与仓库根目录 [`CLAUDE.md`](../CLAUDE.md)。

---

## Meta / 运维（工作流与仓库结构）

- [meta/README.md](meta/README.md) — **为何首批页面不像「知识库正文」**；`meta/` 与领域目录的分工
- [meta/three-layer-architecture.md](meta/three-layer-architecture.md) — `raw/` / `wiki/` / `CLAUDE.md` 三层
- [meta/wiki-operations.md](meta/wiki-operations.md) — 摄入、查询、Lint
- [meta/repository-and-wiki-structure.md](meta/repository-and-wiki-structure.md) — 目录树与阅读顺序
- [meta/raw-sources-vs-wiki-layer.md](meta/raw-sources-vs-wiki-layer.md) — 原始层与 wiki 层
- [meta/this-wiki-repository.md](meta/this-wiki-repository.md) — 本仓库与 `raw/` 输入清单（元说明）
- [meta/schema-claude-md.md](meta/schema-claude-md.md) — 根目录 `CLAUDE.md` 摘要
- [meta/证据分级与引用规范.md](meta/%E8%AF%81%E6%8D%AE%E5%88%86%E7%BA%A7%E4%B8%8E%E5%BC%95%E7%94%A8%E8%A7%84%E8%8C%83.md) — `wiki/` 证据分层（E0-E4）与结论引用约束

## Meta / 模式说明（中文）

- [CLAUDE.zh.md](CLAUDE.zh.md) — 根目录 `CLAUDE.md` 的中文说明

---

## 领域知识 — 概念（Concepts）

- [任意场景图标的规范检测与几何可观测性](concepts/multimodal/任意场景图标的规范检测与几何可观测性.md) — 区分品牌识别与规范测量，说明独立几何、曲面拒判、VLM 后训练与分割域适配，附从零实施计划
- [Omni多模态理解与生成训练](concepts/multimodal/Omni多模态理解与生成训练.md) — 解释连续视觉/音频表示、回答损失反传、分阶段联合训练、音视频时间对齐与独立语音输出链路
- [SigLIP2视觉语言表征训练](concepts/multimodal/SigLIP2视觉语言表征训练.md) — 拆解 sigmoid 图文匹配、LocCa、EMA 自蒸馏及掩码特征预测，区分标准、NaFlex 和小模型 ACID 精修
- [从生成模型到决策模型的训练路线](concepts/reasoning-training/从生成模型到决策模型的训练路线.md) — 区分有界判断与多步策略，整理动作契约、可执行轨迹、SFT、偏好/RL、信用分配与真实任务验收
- [Leiden社群发现与模块度分辨率限制](concepts/graph/Leiden社群发现与模块度分辨率限制.md) — 区分连通保证与小社群合并，推导模块度/CPM 条件，纠正 2007 PNAS 与 2008 Louvain 的年代，连接团伙尺度验收
- [基于行为表征的团伙候选发现与证据验证](concepts/applications/基于行为表征的团伙候选发现与证据验证.md) — 细化 e-means 路由、PLSCAN 多尺度及组合方案，保护小团、跨桶与残余召回，用关系和时间证据验证
- [聚类算法的近期进展与突破判断](concepts/applications/聚类算法的近期进展与突破判断.md) — 核查最近一年密度、质心与多分辨率聚类进展，区分规模加速、自动选参与通用突破，连接行为表征验收
- [工业图学习的子图序列化与训练推理管线](concepts/graph/工业图学习的子图序列化与训练推理管线.md) — 区分采样、序列化、压缩与文本编码，细化 Google 的 schema/服务导出与蚂蚁的解码组批，整理 Hive 到 GAT 的输入契约和推理路线
- [小模型视觉召回后训练与部署联调](concepts/multimodal/小模型视觉召回后训练与部署联调.md) — 统一教师与学生输入契约，分开验收微调、量化和取消生成，检查运行时混杂与实验口径，并按内容级召回评估完整链路成本
- [Qwen3-VL风控继续预训练数据与操作指南](concepts/applications/Qwen3-VL风控继续预训练数据与操作指南.md) — 从文档选材、五字段缺失与范围审计、同源划分到纯文本LoRA继续预训练，附样例包、获授权公开的首批语料与验证覆盖边界
- [Qwen3-VL风控知识继续预训练与任务适配](concepts/applications/Qwen3-VL风控知识继续预训练与任务适配.md) — 区分领域知识、证据判案与动态规则，说明语言主干适配、能力保留和CPT/SFT对照评估
- [大模型预训练从零开始](concepts/reasoning-training/大模型预训练从零开始.md) — 串起分词、随机初始化、下一词元预测、数据工程、算力规划与评估，附单GPU教学路径与实现检查
- [中国组织中的资源分配与人际运作机制](concepts/social/中国组织中的资源分配与人际运作机制.md) — 从单位组织研究整理资源、依赖、分配与关系机制，附正版阅读渠道、证据边界与行动观察表
- [资源依赖与组织权力](concepts/social/资源依赖与组织权力.md) — 区分资源控制、名义职位、依赖与外部替代，防止把权力解释成固定个人属性
- [多平台CLI的分层封装与草稿发布生命周期](concepts/agent/多平台CLI的分层封装与草稿发布生命周期.md) — 多平台客户端分层、代码与调度草稿、依赖增量修改的并发边界，以及提交发布状态的区分（泛化分析）
- [CLI开发检查清单](concepts/agent/CLI开发检查清单.md) — 从接口契约到安装制品验收的执行步骤、专项测试与通过标准，可复制到实际开发项目填写
- [concepts/agent-ai-and-multimodal-agents.md](concepts/agent/agent-ai-and-multimodal-agents.md) — Agent AI / 多模态智能体（MAA）（来自 arXiv 2401.03568 综述摄入）
- [concepts/推理评测污染与捷径风险.md](concepts/reasoning-training/%E6%8E%A8%E7%90%86%E8%AF%84%E6%B5%8B%E6%B1%A1%E6%9F%93%E4%B8%8E%E6%8D%B7%E5%BE%84%E9%A3%8E%E9%99%A9.md) — 区分 benchmark contamination 与 reasoning shortcuts 的评估风险框架
- [concepts/LLM推理结构与自纠错框架.md](concepts/reasoning-training/LLM%E6%8E%A8%E7%90%86%E7%BB%93%E6%9E%84%E4%B8%8E%E8%87%AA%E7%BA%A0%E9%94%99%E6%A1%86%E6%9E%B6.md) — 从搜索、辩论、回滚、代码执行到案例推理的结构化纠错图谱
- [concepts/自回归掩码、解码与生成评测.md](concepts/reasoning-training/%E8%87%AA%E5%9B%9E%E5%BD%92%E6%8E%A9%E7%A0%81%E3%80%81%E8%A7%A3%E7%A0%81%E4%B8%8E%E7%94%9F%E6%88%90%E8%AF%84%E6%B5%8B.md) — 区分因果掩码、贪婪/采样/搜索解码与 pass@1 的结构、推理与评测层次
- [concepts/表格数据深度学习.md](concepts/applications/%E8%A1%A8%E6%A0%BC%E6%95%B0%E6%8D%AE%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0.md) — 表格数据深度学习的问题空间、代表模型与边界
- [concepts/风控表格数据编码器的自监督学习目标设计.md](concepts/applications/%E9%A3%8E%E6%8E%A7%E8%A1%A8%E6%A0%BC%E6%95%B0%E6%8D%AE%E7%BC%96%E7%A0%81%E5%99%A8%E7%9A%84%E8%87%AA%E7%9B%91%E7%9D%A3%E5%AD%A6%E4%B9%A0%E7%9B%AE%E6%A0%87%E8%AE%BE%E8%AE%A1.md) — 按遮蔽重建、扰动识别、行级对比、自生成任务和跨表迁移组织风控表格预训练目标与门禁
- [concepts/风控表征学习中的生成机制、风险定义与表征分工.md](concepts/applications/%E9%A3%8E%E6%8E%A7%E8%A1%A8%E5%BE%81%E5%AD%A6%E4%B9%A0%E4%B8%AD%E7%9A%84%E7%94%9F%E6%88%90%E6%9C%BA%E5%88%B6%E3%80%81%E9%A3%8E%E9%99%A9%E5%AE%9A%E4%B9%89%E4%B8%8E%E8%A1%A8%E5%BE%81%E5%88%86%E5%B7%A5.md) — 拆分生成机制、风险定义与表征三层，区分纯自监督、领域引导和弱监督，并统一序列与统计视图的验收边界
- [concepts/压缩表征的事实保真与关系可读性.md](concepts/applications/压缩表征的事实保真与关系可读性.md) — 区分掩码推断、完整输入事实保真与关系读取，并用双层探针定位骨干和压缩接口的信息损失
- [concepts/TabLLM.md](concepts/applications/TabLLM.md) — TabLLM 方法要点、适用场景与风险
- [concepts/Agent框架选型与工程维度.md](concepts/agent/Agent%E6%A1%86%E6%9E%B6%E9%80%89%E5%9E%8B%E4%B8%8E%E5%B7%A5%E7%A8%8B%E7%BB%B4%E5%BA%A6.md) — Agent 框架选型中的分层能力与工程治理维度
- [多Agent协作的真实需求与交付成本](concepts/agent/多Agent协作的真实需求与交付成本.md) — 回答协作是否为伪需求，明确五类用户痛点、共同设计和反馈频次的证据边界
- [concepts/多Agent系统研究趋势与工程映射.md](concepts/agent/%E5%A4%9AAgent%E7%B3%BB%E7%BB%9F%E7%A0%94%E7%A9%B6%E8%B6%8B%E5%8A%BF%E4%B8%8E%E5%B7%A5%E7%A8%8B%E6%98%A0%E5%B0%84.md) — 连接多Agent论文趋势与工程落地能力的映射框架
- [concepts/Agent任务分流：工作流与智能体边界.md](concepts/agent/Agent%E4%BB%BB%E5%8A%A1%E5%88%86%E6%B5%81%EF%BC%9A%E5%B7%A5%E4%BD%9C%E6%B5%81%E4%B8%8E%E6%99%BA%E8%83%BD%E4%BD%93%E8%BE%B9%E7%95%8C.md) — 用复杂度/价值/可执行性/错误成本四问划分 workflow 与 agent 的适用边界
- [concepts/Stable-Diffusion微调技术矩阵.md](concepts/multimodal/Stable-Diffusion%E5%BE%AE%E8%B0%83%E6%8A%80%E6%9C%AF%E7%9F%A9%E9%98%B5.md) — SD 微调方法全景对比（LoRA/DreamBooth/ControlNet/IP-Adapter 等）与选型决策
- [concepts/可信图神经网络.md](concepts/graph/%E5%8F%AF%E4%BF%A1%E5%9B%BE%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C.md) — 从图学习视角整理鲁棒性/可解释性/隐私/公平/问责/环境福祉六维治理框架
- [concepts/Agent记忆系统与自我演进.md](concepts/agent/Agent%E8%AE%B0%E5%BF%86%E7%B3%BB%E7%BB%9F%E4%B8%8E%E8%87%AA%E6%88%91%E6%BC%94%E8%BF%9B.md) — Foundation Agent Memory 三维分类法（基底/认知机制/主体），记忆从被动存储到可学习策略的自我演进
- [concepts/Agent本体论.md](concepts/agent/Agent%E6%9C%AC%E4%BD%93%E8%AE%BA.md) — 从主体、心智、能力、行动、记忆、交互到授权溯源的 Agent 分层概念模型
- [concepts/Agent对抗安全：从briccli攻击面出发的调研与启动方案.md](concepts/agent/Agent%E5%AF%B9%E6%8A%97%E5%AE%89%E5%85%A8%EF%BC%9A%E4%BB%8Ebriccli%E6%94%BB%E5%87%BB%E9%9D%A2%E5%87%BA%E5%8F%91%E7%9A%84%E8%B0%83%E7%A0%94%E4%B8%8E%E5%90%AF%E5%8A%A8%E6%96%B9%E6%A1%88.md) — 从 briccli 不可信返回值、工具滥用、数据外泄、记忆与技能投毒出发的防御性研究方案
- [concepts/Jev决策模型与Agent架构.md](concepts/agent/Jev%E5%86%B3%E7%AD%96%E6%A8%A1%E5%9E%8B%E4%B8%8EAgent%E6%9E%B6%E6%9E%84.md) — Jev 在模型路由、工具门控、结果验证和高频评测中的决策模型定位
- [concepts/ByteTech-2026年9月Agent工程实践聚类.md](concepts/agent/ByteTech-2026%E5%B9%B49%E6%9C%88Agent%E5%B7%A5%E7%A8%8B%E5%AE%9E%E8%B7%B5%E8%81%9A%E7%B1%BB.md) — 将 ByteTech 9 月榜单聚为决策模型、Harness、自演化、领域知识闭环和 AI Coding 四条工程主线
- [concepts/时间序列LLM智能体分类法.md](concepts/applications/%E6%97%B6%E9%97%B4%E5%BA%8FLLM%E6%99%BA%E8%83%BD%E4%BD%93%E5%88%86%E7%B1%BB%E6%B3%95.md) — 时序 Agent 问题驱动四分类 + 架构/工具/记忆三维度（异常检测子域方法谱）
- [concepts/多模态嵌入与检索基座.md](concepts/multimodal/%E5%A4%9A%E6%A8%A1%E6%80%81%E5%B5%8C%E5%85%A5%E4%B8%8E%E6%A3%80%E7%B4%A2%E5%9F%BA%E5%BA%A7.md) — CLIP→MLLM 隐藏状态→通用多模态嵌入模型族演进与 WeMM 两阶段训练范式
- [concepts/知识图谱驱动的深度研究Agent.md](concepts/agent/%E7%9F%A5%E8%AF%86%E5%9B%BE%E8%B0%B1%E9%A9%B1%E5%8A%A8%E7%9A%84%E6%B7%B1%E5%BA%A6%E7%A0%94%E7%A9%B6Agent.md) — 以证据图谱、统一 KG 工具层与可执行分析环境组织 deep research 的 Agent 形态
- [concepts/多模态模型视觉头与风控部署边界.md](concepts/multimodal/%E5%A4%9A%E6%A8%A1%E6%80%81%E6%A8%A1%E5%9E%8B%E8%A7%86%E8%A7%89%E5%A4%B4%E4%B8%8E%E9%A3%8E%E6%8E%A7%E9%83%A8%E7%BD%B2%E8%BE%B9%E7%95%8C.md) — 把视觉头能力、整模型表现与风控系统 KPI 三层拆开，明确 VLM 在风控中的语义证据层定位
- [concepts/长多模态上下文的证据约束意图分类.md](concepts/multimodal/%E9%95%BF%E5%A4%9A%E6%A8%A1%E6%80%81%E4%B8%8A%E4%B8%8B%E6%96%87%E7%9A%84%E8%AF%81%E6%8D%AE%E7%BA%A6%E6%9D%9F%E6%84%8F%E5%9B%BE%E5%88%86%E7%B1%BB.md) — 用无泄漏输入、人机标注、证据链蒸馏和 GRPO 过程奖励处理细粒度意图分类
- [concepts/参数高效微调与对齐训练.md](concepts/reasoning-training/%E5%8F%82%E6%95%B0%E9%AB%98%E6%95%88%E5%BE%AE%E8%B0%83%E4%B8%8E%E5%AF%B9%E9%BD%90%E8%AE%AD%E7%BB%83.md) — 把 LoRA/QLoRA、DPO、GRPO 放回同一训练栈，区分“参数怎么省”与“行为怎么对齐”
- [concepts/Softmax与交叉熵的浮点数值稳定性.md](concepts/reasoning-training/Softmax与交叉熵的浮点数值稳定性.md) — 解释 Softmax Collapse 与 Cancellation，整理零和诊断、稳定公式、验收门禁和框架状态
- [concepts/GRU单条与Batch推理的cuDNN-TF32一致性.md](concepts/reasoning-training/GRU%E5%8D%95%E6%9D%A1%E4%B8%8EBatch%E6%8E%A8%E7%90%86%E7%9A%84cuDNN-TF32%E4%B8%80%E8%87%B4%E6%80%A7.md) — 以逐层定位和精度开关对照解释 GRU 跨 batch shape 数值偏差，并给出验收矩阵
- [concepts/递归自我改进与Harness自演化.md](concepts/agent/%E9%80%92%E5%BD%92%E8%87%AA%E6%88%91%E6%94%B9%E8%BF%9B%E4%B8%8EHarness%E8%87%AA%E6%BC%94%E5%8C%96.md) — 将模糊目标、Harness、经验整合和独立验证拆成 RSI 四环，明确当前证据的迁移边界
- [concepts/LLM推荐系统的分层改造与评估.md](concepts/applications/LLM%E6%8E%A8%E8%8D%90%E7%B3%BB%E7%BB%9F%E7%9A%84%E5%88%86%E5%B1%82%E6%94%B9%E9%80%A0%E4%B8%8E%E8%AF%84%E4%BC%B0.md) — 按语义增强、受约束生成与 Agent 编排组织 LLM4Rec，并给出四层验收口径
- [concepts/风控模型训练部署与监控生命周期.md](concepts/applications/%E9%A3%8E%E6%8E%A7%E6%A8%A1%E5%9E%8B%E8%AE%AD%E7%BB%83%E9%83%A8%E7%BD%B2%E4%B8%8E%E7%9B%91%E6%8E%A7%E7%94%9F%E5%91%BD%E5%91%A8%E6%9C%9F.md) — 从统一特征执行、训练注册、安全部署门禁到绝对/相对变化告警的工程控制面
- [concepts/BERT4Rec数据处理与输入张量.md](concepts/applications/BERT4Rec%E6%95%B0%E6%8D%AE%E5%A4%84%E7%90%86%E4%B8%8E%E8%BE%93%E5%85%A5%E5%BC%A0%E9%87%8F.md) — 从交互记录到 Cloze 样本，统一说明 TensorFlow 稀疏标签、PyTorch 密集标签和末尾 `[MASK]` 推理格式
- [concepts/事件序列编码器的自监督联合预训练.md](concepts/applications/%E4%BA%8B%E4%BB%B6%E5%BA%8F%E5%88%97%E7%BC%96%E7%A0%81%E5%99%A8%E7%9A%84%E8%87%AA%E7%9B%91%E7%9D%A3%E8%81%94%E5%90%88%E9%A2%84%E8%AE%AD%E7%BB%83.md) — 以对比学习和掩码恢复联合训练事件序列表示，并用时间外探针、几何诊断和漂移检查选择检查点
- [concepts/风控行为序列表征的自监督学习目标设计.md](concepts/applications/%E9%A3%8E%E6%8E%A7%E8%A1%8C%E4%B8%BA%E5%BA%8F%E5%88%97%E8%A1%A8%E5%BE%81%E7%9A%84%E8%87%AA%E7%9B%91%E7%9D%A3%E5%AD%A6%E4%B9%A0%E7%9B%AE%E6%A0%87%E8%AE%BE%E8%AE%A1.md) — 按在线因果、离线复用和连续时间场景组织掩码恢复、下一事件与时间预测、序列对比及其组合门禁
- [concepts/LLM用户表征基础模型与场景适配.md](concepts/applications/LLM%E7%94%A8%E6%88%B7%E8%A1%A8%E5%BE%81%E5%9F%BA%E7%A1%80%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%9C%BA%E6%99%AF%E9%80%82%E9%85%8D.md) — 汇总未来对齐、量化长历史、条件化表示与掩码适配，并明确其在推荐等系统中的表征层边界
- [concepts/多模态结构保真与统一对齐.md](concepts/multimodal/%E5%A4%9A%E6%A8%A1%E6%80%81%E7%BB%93%E6%9E%84%E4%BF%9D%E7%9C%9F%E4%B8%8E%E7%BB%9F%E4%B8%80%E5%AF%B9%E9%BD%90.md) — 区分共享接口与原始表示统一，按数值、时间、空间与拓扑结构组织边—环—整体评测
- [concepts/多模态大模型跨模态投影与连接器.md](concepts/multimodal/%E5%A4%9A%E6%A8%A1%E6%80%81%E5%A4%A7%E6%A8%A1%E5%9E%8B%E8%B7%A8%E6%A8%A1%E6%80%81%E6%8A%95%E5%BD%B1%E4%B8%8E%E8%BF%9E%E6%8E%A5%E5%99%A8.md) — 区分维度接口、token 压缩、信息选择和语义对齐，整理独立 connector 的正反证据与选型门禁
- [concepts/万物皆可Tokenization：统一接口、离散化与连续建模.md](concepts/multimodal/%E4%B8%87%E7%89%A9%E7%9A%86%E5%8F%AFTokenization%EF%BC%9A%E7%BB%9F%E4%B8%80%E6%8E%A5%E5%8F%A3%E3%80%81%E7%A6%BB%E6%95%A3%E5%8C%96%E4%B8%8E%E8%BF%9E%E7%BB%AD%E5%BB%BA%E6%A8%A1.md) — 区分固定分块、连续 latent、离散量化码、Semantic ID 与动作/结构输出词表，汇总最近一年正反论点、代表工作和连续建模反例
- [concepts/Transformer效率演进.md](concepts/multimodal/Transformer%E6%95%88%E7%8E%87%E6%BC%94%E8%BF%9B.md) — 一条 2017–2026 主线：从全量自注意力到"块级稀疏/线性定长状态/KV 压缩"的组合式改造，按 Transformer 环节归 13 项技术
- [concepts/Qwen异构特征接入与事件序列建模.md](concepts/applications/Qwen%E5%BC%82%E6%9E%84%E7%89%B9%E5%BE%81%E6%8E%A5%E5%85%A5%E4%B8%8E%E4%BA%8B%E4%BB%B6%E5%BA%8F%E5%88%97%E5%BB%BA%E6%A8%A1.md) — 以无泄漏契约、强基线与分阶段门禁组织事件、统计特征接入 Qwen 的路线
- [concepts/LLM表征与对齐总统简报-2026.md](concepts/applications/LLM%E8%A1%A8%E5%BE%81%E4%B8%8E%E5%AF%B9%E9%BD%90%E6%80%BB%E7%BB%9F%E7%AE%80%E6%8A%A5-2026.md) — 以表征—对齐—行动分层和安全门禁组织的决策总览（含待核外部研究线索）
- [concepts/LLM统计特征编码的证据仲裁.md](concepts/applications/LLM%E7%BB%9F%E8%AE%A1%E7%89%B9%E5%BE%81%E7%BC%96%E7%A0%81%E7%9A%84%E8%AF%81%E6%8D%AE%E4%BB%B2%E8%A3%81.md) — 组织统计值、口径、时间、来源与缺失的可审计冲突状态，并以受控文本—数值—工具冲突预印本补强压力测试边界
- [concepts/状态—事件混合生成与M3.md](concepts/applications/%E7%8A%B6%E6%80%81%E2%80%94%E4%BA%8B%E4%BB%B6%E6%B7%B7%E5%90%88%E7%94%9F%E6%88%90%E4%B8%8EM3.md) — 拆分状态条件、事件候选生成与确定性回放，并以 M3 市场微观结构预印本作为领域特定实例

## 领域知识 — 实体（Entities）

- [entities/langgraph.md](entities/langgraph.md) — LangGraph 框架
- [entities/gstack.md](entities/gstack.md) — GStack（Claude Code 技能栈）
- [entities/GSM1k.md](entities/GSM1k.md) — 小学算术污染检测对照基准
- [entities/rsbench.md](entities/rsbench.md) — Neuro-Symbolic 推理捷径评测基准套件

## 领域知识 — 来源（Sources，对应 `raw/`）

- [来源-Leiden与模块度分辨率限制核查](sources/graph/来源-Leiden与模块度分辨率限制核查.md) — 核读 PNAS、Leiden、CPM 原论文与官方接口，区分分辨率、目标与优化保证；附[完整报告](../Leiden与Louvain的大社群倾向及分辨率限制核查-2026-12-13.md)
- [来源-e-means与PLSCAN团伙发现适配核查](sources/applications/来源-e-means与PLSCAN团伙发现适配核查.md) — 固定源码修订核查球面指派、多尺度与预测边界，结合 CopyCatch、SynchroTrap、FRAUDAR；附[适配报告](../e-means与PLSCAN团伙发现适配方案-2026-12-13.md)
- [来源-聚类算法近一年公开研究核查-2026](sources/applications/来源-聚类算法近一年公开研究核查-2026.md) — 核读 PLSCAN、LDBS-KDE、Lumbermark、e-means 等公开研究，保留日期、指标及复现边界；附[完整报告](../聚类算法近一年进展与突破核查-2026-12-13.md)，来源为外部公开资料
- [工业图学习数据管线公开实现核查](sources/graph/工业图学习数据管线公开实现核查.md) — 核查 Google TF-GNN、Meta RankGraph-2/HIR、Snap GiGL 与蚂蚁 AGL，附公开来源和[完整调研报告](../GAT工业训练与推理数据管线调研-2026-12-07.md)；本条来源为外部公开资料
- [论文主图设计视频与技能提炼](sources/agent/论文主图设计视频与技能提炼.md) — 核读参考图筛选、方法输入与编辑导出流程，形成可独立使用的论文主图技能，并区分视频演示与新增核对规则
- [圆桌研讨技能与外部评价核查](sources/agent/圆桌研讨技能与外部评价核查.md) — 区分第三方圆桌仓库、李继刚原始框架与官方技能版本，核实流程、外部反馈和模拟专家的证据边界
- [Orca与开源多Agent协作框架核查](sources/agent/Orca与开源多Agent协作框架核查.md) — 比较工作台与编排 SDK，保留许可和维护状态核查，列出 15 条公开反馈及证据边界
- [来源-预训练入门-GPT3与Chinchilla](sources/reasoning-training/来源-预训练入门-GPT3与Chinchilla.md) — 核读官方摘要，连接自回归规模化与固定计算预算下的模型、数据平衡，标明阅读边界
- [来源-中国的单位组织-修订版与公开原始研究](sources/social/来源-中国的单位组织-修订版与公开原始研究.md) — 核实版本、七章目录、完整阅读渠道与十一项公开来源的实际读取范围
- [sources/_index.md](sources/_index.md) — 来源总表
- [sources/paper-agent-ai-survey-2401-03568.md](sources/agent/paper-agent-ai-survey-2401-03568.md) — Agent AI 综述（`raw/articles/`）
- [sources/来源-文本与数值冲突下的LLM证据仲裁-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E6%96%87%E6%9C%AC%E4%B8%8E%E6%95%B0%E5%80%BC%E5%86%B2%E7%AA%81%E4%B8%8B%E7%9A%84LLM%E8%AF%81%E6%8D%AE%E4%BB%B2%E8%A3%81-2026.md) — arXiv 预印本（作者报告、未同行评审）：受控测量文本、数值、时效、可靠性与工具预测冲突下的模型仲裁偏好
- [sources/来源-M3市场微观结构状态事件生成模型-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-M3%E5%B8%82%E5%9C%BA%E5%BE%AE%E8%A7%82%E7%BB%93%E6%9E%84%E7%8A%B6%E6%80%81%E4%BA%8B%E4%BB%B6%E7%94%9F%E6%88%90%E6%A8%A1%E5%9E%8B-2026.md) — arXiv 预印本（作者报告、未同行评审）：以 LOB 状态前缀、离散订单事件和撮合回放生成市场微观结构轨迹
- [sources/来源-LLM在策略蒸馏综述-2026.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-LLM%E5%9C%A8%E7%AD%96%E7%95%A5%E8%92%B8%E9%A6%8F%E7%BB%BC%E8%BF%B0-2026.md) — 在策略蒸馏综述：用学生自身 rollout 的反馈缓解长程生成分布错配
- [sources/来源-A-Fix-for-Softmax-and-Cross-Entropy-2026.md](sources/reasoning-training/来源-A-Fix-for-Softmax-and-Cross-Entropy-2026.md) — 核验两个浮点数值 bug、JAX 修复公式、Gemini 协作声明与 PyTorch/JAX 合入状态
- [sources/来源-BERT4Rec原论文与参考实现-2019.md](sources/applications/来源-BERT4Rec原论文与参考实现-2019.md) — 核验 CIKM 论文、作者 TFRecord 字段及 RecBole/Transformers4Rec/Hugging Face 输入差异
- [sources/来源-序列编码器自监督联合训练内部实践-已脱敏-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E5%BA%8F%E5%88%97%E7%BC%96%E7%A0%81%E5%99%A8%E8%87%AA%E7%9B%91%E7%9D%A3%E8%81%94%E5%90%88%E8%AE%AD%E7%BB%83%E5%86%85%E9%83%A8%E5%AE%9E%E8%B7%B5-%E5%B7%B2%E8%84%B1%E6%95%8F-2026.md) — 内部技术材料脱敏摘要：联合训练目标、Transformer 序列编码、表示评估与跨时间漂移
- [sources/来源-序列编码器训练合同与骨干对照内部分析-已脱敏-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E5%BA%8F%E5%88%97%E7%BC%96%E7%A0%81%E5%99%A8%E8%AE%AD%E7%BB%83%E5%90%88%E5%90%8C%E4%B8%8E%E9%AA%A8%E5%B9%B2%E5%AF%B9%E7%85%A7%E5%86%85%E9%83%A8%E5%88%86%E6%9E%90-%E5%B7%B2%E8%84%B1%E6%95%8F-2026.md) — AI 辅助内部分析脱敏摘要：区分梯度 smoke 与正式目标，约束增强语义并规范 GRU/Transformer 公平对照
- [sources/来源-序列与统计编码器事实保真内部分析-已脱敏-2026.md](sources/applications/来源-序列与统计编码器事实保真内部分析-已脱敏-2026.md) — AI 辅助内部分析脱敏摘要：区分掩码推断、完整输入保真和关系读取，并用受控事实对照排除捷径
- [sources/来源-风控行为序列表征自监督目标公开文献调研-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E9%A3%8E%E6%8E%A7%E8%A1%8C%E4%B8%BA%E5%BA%8F%E5%88%97%E8%A1%A8%E5%BE%81%E8%87%AA%E7%9B%91%E7%9D%A3%E7%9B%AE%E6%A0%87%E5%85%AC%E5%BC%80%E6%96%87%E7%8C%AE%E8%B0%83%E7%A0%94-2026.md) — 汇总直接风控、金融交易、用户表征、推荐序列与连续时间事件流的自监督目标及迁移边界
- [sources/来源-风控表格编码器自监督目标公开文献调研-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E9%A3%8E%E6%8E%A7%E8%A1%A8%E6%A0%BC%E7%BC%96%E7%A0%81%E5%99%A8%E8%87%AA%E7%9B%91%E7%9D%A3%E7%9B%AE%E6%A0%87%E5%85%AC%E5%BC%80%E6%96%87%E7%8C%AE%E8%B0%83%E7%A0%94-2026.md) — 核验通用表格与直接信用风险证据，并保留树模型、异常检测和缺失值研究的反证
- [sources/来源-长多模态意图分类内部实践-已脱敏-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E9%95%BF%E5%A4%9A%E6%A8%A1%E6%80%81%E6%84%8F%E5%9B%BE%E5%88%86%E7%B1%BB%E5%86%85%E9%83%A8%E5%AE%9E%E8%B7%B5-%E5%B7%B2%E8%84%B1%E6%95%8F-2026.md) — 脱敏提炼输入治理、多模型标注、证据链蒸馏与强化学习后训练方法
- [sources/来源-LUMOS多模态用户行为预测-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-LUMOS%E5%A4%9A%E6%A8%A1%E6%80%81%E7%94%A8%E6%88%B7%E8%A1%8C%E4%B8%BA%E9%A2%84%E6%B5%8B-2026.md) — 每日行为、事件上下文和静态属性的多模态时间 token 与未来条件解码
- [sources/来源-MultiModalPFN多模态表格学习-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-MultiModalPFN%E5%A4%9A%E6%A8%A1%E6%80%81%E8%A1%A8%E6%A0%BC%E5%AD%A6%E4%B9%A0-2026.md) — 用 MGM/CAP 将图像与文本表示转成 TabPFN 可消费的 token
- [sources/来源-MP4SR多模态序列推荐-2023.md](sources/applications/%E6%9D%A5%E6%BA%90-MP4SR%E5%A4%9A%E6%A8%A1%E6%80%81%E5%BA%8F%E5%88%97%E6%8E%A8%E8%8D%90-2023.md) — 以图文语义统一、序列 mixup 和对比预训练建模多模态行为序列
- [sources/来源-TableGPT2表格数据多模态接入-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-TableGPT2%E8%A1%A8%E6%A0%BC%E6%95%B0%E6%8D%AE%E5%A4%9A%E6%A8%A1%E6%80%81%E6%8E%A5%E5%85%A5-2026.md) — 核验行列双维表格编码器、Q-Former 风格适配器，以及当前仅公开 standalone decoder 的边界
- [sources/repo-claude-code-best-practice.md](sources/code/repo-claude-code-best-practice.md) — Claude Code 最佳实践仓库
- [sources/repo-langgraph.md](sources/code/repo-langgraph.md) — LangGraph 仓库
- [sources/repo-gstack.md](sources/code/repo-gstack.md) — GStack 仓库
- [sources/来源-Kimi-Agent-自主持续优化研究报告.md](sources/agent/%E6%9D%A5%E6%BA%90-Kimi-Agent-%E8%87%AA%E4%B8%BB%E6%8C%81%E7%BB%AD%E4%BC%98%E5%8C%96%E7%A0%94%E7%A9%B6%E6%8A%A5%E5%91%8A.md) — Kimi Agent 自主持续优化研究报告（`raw/transcripts/`）
- [sources/来源-表格数据Transformer模型综述与实践.md](sources/applications/%E6%9D%A5%E6%BA%90-%E8%A1%A8%E6%A0%BC%E6%95%B0%E6%8D%AETransformer%E6%A8%A1%E5%9E%8B%E7%BB%BC%E8%BF%B0%E4%B8%8E%E5%AE%9E%E8%B7%B5.md) — 表格数据 Transformer 模型综述与实践（`raw/transcripts/`）
- [sources/来源-搜索归档-Agent框架-2026-06-20.md](sources/agent/%E6%9D%A5%E6%BA%90-%E6%90%9C%E7%B4%A2%E5%BD%92%E6%A1%A3-Agent%E6%A1%86%E6%9E%B6-2026-06-20.md) — `raw/search/` 批次归档的 Agent 框架来源汇总与证据分层
- [sources/来源-搜索归档-Claude-Code-Minimal-Stack-2026-06-20.md](sources/agent/%E6%9D%A5%E6%BA%90-%E6%90%9C%E7%B4%A2%E5%BD%92%E6%A1%A3-Claude-Code-Minimal-Stack-2026-06-20.md) — Claude Code minimal stack 搜索归档的证据总结与使用边界
- [sources/来源-搜索归档-多Agent-arXiv-2026-06-20.md](sources/agent/%E6%9D%A5%E6%BA%90-%E6%90%9C%E7%B4%A2%E5%BD%92%E6%A1%A3-%E5%A4%9AAgent-arXiv-2026-06-20.md) — 多Agent arXiv 近期论文归档与趋势提要
- [sources/来源-搜索归档-流量风控skills-2026-06-20.md](sources/applications/%E6%9D%A5%E6%BA%90-%E6%90%9C%E7%B4%A2%E5%BD%92%E6%A1%A3-%E6%B5%81%E9%87%8F%E9%A3%8E%E6%8E%A7skills-2026-06-20.md) — 流量风控技能与 Agent 治理搜索归档的证据分层总结
- [sources/来源-搜索归档-Agent风控情报Watch-2026-06-21.md](sources/applications/%E6%9D%A5%E6%BA%90-%E6%90%9C%E7%B4%A2%E5%BD%92%E6%A1%A3-Agent%E9%A3%8E%E6%8E%A7%E6%83%85%E6%8A%A5Watch-2026-06-21.md) — Agent+风控定时情报批次的证据质量分层与平台偏移说明
- [sources/来源-搜索归档-Agent风控情报Watch-2026-06-27.md](sources/applications/%E6%9D%A5%E6%BA%90-%E6%90%9C%E7%B4%A2%E5%BD%92%E6%A1%A3-Agent%E9%A3%8E%E6%8E%A7%E6%83%85%E6%8A%A5Watch-2026-06-27.md) — 06-27 情报批次：行动链风险治理、Agent 双重角色、Berkeley/Microsoft/Oracle 治理框架与平台治理信号
- [sources/来源-构建Agent的四个问题-2026-06-21.md](sources/agent/%E6%9D%A5%E6%BA%90-%E6%9E%84%E5%BB%BAAgent%E7%9A%84%E5%9B%9B%E4%B8%AA%E9%97%AE%E9%A2%98-2026-06-21.md) — “复杂度/价值/可执行性/错误成本”四问框架的来源归档与边界说明
- [sources/来源-基于控制论的内容风控系统全流程方案-2026-06-21.md](sources/applications/%E6%9D%A5%E6%BA%90-%E5%9F%BA%E4%BA%8E%E6%8E%A7%E5%88%B6%E8%AE%BA%E7%9A%84%E5%86%85%E5%AE%B9%E9%A3%8E%E6%8E%A7%E7%B3%BB%E7%BB%9F%E5%85%A8%E6%B5%81%E7%A8%8B%E6%96%B9%E6%A1%88-2026-06-21.md) — 将内容风控建模为传感器-控制器-执行器-反馈回路的闭环方案
- [sources/来源-Qwen2.5与Qwen3微调深度调研-2026-06-21.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-Qwen2.5%E4%B8%8EQwen3%E5%BE%AE%E8%B0%83%E6%B7%B1%E5%BA%A6%E8%B0%83%E7%A0%94-2026-06-21.md) — Qwen2.5 到 Qwen3 微调范式演进与框架选型对照
- [sources/来源-AIAgent常见框架深度介绍-2026-06-21.md](sources/agent/%E6%9D%A5%E6%BA%90-AIAgent%E5%B8%B8%E8%A7%81%E6%A1%86%E6%9E%B6%E6%B7%B1%E5%BA%A6%E4%BB%8B%E7%BB%8D-2026-06-21.md) — Agent 框架全景综述与“确定性编排+局部自主”趋势判断
- [sources/来源-内容风控与机审算法面试题详解-2026-06-21.md](sources/applications/%E6%9D%A5%E6%BA%90-%E5%86%85%E5%AE%B9%E9%A3%8E%E6%8E%A7%E4%B8%8E%E6%9C%BA%E5%AE%A1%E7%AE%97%E6%B3%95%E9%9D%A2%E8%AF%95%E9%A2%98%E8%AF%A6%E8%A7%A3-2026-06-21.md) — 内容机审算法与系统设计题解的方法清单与边界说明
- [sources/来源-AIAgent面试题详解-2026-06-21.md](sources/agent/%E6%9D%A5%E6%BA%90-AIAgent%E9%9D%A2%E8%AF%95%E9%A2%98%E8%AF%A6%E8%A7%A3-2026-06-21.md) — Agent 面试高频问题的工程化知识框架（闭环执行、记忆分层、工具治理）
- [sources/来源-对抗样本生成与检测调研实验-2026-06-21.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E5%AF%B9%E6%8A%97%E6%A0%B7%E6%9C%AC%E7%94%9F%E6%88%90%E4%B8%8E%E6%A3%80%E6%B5%8B%E8%B0%83%E7%A0%94%E5%AE%9E%E9%AA%8C-2026-06-21.md) — VLM 对抗攻击家族与分层防御实验总结（含视觉编码瓶颈诊断）
- [sources/来源-Agent时代的K8S与AgentOS形态设想-2026-06-21.md](sources/agent/%E6%9D%A5%E6%BA%90-Agent%E6%97%B6%E4%BB%A3%E7%9A%84K8S%E4%B8%8EAgentOS%E5%BD%A2%E6%80%81%E8%AE%BE%E6%83%B3-2026-06-21.md) — 以 K8S 类比系统化解释 AgentOS 的运行时分层、调度与治理边界
- [sources/来源-AIAgent学习与智能诊断落地路线图-2026-06-21.md](sources/agent/%E6%9D%A5%E6%BA%90-AIAgent%E5%AD%A6%E4%B9%A0%E4%B8%8E%E6%99%BA%E8%83%BD%E8%AF%8A%E6%96%AD%E8%90%BD%E5%9C%B0%E8%B7%AF%E7%BA%BF%E5%9B%BE-2026-06-21.md) — 面向 SRE 智能诊断的 30 天学习与工程化落地路线（含评测与护栏）
- [sources/来源-论文调研与对抗检测方向笔记-2026-06-21.md](sources/applications/%E6%9D%A5%E6%BA%90-%E8%AE%BA%E6%96%87%E8%B0%83%E7%A0%94%E4%B8%8E%E5%AF%B9%E6%8A%97%E6%A3%80%E6%B5%8B%E6%96%B9%E5%90%91%E7%AC%94%E8%AE%B0-2026-06-21.md) — 小目标检测、时序聚合与对抗样本线索的阶段性研究笔记
- [sources/来源-经典Agent综述论文翻译第二批-2026-06-21.md](sources/batches/%E6%9D%A5%E6%BA%90-%E7%BB%8F%E5%85%B8Agent%E7%BB%BC%E8%BF%B0%E8%AE%BA%E6%96%87%E7%BF%BB%E8%AF%91%E7%AC%AC%E4%BA%8C%E6%89%B9-2026-06-21.md) — 第二批经典 Agent 综述导读（工具学习/增强模型/多智能体/规划/个人Agent）
- [sources/来源-LLM自主智能体综述-Renmin-2025.md](sources/agent/%E6%9D%A5%E6%BA%90-LLM%E8%87%AA%E4%B8%BB%E6%99%BA%E8%83%BD%E4%BD%93%E7%BB%BC%E8%BF%B0-Renmin-2025.md) — 人大高瓴 AI 学院综述：画像-记忆-规划-行动四模块统一框架

- [sources/来源-CoALA-语言代理认知架构-Princeton.md](sources/agent/%E6%9D%A5%E6%BA%90-CoALA-%E8%AF%AD%E8%A8%80%E4%BB%A3%E7%90%86%E8%AE%A4%E7%9F%A5%E6%9E%B6%E6%9E%84-Princeton.md) — 普林斯顿 CoALA：LLM 作为概率产生式系统的认知架构框架
- [sources/来源-AgentAI-多模态交互综述-Stanford-Microsoft.md](sources/agent/%E6%9D%A5%E6%BA%90-AgentAI-%E5%A4%9A%E6%A8%A1%E6%80%81%E4%BA%A4%E4%BA%92%E7%BB%BC%E8%BF%B0-Stanford-Microsoft.md) — Stanford/Microsoft：跨现实多模态 Agent AI 综述（完整翻译版）
- [sources/来源-GUI-Agent综述-LLM-Brained-2025.md](sources/agent/%E6%9D%A5%E6%BA%90-GUI-Agent%E7%BB%BC%E8%BF%B0-LLM-Brained-2025.md) — LLM-Brained GUI Agent 综述：从历史演进到构建菜谱（500+ 参考文献）
- [sources/来源-raw-transcripts增量批次-2026-06-21.md](sources/batches/%E6%9D%A5%E6%BA%90-raw-transcripts%E5%A2%9E%E9%87%8F%E6%89%B9%E6%AC%A1-2026-06-21.md) — 本轮 transcripts 增量来源编目与后续拆解导航（Agent/风控/微调）
- [sources/来源-小学算术基准污染检验-GSM1k-2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-%E5%B0%8F%E5%AD%A6%E7%AE%97%E6%9C%AF%E5%9F%BA%E5%87%86%E6%B1%A1%E6%9F%93%E6%A3%80%E9%AA%8C-GSM1k-2024.md) — GSM8k 对照新测集揭示部分模型评测污染风险
- [sources/来源-Neuro-Symbolic推理捷径基准-rsbench-2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-Neuro-Symbolic%E6%8E%A8%E7%90%86%E6%8D%B7%E5%BE%84%E5%9F%BA%E5%87%86-rsbench-2024.md) — 用 rsbench 评估“标签正确但概念错误”的推理捷径问题
- [sources/来源-DS-Agent-案例推理驱动自动化数据科学-ICML2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-DS-Agent-%E6%A1%88%E4%BE%8B%E6%8E%A8%E7%90%86%E9%A9%B1%E5%8A%A8%E8%87%AA%E5%8A%A8%E5%8C%96%E6%95%B0%E6%8D%AE%E7%A7%91%E5%AD%A6-ICML2024.md) — CBR 驱动的数据科学 Agent 闭环
- [sources/来源-多智能体辩论提升事实性与推理-ICML2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-%E5%A4%9A%E6%99%BA%E8%83%BD%E4%BD%93%E8%BE%A9%E8%AE%BA%E6%8F%90%E5%8D%87%E4%BA%8B%E5%AE%9E%E6%80%A7%E4%B8%8E%E6%8E%A8%E7%90%86-ICML2024.md) — 通过多轮辩论提升事实性与推理稳健性
- [sources/来源-LATS-统一推理行动规划-ICML2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-LATS-%E7%BB%9F%E4%B8%80%E6%8E%A8%E7%90%86%E8%A1%8C%E5%8A%A8%E8%A7%84%E5%88%92-ICML2024.md) — 统一 reasoning/acting/planning 的 MCTS Agent 框架
- [sources/来源-Chain-of-Code-代码模拟混合推理-ICML2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-Chain-of-Code-%E4%BB%A3%E7%A0%81%E6%A8%A1%E6%8B%9F%E6%B7%B7%E5%90%88%E6%8E%A8%E7%90%86-ICML2024.md) — 代码执行与 LM 模拟的混合推理范式
- [sources/来源-Thought-Rollback-自适应回滚推理-ICML2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-Thought-Rollback-%E8%87%AA%E9%80%82%E5%BA%94%E5%9B%9E%E6%BB%9A%E6%8E%A8%E7%90%86-ICML2024.md) — 回滚驱动的自适应推理路径修复
- [sources/来源-SELF-DISCOVER-自组装推理结构-NeurIPS2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-SELF-DISCOVER-%E8%87%AA%E7%BB%84%E8%A3%85%E6%8E%A8%E7%90%86%E7%BB%93%E6%9E%84-NeurIPS2024.md) — 任务级自动发现并执行推理结构
- [sources/来源-MR-Ben-元推理基准-System2-NeurIPS2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-MR-Ben-%E5%85%83%E6%8E%A8%E7%90%86%E5%9F%BA%E5%87%86-System2-NeurIPS2024.md) — 用错误定位/错因解释评估 LLM 的元推理能力
- [sources/来源-Buffer-of-Thoughts-思维模板缓冲-NeurIPS2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-Buffer-of-Thoughts-%E6%80%9D%E7%BB%B4%E6%A8%A1%E6%9D%BF%E7%BC%93%E5%86%B2-NeurIPS2024.md) — 通过可复用思维模板缓冲兼顾推理效果与成本
- [sources/来源-GLoRe-全局局部联合修正-ICML2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-GLoRe-%E5%85%A8%E5%B1%80%E5%B1%80%E9%83%A8%E8%81%94%E5%90%88%E4%BF%AE%E6%AD%A3-ICML2024.md) — 结合 ORM/SORM 的全局与局部修正协同框架
- [sources/来源-Reverse-Curriculum-RL-逆课程推理强化-ICML2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-Reverse-Curriculum-RL-%E9%80%86%E8%AF%BE%E7%A8%8B%E6%8E%A8%E7%90%86%E5%BC%BA%E5%8C%96-ICML2024.md) — 从中间状态回退的逆课程强化推理方法
- [sources/来源-AdaProp-自适应传播路径-KDD2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-AdaProp-%E8%87%AA%E9%80%82%E5%BA%94%E4%BC%A0%E6%92%AD%E8%B7%AF%E5%BE%84-KDD2024.md) — 查询相关的 KG 传播路径自适应采样
- [sources/来源-NRN-实体与数值联合推理-KDD2024.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-NRN-%E5%AE%9E%E4%BD%93%E4%B8%8E%E6%95%B0%E5%80%BC%E8%81%94%E5%90%88%E6%8E%A8%E7%90%86-KDD2024.md) — 将实体与数值分相位编码的复杂查询推理框架
- [sources/来源-可信图神经网络综述-2022.md](sources/applications/%E6%9D%A5%E6%BA%90-%E5%8F%AF%E4%BF%A1%E5%9B%BE%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C%E7%BB%BC%E8%BF%B0-2022.md) — 可信 GNN 六维框架导读：鲁棒性、可解释性、隐私、公平性、问责与环境福祉
- [sources/来源-Stable-Diffusion微调技术深度调研-2026-06-23.md](sources/multimodal/%E6%9D%A5%E6%BA%90-Stable-Diffusion%E5%BE%AE%E8%B0%83%E6%8A%80%E6%9C%AF%E6%B7%B1%E5%BA%A6%E8%B0%83%E7%A0%94-2026-06-23.md) — SD 微调技术全景调研（LoRA/DreamBooth/ControlNet/IP-Adapter 等 9 种方法 + 5 大框架对比）
- [sources/来源-Stable-Diffusion架构代表性工作与原理深度解析-2026-06-23.md](sources/multimodal/%E6%9D%A5%E6%BA%90-Stable-Diffusion%E6%9E%B6%E6%9E%84%E4%BB%A3%E8%A1%A8%E6%80%A7%E5%B7%A5%E4%BD%9C%E4%B8%8E%E5%8E%9F%E7%90%86%E6%B7%B1%E5%BA%A6%E8%A7%A3%E6%9E%90-2026-06-23.md) — SD 架构演进深度解析（LDM→SDXL→SD3/MMDiT→FLUX，含关键代码实现）
- [sources/来源-视频透明图层提取技术方案-2026-06-23.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E8%A7%86%E9%A2%91%E9%80%8F%E6%98%8E%E5%9B%BE%E5%B1%82%E6%8F%90%E5%8F%96%E6%8A%80%E6%9C%AF%E6%96%B9%E6%A1%88-2026-06-23.md) — 视频抠图/层分解完整技术方案（RVM/MODNet/MatAnyone + 生成式前沿）
- [sources/来源-对抗图像样本生成原理与实践-2026-06-23.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E5%AF%B9%E6%8A%97%E5%9B%BE%E5%83%8F%E6%A0%B7%E6%9C%AC%E7%94%9F%E6%88%90%E5%8E%9F%E7%90%86%E4%B8%8E%E5%AE%9E%E8%B7%B5-2026-06-23.md) — 对抗攻击实践（MPCAttack 92% ASR + 扩散净化防御 + 线上部署代码）
- [sources/来源-LLM智能体规划综述-USTC-Huawei-2026-06-23.md](sources/agent/%E6%9D%A5%E6%BA%90-LLM%E6%99%BA%E8%83%BD%E4%BD%93%E8%A7%84%E5%88%92%E7%BB%BC%E8%BF%B0-USTC-Huawei-2026-06-23.md) — USTC/华为：LLM 智能体规划五大方向（分解/选择/外部/反思/记忆）系统综述
- [sources/来源-个人LLM智能体综述-Tsinghua-AIR-2026-06-23.md](sources/agent/%E6%9D%A5%E6%BA%90-%E4%B8%AA%E4%BA%BALLM%E6%99%BA%E8%83%BD%E4%BD%93%E7%BB%BC%E8%BF%B0-Tsinghua-AIR-2026-06-23.md) — 清华AIR：个人LLM智能体体系结构、L1-L5智能等级与边-云协同专家共识
- [sources/来源-工具学习与基础模型综述-Tsinghua-2026-06-23.md](sources/agent/%E6%9D%A5%E6%BA%90-%E5%B7%A5%E5%85%B7%E5%AD%A6%E4%B9%A0%E4%B8%8E%E5%9F%BA%E7%A1%80%E6%A8%A1%E5%9E%8B%E7%BB%BC%E8%BF%B0-Tsinghua-2026-06-23.md) — 清华大学主导：基于基础模型的工具学习统一框架（控制器-工具-环境-感知器）及其认知起源、训练策略与安全挑战
- [sources/来源-增强语言模型综述-ALM-MetaAI-2026-06-23.md](sources/language/%E6%9D%A5%E6%BA%90-%E5%A2%9E%E5%BC%BA%E8%AF%AD%E8%A8%80%E6%A8%A1%E5%9E%8B%E7%BB%BC%E8%BF%B0-ALM-MetaAI-2026-06-23.md) — Meta AI（Yann LeCun 参与）：增强语言模型 ALM 综述，推理+工具双重增强打破纯统计语言建模范式
- [sources/来源-LLM多智能体综述-NotreDame-2026-06-23.md](sources/agent/%E6%9D%A5%E6%BA%90-LLM%E5%A4%9A%E6%99%BA%E8%83%BD%E4%BD%93%E7%BB%BC%E8%BF%B0-NotreDame-2026-06-23.md) — 圣母大学主导：LLM 多智能体系统四维度框架（接口/画像/通信/能力获取）与问题求解+世界模拟双模式全景
- [sources/agent/来源-Jev内部分享与工程实践-2026.md](sources/agent/%E6%9D%A5%E6%BA%90-Jev%E5%86%85%E9%83%A8%E5%88%86%E4%BA%AB%E4%B8%8E%E5%B7%A5%E7%A8%8B%E5%AE%9E%E8%B7%B5-2026.md) — ByteTech 两篇 Jev 内部文章、真实接口测试与公开资料的交叉证据
- [sources/agent/来源-ByteTech-2026年9月最佳AI与Agent内容.md](sources/agent/%E6%9D%A5%E6%BA%90-ByteTech-2026%E5%B9%B49%E6%9C%88%E6%9C%80%E4%BD%B3AI%E4%B8%8EAgent%E5%86%85%E5%AE%B9.md) — ByteTech 9 月榜单 10 篇文章和 4 场分享的逐项摘要、读取状态与统计边界
- [sources/来源-Agent记忆综述-2026.md](sources/agent/%E6%9D%A5%E6%BA%90-Agent%E8%AE%B0%E5%BF%86%E7%BB%BC%E8%BF%B0-2026.md) — Foundation Agent Memory 综述：基底/认知机制/主体三维分类法与自我演进开放挑战（`raw/articles/agent_memory/`）
- [sources/来源-视频审核与电商风控GUI-Agent批次-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E8%A7%86%E9%A2%91%E5%AE%A1%E6%A0%B8%E4%B8%8E%E7%94%B5%E5%95%86%E9%A3%8E%E6%8E%A7GUI-Agent%E6%89%B9%E6%AC%A1-2026.md) — UNIVID/IPS/VideoModerator 审核演进 + RISK/RiskWebWorld 电商风控 GUI Agent 框架与基准
- [sources/来源-时间序列LLM智能体综述-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E6%97%B6%E9%97%B4%E5%BA%8F%E5%88%97LLM%E6%99%BA%E8%83%BD%E4%BD%93%E7%BB%BC%E8%BF%B0-2026.md) — 时序 LLM Agent 综述四分类 + AD-Agent/ARGOS/CALM/SAGE/AgentFM 等子论文（`raw/articles/time_series_agent/`）
- [sources/来源-AD-Agent多Agent异常检测-2025.md](sources/agent/%E6%9D%A5%E6%BA%90-AD-Agent%E5%A4%9AAgent%E5%BC%82%E5%B8%B8%E6%A3%80%E6%B5%8B-2025.md) — 7 Agent + 短/长期记忆，自然语言→可执行 AD 流水线，集成 PyOD/PyGOD/TSLib，BSD-2 开源
- [sources/来源-ARGOS自主规则时序异常检测-2025.md](sources/applications/%E6%9D%A5%E6%BA%90-ARGOS%E8%87%AA%E4%B8%BB%E8%A7%84%E5%88%99%E6%97%B6%E5%BA%8F%E5%BC%82%E5%B8%B8%E6%A3%80%E6%B5%8B-2025.md) — LLM 训练期生成可解释可复现 Python 规则，三 Agent + 模型融合，KPI +9.5% F1
- [sources/来源-CALM流式异常检测LLM裁判-2025.md](sources/applications/%E6%9D%A5%E6%BA%90-CALM%E6%B5%81%E5%BC%8F%E5%BC%82%E5%B8%B8%E6%A3%80%E6%B5%8BLLM%E8%A3%81%E5%88%A4-2025.md) — Apache Beam + TimesFM，LLM-as-a-Judge 漂移检测 + 闭环持续微调
- [sources/来源-SAGE专家式多Agent时序诊断-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-SAGE%E4%B8%93%E5%AE%B6%E5%BC%8F%E5%A4%9AAgent%E6%97%B6%E5%BA%8F%E8%AF%8A%E6%96%AD-2026.md) — 5 阶段管线 + 4 族 9 类分析器 + 合成 ICL（k-medoids+DTW），LLM 打分 temperature=0
- [sources/来源-AgentFM-数据库故障管理Agent-2025.md](sources/agent/%E6%9D%A5%E6%BA%90-AgentFM-%E6%95%B0%E6%8D%AE%E5%BA%93%E6%95%85%E9%9A%9C%E7%AE%A1%E7%90%86Agent-2025.md) — 分布式数据库角色感知故障管理，meta-agent 编排 system/data/task 三类 agent，IoTDB preliminary 验证
- [sources/来源-IoT异常检测LLM-Agent-2025.md](sources/applications/%E6%9D%A5%E6%BA%90-IoT%E5%BC%82%E5%B8%B8%E6%A3%80%E6%B5%8BLLM-Agent-2025.md) — 关键 IoT 基础设施 LLM+XAI 混合异常检测，语义记忆缓冲 + SHAP/LIME 可解释，仿真 95.4% vs 82.1%
- [sources/来源-WeMM多模态嵌入技术报告-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-WeMM%E5%A4%9A%E6%A8%A1%E6%80%81%E5%B5%8C%E5%85%A5%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-2026.md) — WeChat 通用多模态嵌入模型族（2B/4B/9B）两阶段训练，登顶 MMEB-v2
- [来源-Omni与SigLIP2训练机制核查](sources/multimodal/来源-Omni与SigLIP2训练机制核查.md) — 核读 Qwen Omni/VL、SigLIP 2、LLaVA 原始报告及官方 checkpoint 文档，保留版本和变体边界
- [sources/来源-RQ-VAE-残差量化自回归图像生成-2022.md](sources/multimodal/%E6%9D%A5%E6%BA%90-RQ-VAE-%E6%AE%8B%E5%B7%AE%E9%87%8F%E5%8C%96%E8%87%AA%E5%9B%9E%E5%BD%92%E5%9B%BE%E5%83%8F%E7%94%9F%E6%88%90-2022.md) — RQ 把连续表征折叠成短离散码栈的自回归源头，作为物品/用户 Semantic ID 序列化的方法学来源
- [sources/来源-Transformer-Attention-Is-All-You-Need-2017.md](sources/multimodal/%E6%9D%A5%E6%BA%90-Transformer-Attention-Is-All-You-Need-2017.md) — Transformer 架构（2017），效率演进起点
- [sources/来源-Sparse-Gated-MoE-2017.md](sources/multimodal/%E6%9D%A5%E6%BA%90-Sparse-Gated-MoE-2017.md) — 稀疏门控 MoE（2017）：参数×E、算力×k，MoBA 的思想源头
- [sources/来源-Universal-Transformers-2018.md](sources/multimodal/%E6%9D%A5%E6%BA%90-Universal-Transformers-2018.md) — 权重共享循环 + ACT（2018）
- [sources/来源-Transformers-are-RNNs-线性注意力-2020.md](sources/multimodal/%E6%9D%A5%E6%BA%90-Transformers-are-RNNs-%E7%BA%BF%E6%80%A7%E6%B3%A8%E6%84%8F%E5%8A%9B-2020.md) — 线性注意力：transformers 是 RNN，O(n²)→O(n)
- [sources/来源-DeepSeek-V2-MLA-2024.md](sources/multimodal/%E6%9D%A5%E6%BA%90-DeepSeek-V2-MLA-2024.md) — MLA 低秩隐向量压缩 KV，KV−93.3%（2024）
- [sources/来源-NSA-原生稀疏注意力-2025.md](sources/multimodal/%E6%9D%A5%E6%BA%90-NSA-%E5%8E%9F%E7%94%9F%E7%A8%80%E7%96%8F%E6%B3%A8%E6%84%8F%E5%8A%9B-2025.md) — NSA：压缩+选择+滑窗三支稀疏（DeepSeek，2025.02）
- [sources/来源-MoBA-Mixture-of-Block-Attention-2025.md](sources/multimodal/%E6%9D%A5%E6%BA%90-MoBA-Mixture-of-Block-Attention-2025.md) — MoBA：MoE 路由思想搬进注意力（月之暗面，2025.02）
- [sources/来源-Kimi-Linear-KDA-2025.md](sources/multimodal/%E6%9D%A5%E6%BA%90-Kimi-Linear-KDA-2025.md) — KDA 定长状态 + 细门控，全面超全注意力（月之暗面，2025.10）
- [sources/来源-DeepSeek-V4-CSA-HCA-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-DeepSeek-V4-CSA-HCA-2026.md) — CSA 稀疏 + HCA 全量压缩 + 最近原 token，1M 上下文（DeepSeek，2026）
- [sources/来源-MiniMax-Sparse-Attention-MSA-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-MiniMax-Sparse-Attention-MSA-2026.md) — MSA：GQA + 每组 top-16 块，1M 上下文注意力 −28.4×（MiniMax，2026）
- [sources/来源-DeepEvidence-生物医学知识图谱深度研究-2026.md](sources/agent/%E6%9D%A5%E6%BA%90-DeepEvidence-%E7%94%9F%E7%89%A9%E5%8C%BB%E5%AD%A6%E7%9F%A5%E8%AF%86%E5%9B%BE%E8%B0%B1%E6%B7%B1%E5%BA%A6%E7%A0%94%E7%A9%B6-2026.md) — 生物医学 deep research 的 KG 驱动多 Agent 框架：BFRS/DFRS、证据图谱与统一 API 工具层
- [sources/来源-开源多模态模型ViT视觉头与风控落地选型报告-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E5%BC%80%E6%BA%90%E5%A4%9A%E6%A8%A1%E6%80%81%E6%A8%A1%E5%9E%8BViT%E8%A7%86%E8%A7%89%E5%A4%B4%E4%B8%8E%E9%A3%8E%E6%8E%A7%E8%90%BD%E5%9C%B0%E9%80%89%E5%9E%8B%E6%8A%A5%E5%91%8A-2026.md) — 开放 VLM 视觉路线、评测陷阱与风控部署边界：哪些场景适合试点，哪些不宜让 VLM 主裁决
- [sources/来源-LoRA低秩适配原理-2026.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-LoRA%E4%BD%8E%E7%A7%A9%E9%80%82%E9%85%8D%E5%8E%9F%E7%90%86-2026.md) — LoRA 最小原理骨架：冻结主干，只训练低秩增量 `A/B`，合并部署时几乎不增加推理时延
- [sources/来源-GRPO分组相对策略优化原理-2026.md](sources/reasoning-training/%E6%9D%A5%E6%BA%90-GRPO%E5%88%86%E7%BB%84%E7%9B%B8%E5%AF%B9%E7%AD%96%E7%95%A5%E4%BC%98%E5%8C%96%E5%8E%9F%E7%90%86-2026.md) — 去掉 value head、用组内相对奖励替代优势估计的推理/对齐训练方法说明
- [来源-生成模型到决策模型训练方法核查](sources/reasoning-training/来源-生成模型到决策模型训练方法核查.md) — 核查 Toolformer、DPO、DeepSeekMath 与 Agent Lightning，区分论文事实、训练建议和 Jev 未公开配方
- [sources/来源-递归自我改进与Harness自演化-2026.md](sources/agent/%E6%9D%A5%E6%BA%90-%E9%80%92%E5%BD%92%E8%87%AA%E6%88%91%E6%94%B9%E8%BF%9B%E4%B8%8EHarness%E8%87%AA%E6%BC%94%E5%8C%96-2026.md) — RSI、Harness 工程及 ASPIRE/HarnessDev/S3Gym 的批次综合，聚焦可迁移改进的证据边界
- [sources/来源-Dream-RSI-演化世界递归自我改进-2026.md](sources/agent/%E6%9D%A5%E6%BA%90-Dream-RSI-%E6%BC%94%E5%8C%96%E4%B8%96%E7%95%8C%E9%80%92%E5%BD%92%E8%87%AA%E6%88%91%E6%94%B9%E8%BF%9B-2026.md) — 把 discovery history 做成可回放世界，用离线"做梦"廉价评估/优化探索策略，闭合元层 RSI 循环
- [sources/来源-RSI综述-Preprints-2026.md](sources/agent/%E6%9D%A5%E6%BA%90-RSI%E7%BB%BC%E8%BF%B0-Preprints-2026.md) — RSI 独立综述（Preprints.org，未评审）：机制级统一框架、自动化设计 vs 修复优化、任务增益/保留/改进器增益三类主张的证据协议
- [sources/来源-FOUND可迁移可预测用户定向基础模型-2025.md](sources/applications/%E6%9D%A5%E6%BA%90-FOUND%E5%8F%AF%E8%BF%81%E7%A7%BB%E5%8F%AF%E9%A2%84%E6%B5%8B%E7%94%A8%E6%88%B7%E5%AE%9A%E5%90%91%E5%9F%BA%E7%A1%80%E6%A8%A1%E5%9E%8B-2025.md) — 以未来行为文本对齐历史多源画像的可迁移用户定向基座
- [sources/来源-FOUNDv2统一量化用户Tokenizer-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-FOUNDv2%E7%BB%9F%E4%B8%80%E9%87%8F%E5%8C%96%E7%94%A8%E6%88%B7Tokenizer-2026.md) — 以共享/源特定码本和多尺度预训练压缩多源用户历史
- [sources/来源-Query-as-Anchor场景自适应用户表征-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-Query-as-Anchor%E5%9C%BA%E6%99%AF%E8%87%AA%E9%80%82%E5%BA%94%E7%94%A8%E6%88%B7%E8%A1%A8%E5%BE%81-2026.md) — 以尾部 query 重锚定用户表示，并复用用户前缀 KV cache
- [sources/来源-用户行为致密律与自适应Token化-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E7%94%A8%E6%88%B7%E8%A1%8C%E4%B8%BA%E8%87%B4%E5%AF%86%E5%BE%8B%E4%B8%8E%E8%87%AA%E9%80%82%E5%BA%94Token%E5%8C%96-2026.md) — 解释原始行为规模墙、最小充分容量与自适应离散化
- [sources/来源-DecoderOnly用户表征注意力掩码-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-DecoderOnly%E7%94%A8%E6%88%B7%E8%A1%A8%E5%BE%81%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%8E%A9%E7%A0%81-2026.md) — 把 decoder-only 主干作为用户编码器时的掩码适配与 GG-SM
- [sources/来源-InstructUE指令感知用户嵌入-2025.md](sources/applications/%E6%9D%A5%E6%BA%90-InstructUE%E6%8C%87%E4%BB%A4%E6%84%9F%E7%9F%A5%E7%94%A8%E6%88%B7%E5%B5%8C%E5%85%A5-2025.md) — 以指令动态调制用户表示、结合 UserQA 与少样本指令调优
- [sources/来源-TokenMinds-预训练用户Token-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-TokenMinds-%E9%A2%84%E8%AE%AD%E7%BB%83%E7%94%A8%E6%88%B7Token-2026.md) — 用 LLM encoder-decoder + 共享 SID 词表产出离散用户 token 与稠密 embedding，跨长/短视频统一，YouTube 全量上线
- [sources/来源-五模态数据统一对齐技术调研-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E4%BA%94%E6%A8%A1%E6%80%81%E6%95%B0%E6%8D%AE%E7%BB%9F%E4%B8%80%E5%AF%B9%E9%BD%90%E6%8A%80%E6%9C%AF%E8%B0%83%E7%A0%94-2026.md) — 五模态系统以结构保真、原生编码和任务级接口为主的调研综合
- [sources/来源-RecFormer-P5-M6Rec推荐数据文本化-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-RecFormer-P5-M6Rec%E6%8E%A8%E8%8D%90%E6%95%B0%E6%8D%AE%E6%96%87%E6%9C%AC%E5%8C%96-2026.md) — 区分输入表示、任务接口与输出形态三种推荐“统一”
- [sources/来源-Qwen事件序列分类最小PoC-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-Qwen%E4%BA%8B%E4%BB%B6%E5%BA%8F%E5%88%97%E5%88%86%E7%B1%BB%E6%9C%80%E5%B0%8FPoC-2026.md) — 事件序列分类的无泄漏 PoC、强基线和停止条件
- [sources/来源-Qwen事件序列与统计特征融合方案-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-Qwen%E4%BA%8B%E4%BB%B6%E5%BA%8F%E5%88%97%E4%B8%8E%E7%BB%9F%E8%AE%A1%E7%89%B9%E5%BE%81%E8%9E%8D%E5%90%88%E6%96%B9%E6%A1%88-2026.md) — 从文本化、软 token 到深融合的 Qwen 异构输入工程门禁
- [sources/来源-Qwen3-VL统计特征编码器调研-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-Qwen3-VL%E7%BB%9F%E8%AE%A1%E7%89%B9%E5%BE%81%E7%BC%96%E7%A0%81%E5%99%A8%E8%B0%83%E7%A0%94-2026.md) — 核验 Qwen3-VL-4B 连续 embedding 接口，并整理 MLP、FT-Transformer 与 PLE-FT 查询压缩的证据边界
- [sources/来源-Qwen3-VL事件序列编码器调研-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-Qwen3-VL%E4%BA%8B%E4%BB%B6%E5%BA%8F%E5%88%97%E7%BC%96%E7%A0%81%E5%99%A8%E8%B0%83%E7%A0%94-2026.md) — 对比 GRU、时间感知 Transformer、TPP 与长序列架构，收敛短事件序列的最低成本实现
- [sources/来源-GRU单条与Batch推理一致性内部诊断-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-GRU%E5%8D%95%E6%9D%A1%E4%B8%8EBatch%E6%8E%A8%E7%90%86%E4%B8%80%E8%87%B4%E6%80%A7%E5%86%85%E9%83%A8%E8%AF%8A%E6%96%AD-2026.md) — 在限定 H20 软件栈中逐层定位 GRU 跨 batch shape 偏差，并以 cuDNN TF32 开关完成对照
- [sources/来源-LLM推荐向风控迁移机制与验证路径-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-LLM%E6%8E%A8%E8%8D%90%E5%90%91%E9%A3%8E%E6%8E%A7%E8%BF%81%E7%A7%BB%E6%9C%BA%E5%88%B6%E4%B8%8E%E9%AA%8C%E8%AF%81%E8%B7%AF%E5%BE%84-2026.md) — 推荐机制向风控的受控迁移：离线教师、在线校准和策略执行分离
- [sources/来源-风控模型安全部署与监控内部实践-已脱敏-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E9%A3%8E%E6%8E%A7%E6%A8%A1%E5%9E%8B%E5%AE%89%E5%85%A8%E9%83%A8%E7%BD%B2%E4%B8%8E%E7%9B%91%E6%8E%A7%E5%86%85%E9%83%A8%E5%AE%9E%E8%B7%B5-%E5%B7%B2%E8%84%B1%E6%95%8F-2026.md) — 脱敏提炼统一特征执行、训练注册、隔离加载、性能门禁和模型告警方法
- [sources/来源-多模态统一嵌入调研批次-2026.md](sources/applications/%E6%9D%A5%E6%BA%90-%E5%A4%9A%E6%A8%A1%E6%80%81%E7%BB%9F%E4%B8%80%E5%B5%8C%E5%85%A5%E8%B0%83%E7%A0%94%E6%89%B9%E6%AC%A1-2026.md) — 本轮多模态结构对齐、推荐文本化、Qwen 融合与风控迁移的专题导航
- [sources/来源-跨模态投影与连接器研究-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E8%B7%A8%E6%A8%A1%E6%80%81%E6%8A%95%E5%BD%B1%E4%B8%8E%E8%BF%9E%E6%8E%A5%E5%99%A8%E7%A0%94%E7%A9%B6-2026.md) — 汇总 LLaVA、BLIP-2、MM1、Honeybee、DeCo、TokenPacker、Cambrian-1、SOLO、Chameleon、Emu3 等一手证据
- [sources/来源-万物皆可Tokenization研究-2026.md](sources/multimodal/%E6%9D%A5%E6%BA%90-%E4%B8%87%E7%89%A9%E7%9A%86%E5%8F%AFTokenization%E7%A0%94%E7%A9%B6-2026.md) — 最近一年视觉、音频、动作、时序、推荐和图结构 Tokenization 的证据协议、核心来源矩阵与争议边界

## 领域知识 — 对比（Comparisons）

- [近期聚类算法的选型与证据对照-2026](comparisons/applications/近期聚类算法的选型与证据对照-2026.md) — 按大规模向量、未知簇数、指定簇数与流式场景选型，明确噪声覆盖、全流程成本和时间外评估合同
- [单位制机制在当代组织中的适用边界](comparisons/social/单位制机制在当代组织中的适用边界.md) — 比较历史单位制与当代组织的成立条件，保留类型、代际与制度变化的限制
- [comparisons/多模态行为序列与表格编码器对比-2026.md](comparisons/applications/%E5%A4%9A%E6%A8%A1%E6%80%81%E8%A1%8C%E4%B8%BA%E5%BA%8F%E5%88%97%E4%B8%8E%E8%A1%A8%E6%A0%BC%E7%BC%96%E7%A0%81%E5%99%A8%E5%AF%B9%E6%AF%94-2026.md) — 区分同时处理行为与统计特征、表格+图文、行为+物品内容三类公开模型及其编码器
- [comparisons/证据约束分类的正反证据与适用边界-2026.md](comparisons/multimodal/%E8%AF%81%E6%8D%AE%E7%BA%A6%E6%9D%9F%E5%88%86%E7%B1%BB%E7%9A%84%E6%AD%A3%E5%8F%8D%E8%AF%81%E6%8D%AE%E4%B8%8E%E9%80%82%E7%94%A8%E8%BE%B9%E7%95%8C-2026.md) — 区分证据监督的性能、审计、忠实性与成本收益，给出反事实门禁和 EviState 条件支持
- [comparisons/claude-code-curated-docs-vs-gstack.md](comparisons/agent/claude-code-curated-docs-vs-gstack.md) — 两套 Claude Code 资料/工作流对照
- [comparisons/表格建模路线对比-TabLLM-vs-树模型-vs-Transformer.md](comparisons/applications/%E8%A1%A8%E6%A0%BC%E5%BB%BA%E6%A8%A1%E8%B7%AF%E7%BA%BF%E5%AF%B9%E6%AF%94-TabLLM-vs-%E6%A0%91%E6%A8%A1%E5%9E%8B-vs-Transformer.md) — TabLLM、树模型与表格 Transformer 的能力/代价对照
- [comparisons/Qwen3-VL统计特征编码器选型-2026.md](comparisons/applications/Qwen3-VL%E7%BB%9F%E8%AE%A1%E7%89%B9%E5%BE%81%E7%BC%96%E7%A0%81%E5%99%A8%E9%80%89%E5%9E%8B-2026.md) — 最小方案先以字段级加法融合和两层 MLP 生成统计连续向量，再可选投影为单个 Qwen token
- [comparisons/Qwen3-VL事件序列编码器选型-2026.md](comparisons/applications/Qwen3-VL%E4%BA%8B%E4%BB%B6%E5%BA%8F%E5%88%97%E7%BC%96%E7%A0%81%E5%99%A8%E9%80%89%E5%9E%8B-2026.md) — 最小方案以描述/ID/时间融合和单层 GRU 生成序列连续向量，再可选投影为单个 Qwen token
- [统计特征与事件序列编码器算法示意图](../encoder-algorithm-diagrams/encoder-algorithm-diagrams.html) — HTML 并排展示两条编码链路、连续向量接口、可选单 token projector 与 Qwen3-VL 联合接入方式
- [comparisons/主流Agent框架对比-2026-06-20.md](comparisons/agent/%E4%B8%BB%E6%B5%81Agent%E6%A1%86%E6%9E%B6%E5%AF%B9%E6%AF%94-2026-06-20.md) — 基于 `raw/search/` 批次的主流 Agent 框架工程维度对照（含可打分占位表）
- [comparisons/多Agent论文方向对比-2026H1-arXiv.md](comparisons/agent/%E5%A4%9AAgent%E8%AE%BA%E6%96%87%E6%96%B9%E5%90%91%E5%AF%B9%E6%AF%94-2026H1-arXiv.md) — 2026H1 多Agent arXiv 论文方向分层与工程关联
- [comparisons/传统流量反作弊与Agent流量治理对比.md](comparisons/agent/%E4%BC%A0%E7%BB%9F%E6%B5%81%E9%87%8F%E5%8F%8D%E4%BD%9C%E5%BC%8A%E4%B8%8EAgent%E6%B5%81%E9%87%8F%E6%B2%BB%E7%90%86%E5%AF%B9%E6%AF%94.md) — 传统广告反作弊与 Agent 调用链治理的差异边界（含可打分占位表）
- [comparisons/工作流与Agent任务分流对比-2026-06-21.md](comparisons/agent/%E5%B7%A5%E4%BD%9C%E6%B5%81%E4%B8%8EAgent%E4%BB%BB%E5%8A%A1%E5%88%86%E6%B5%81%E5%AF%B9%E6%AF%94-2026-06-21.md) — 基于四问框架比较 workflow 与 agent 的适用条件与治理代价
- [comparisons/评测污染与推理捷径风险对照-2026-06-22.md](comparisons/reasoning-training/%E8%AF%84%E6%B5%8B%E6%B1%A1%E6%9F%93%E4%B8%8E%E6%8E%A8%E7%90%86%E6%8D%B7%E5%BE%84%E9%A3%8E%E9%99%A9%E5%AF%B9%E7%85%A7-2026-06-22.md) — 对照 benchmark contamination 与 reasoning shortcuts 的风险来源与治理手段
- [comparisons/推理框架六法对照-2026-06-22.md](comparisons/reasoning-training/%E6%8E%A8%E7%90%86%E6%A1%86%E6%9E%B6%E5%85%AD%E6%B3%95%E5%AF%B9%E7%85%A7-2026-06-22.md) — 对照十二类推理/修正/评测路径的结构、纠错信号与成本边界
- [comparisons/时序异常检测方法对照-2026-08-31.md](comparisons/applications/%E6%97%B6%E5%BA%8F%E5%BC%82%E5%B8%B8%E6%A3%80%E6%B5%8B%E6%96%B9%E6%B3%95%E5%AF%B9%E7%85%A7-2026-08-31.md) — ARGOS/CALM/SAGE/AD-Agent 在 LLM 介入程度、可解释性、可复现性、自主性、开源上的设计取舍与风控治理同构
- [comparisons/多模态嵌入基座对比-2026-08-31.md](comparisons/multimodal/%E5%A4%9A%E6%A8%A1%E6%80%81%E5%B5%8C%E5%85%A5%E5%9F%BA%E5%BA%A7%E5%AF%B9%E6%AF%94-2026-08-31.md) — WeMM vs CLIP/Gemini Embedding 的演进路线、规模-性能前沿与选型建议（证据层级不均，Gemini/CLIP 为 E3 外部参照）
- [comparisons/图像对抗防御链路对照-2026-09-02.md](comparisons/multimodal/%E5%9B%BE%E5%83%8F%E5%AF%B9%E6%8A%97%E9%98%B2%E5%BE%A1%E9%93%BE%E8%B7%AF%E5%AF%B9%E7%85%A7-2026-09-02.md) — 把 SMSP / SegFormer / 对抗检测触发器 / 重模型二审 / 最终裁决器放回真实审核链路，比较各自解决的失效与上线定位
- [comparisons/多Agent论文方向对比-2026H1-arXiv.md](comparisons/agent/%E5%A4%9AAgent%E8%AE%BA%E6%96%87%E6%96%B9%E5%90%91%E5%AF%B9%E6%AF%94-2026H1-arXiv.md) — 增补 DeepEvidence 作为“共享证据图谱记忆 + 统一 KG 工具层 + 代码沙箱”的垂域多 Agent 样本
- [comparisons/参数高效微调与对齐训练方法对照-2026-09-03.md](comparisons/reasoning-training/%E5%8F%82%E6%95%B0%E9%AB%98%E6%95%88%E5%BE%AE%E8%B0%83%E4%B8%8E%E5%AF%B9%E9%BD%90%E8%AE%AD%E7%BB%83%E6%96%B9%E6%B3%95%E5%AF%B9%E7%85%A7-2026-09-03.md) — 把 SFT、LoRA/QLoRA、DPO、GRPO 放回同一训练栈，比较各自解决的问题、成本与误用风险
- [comparisons/LLM推荐三种系统范式对比-2026-09-11.md](comparisons/applications/LLM%E6%8E%A8%E8%8D%90%E4%B8%89%E7%A7%8D%E7%B3%BB%E7%BB%9F%E8%8C%83%E5%BC%8F%E5%AF%B9%E6%AF%94-2026-09-11.md) — 对照特征增强、受约束生成式推荐与推荐智能体的职责、风险和上线门槛
- [comparisons/Transformer效率技术对照-2026.md](comparisons/multimodal/Transformer%E6%95%88%E7%8E%87%E6%8A%80%E6%9C%AF%E5%AF%B9%E7%85%A7-2026.md) — 一表对照 MoE/权重循环/线性注意力/MLA/MoBA/NSA/KDA/CSA-HCA/MSA 的环节、手段、量化收益与取舍
- [comparisons/异构数据接入大模型的四档方案对比-2026.md](comparisons/multimodal/%E5%BC%82%E6%9E%84%E6%95%B0%E6%8D%AE%E6%8E%A5%E5%85%A5%E5%A4%A7%E6%A8%A1%E5%9E%8B%E7%9A%84%E5%9B%9B%E6%A1%A3%E6%96%B9%E6%A1%88%E5%AF%B9%E6%AF%94-2026.md) — 对照文本化、软 token、独立编码器投影与端到端深融合的门禁和停止条件
- [comparisons/跨模态连接器实现方案对照-2026.md](comparisons/multimodal/%E8%B7%A8%E6%A8%A1%E6%80%81%E8%BF%9E%E6%8E%A5%E5%99%A8%E5%AE%9E%E7%8E%B0%E6%96%B9%E6%A1%88%E5%AF%B9%E7%85%A7-2026.md) — 对照 linear / MLP、空间压缩、查询压缩、多塔聚合、深层融合、统一 token 与工具外置路线
- [comparisons/Tokenization候选工作附录-2026.md](comparisons/multimodal/Tokenization%E5%80%99%E9%80%89%E5%B7%A5%E4%BD%9C%E9%99%84%E5%BD%95-2026.md) — 归档视觉、动作、时序、音频、推荐和连续生成候选，记录核验状态、未晋级原因与超窗前史
- [comparisons/AI-Safety项目组合-2026.md](comparisons/agent/AI-Safety%E9%A1%B9%E7%9B%AE%E7%BB%84%E5%90%88-2026.md) — 以 BRIC-SafeAct、MM-SafeRoute 和 EviGuard 组织 0—12 个月递进项目、验收指标与停止条件

## 领域知识 — 地图（Maps）

- [任意场景图标设计规范检测从零实施计划书](maps/任意场景图标设计规范检测从零实施计划书.md) — 完整调研与实施计划，含五类场景、大模型后训练、规则测量、数据、验收、预算和十二周排期
- [中国组织资源分配与人际运作研究地图](maps/中国组织资源分配与人际运作研究地图.md) — 连接机制、来源和适用边界，记录未读章节及下一轮核验问题
- [maps/README.md](maps/README.md) — 主题导航图放置说明（占位；可随摄入增加领域地图）
- [maps/研究主题导航.md](maps/%E7%A0%94%E7%A9%B6%E4%B8%BB%E9%A2%98%E5%AF%BC%E8%88%AA.md) — 现有主题关系总览（蒸馏/多语/协同/治理/表格）
- [maps/表格建模选型决策树.md](maps/%E8%A1%A8%E6%A0%BC%E5%BB%BA%E6%A8%A1%E9%80%89%E5%9E%8B%E5%86%B3%E7%AD%96%E6%A0%91.md) — 按样本量、预算与线上约束选择建模路线
- [maps/多Agent研究与工程落地地图.md](maps/%E5%A4%9AAgent%E7%A0%94%E7%A9%B6%E4%B8%8E%E5%B7%A5%E7%A8%8B%E8%90%BD%E5%9C%B0%E5%9C%B0%E5%9B%BE.md) — 连接多Agent论文趋势与框架工程实践的主题地图
- [maps/研究主题导航.md](maps/%E7%A0%94%E7%A9%B6%E4%B8%BB%E9%A2%98%E5%AF%BC%E8%88%AA.md) — 主题关系总览，已补入 Agent 记忆 / 时序 Agent / 多模态嵌入 / 视频审核与电商风控 GUI Agent 批次 / 知识图谱驱动 deep research，以及 PEFT-对齐训练分层节点
- [maps/AI-Safety长期研究与项目路线图.md](maps/AI-Safety%E9%95%BF%E6%9C%9F%E7%A0%94%E7%A9%B6%E4%B8%8E%E9%A1%B9%E7%9B%AE%E8%B7%AF%E7%BA%BF%E5%9B%BE.md) — 以可审计 Agentic AI Safety 为主轴，规划行动、感知和长期状态安全的一年、三年与五年目标

## 后训练与持续对抗学习报告

- [后训练选型与持续对抗：业务与技术经验总结](../post-training-adversarial-learning/2026-11-15_后训练选型与持续对抗_业务技术经验总结.md) — 六个平台的公开实践、技术选型与持续对抗闭环，保留来源核验限制。
- [离线交互学习报告](../post-training-adversarial-learning/post-training-adversarial-learning.html) — 完整研究、场景自测与个人证据卡；字体和脚本随目录保存。

## 运维

- [log.md](log.md) — 仅追加的操作时间线
