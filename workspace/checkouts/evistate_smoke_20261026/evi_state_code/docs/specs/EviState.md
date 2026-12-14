# EviState: Evidence\-Grounded Dynamic User State Learning for Traceable Risk Detection // 面向可追溯风险检测的证据锚定动态用户状态学习

*技术报告修订稿 · 2026 年 9 月*

# 摘要

风险检测不只是预测用户“有没有风险”。在一个确定的观察时点，系统只能使用当时已经可得的行为、统计、文本、图片和关系证据，还要说明用户是否符合对应政策，以及结论如何复核。已有用户 Token 化方法可以压缩多源行为，多模态检测和时序图模型也分别解决了跨模态融合与关系传播，但很少同时约束观察时点、证据引用、政策版本和独立复核。因此，离线分数再高，也未必能回答三个实际问题：模型当时看到了什么，依据哪条规则，删去某项证据后结论是否还成立。

EviState 以自然日为更新单位。当天新增的事件、文本和图片进入递归记忆；统计特征与关系快照作为当日观测，每天重新写入。五个固定语义槽共同组成用户状态。某天没有新增多模态数据时，系统沿用兼容版本的历史状态和现有证据，记录陈旧时长后继续判断；状态过期或证据不足时拒答。Detector 在指定政策版本下输出风险概率、证据引用和拒答分数，DecisionTrace 则记录状态变化、风险分变化及对应的 evidence\_id。训练使用连续 30 天序列：前 7 天建立冷启动状态，后 23 天计算监督；每个 batch 都用当前参数重算状态，不读取线上缓存。

**关键词：**用户风险识别；动态用户状态；多模态学习；增量更新；证据归因；政策条件化；选择性预测

# 1\. 引言

把风险识别写成普通分类任务并不难：模型读取用户画像和一段历史，输出风险概率，再用 AUC 或 F1 评估。但线上系统还要处理时间、关系和政策。结论必须对应明确的观察时点，而数据发生时间与进入系统的时间往往不同。关系环境能提供强信号，也可能让模型把邻居风险误当成用户属性。政策版本同样会改变判断：事实不变，适用条款不同，结论就可能不同。

解释也不能在预测结束后再补。如果外部解释器只是在结果出来后寻找“看起来合理”的事件，解释可能与实际决策路径无关。业务需要更直接的检验：结论中的事实能回到原始证据；删除支持证据后，风险判断出现可测变化；删除无关记录时，状态表示基本不动；证据不足时，系统拒绝下确定结论。

EviState 把用户状态建模为按日更新的连续记忆。行为事件、文本和图片进入递归分量，统计特征与关系快照进入当日观测分量；行为、统计、内容、图片和关系分别占用固定语义槽。原始请求、事件、文本片段和图片资产仍由 evidence\_id 账本管理。删除测试与只保留测试用于检查模型依赖哪些输入，不作现实因果解释。图 1 串起了证据组织、状态更新、风险判断和重放的完整路径。

报告聚焦四个可检验环节：区分 event\_delta、observation 与 correction 三类证据语义；用固定槽和日级递归更新保存用户状态；在 30 天序列内重算训练轨迹，隔离失效的线上缓存；用 DecisionTrace 把风险结果连回原始证据。政策只进入 Detector，不进入状态更新器。这里能保证的是计算路径隔离，不能据此声称模型已经学到统计意义上的政策无关事实。

# 2\. 问题定义

对用户 $u$、自然日 $d$ 和政策版本 $p$，记 $\Delta\mathcal E^{event}_{u,d}$ 为截至当日 cutoff 已可用的新增事件证据，$\mathcal E^{obs}_{u,d}$ 为统计与关系的当日观测。所有输入都满足 $available\_time\le cutoff(d)$。状态包含递归记忆和当日观测：

$H^{mem}_{u,d}=U(H^{mem}_{u,d-1},\mathrm{Enc}(\Delta\mathcal E^{event}_{u,d})),$

$H^{obs}_{u,d}=\mathrm{Enc}(\mathcal E^{obs}_{u,d}),\qquad H_{u,d}=\mathrm{Fuse}(H^{mem}_{u,d},H^{obs}_{u,d},q_{u,d}).$

$q_{u,d}$ 记录模态缺失、观测陈旧时长和来源质量。行为事件、请求内文本与图片更新递归分量；滚动统计和关系快照则每天重新编码，覆盖观测分量，避免同一底层行为在 1/7/30 天窗口里重复累加。补录、撤回和修订统一记为 correction，并从最近可信快照开始重放。

Detector 读取当前状态、状态变化、近期证据和政策表示，输出日级风险结果：

$\hat y_{u,d,p}=\mathrm{Detector}(H_{u,d},\Delta H_{u,d},\mathcal R_{u,d},P_p).$

图 1 展示数据、状态与判断的计算路径。系统每天更新一次状态并生成 DecisionTrace。线上快照绑定 model\_version；模型升级后必须从证据账本重放，不能沿用旧模型生成的隐藏状态。

*图 1　日级证据组织、连续状态更新与风险检测流程*

首轮实验检查五项条件：未来信息不进入当日状态；同一版本和同一证据可以稳定重放；滚动观测不写入递归记忆；训练轨迹不读取线上状态缓存；C2 与 P 除状态更新方式外，使用相同的数据、编码器和 Detector。

# 3\. 相关工作与设计边界

## 3\.1 离散用户表征

FOUNDv2 \[1\] 先把行为序列、搜索文本和表格属性压缩为源级连续向量，再通过共享映射进入多级残差量化。前层码本跨来源共享，后层码本保留来源差异；训练目标同时覆盖下一 Token、周期窗口和未来行为文本。它的核心做法，是在统一接口中同时保留共享码本与来源专属码本，并用未来行为约束离散表示。

FOUNDv2 是离散化路线的重要参照。本方案沿用其未来监督和统一接口思路，但 v1 不训练码本。风险判断需要定位到具体事件、文本片段、图片区域或关系路径，这部分由连续状态和 evidence\_id 账本直接承担。

TokenMinds \[2\] 根据截止时点的观看历史生成离散用户 Token，并用未来 24 小时目标训练表示。论文还测试了随机删除部分历史后的表示稳定性，说明低影响扰动不应明显改变用户表示。本方案保留时间截断、未来目标和稳定性测试，但评估对象换成连续状态及其变化量：低影响证据被删除时，状态应基本稳定；风险转折证据出现时，状态应产生可测跳变。

TokenRec \[3\] 为生成式推荐学习离散 ID。它先随机掩码图协同过滤向量，再通过并行的 K 路编码器和子码本量化，最后由 K\-to\-1 解码器重构原表示。这套方法给出了掩码量化、并行码本和重构训练的完整工程路径，适合研究压缩与生成接口；首轮实现不采用该路线，事件顺序和长期变化仍由连续状态建模。

BEAT \[4\] 将图传播后的用户表示拆成宏观兴趣和微观意图 Token，说明多个表征单元比单一向量更容易保留不同粒度的信息。本方案把这一思路用于固定语义的连续槽，不预先给码字命名，也不把任何槽直接解释为高风险或低风险。

## 3\.2 多模态风险识别

MSM\-BD \[10\] 分别编码头像、近期文本和账户统计，再通过跨模态残差交叉注意力融合。BotSAI \[11\] 同时处理元数据、文本和异构社交网络，并把表示拆成共享不变空间与模态特定空间。两项工作已经覆盖多模态用户证据融合，因此本报告不把“使用多模态”本身列为创新。

这些工作仍然提供了可直接复用的设计：每种模态使用独立编码器，固定数量的 slot 控制计算规模，缺失模态通过显式 mask 参与训练，而不是用零向量代替。每个 slot 同时绑定 evidence\_id、时间区间和来源版本。融合层可以学习模态间关系，但不能抹去证据边界。代价是压缩率下降，换来可核验的检测记录。

## 3\.3 关系与时序图建模

H2GCN \[5\] 在异配图上分开节点自身表示与邻居表示，避免自环过早混合两者。HGT \[6\] 针对节点类型、边类型和相对时间使用不同注意力参数；Todyformer \[7\] 通过时序 Token 化与 Transformer 处理动态图；Graph Quantized Tokenization（GQT）\[9\] 则把目标节点和 PPR 邻居组织成图 Token 序列。它们分别处理自我/邻域混合、异构关系、动态图扩展和图结构离散化。

v1 不维护独立 GRAPH 状态。关系数据按当日可见快照编码，写入固定的 RELATION 观测槽；用户事件只更新 BEHAVIOR、CONTENT 和 IMAGE 的递归分量。这样保留了 ego/neighbor 分路，也避免图支路成为首轮训练和排期的前置依赖。若替换匹配邻域后 RELATION 槽不变，或其他槽出现失控漂移，关系编码即视为未通过验收。

## 3\.4 解释、删除与反事实

ERASER \[13\] 用 comprehensiveness 和 sufficiency 检查理由是否忠实：删除理由后预测应下降，只保留理由时预测应尽量维持。GraphMask \[14\] 通过可微掩码删除图消息，在尽量保持原预测的条件下寻找不必要路径。CF\-GNNExplainer \[15\] 搜索能让预测翻转的最小图结构变化；CoGE \[16\] 则提醒，随意删边会制造分布外样本，反事实必须符合原始数据分布。

由此可得到三条评估边界：解释必须通过删除与只保留测试，不能只看注意力热度；关系替换要匹配度数、边类型和时间分布；实验结果只能描述模型忠实度与输入干预一致性。v1 将这些方法用于离线评估和告警样本复核，不把它们改写成依赖人工理由标签的训练目标。

T\-GNNExplainer \[23\] 为目标时序事件搜索历史解释子集，并借助 explorer–navigator 缩小组合空间；TempME \[24\] 使用 temporal motif 和信息瓶颈提取简洁、时空连贯的事件解释。这两项工作为时序事件归因提供了直接先例。EviState 用统一 evidence\_id 串起数据、状态更新和输出，再通过删除、只保留和重放检查 DecisionTrace 是否忠实。

## 3\.5 文献空缺与本文贡献

离散用户表示、多模态融合、图 Token、时序事件解释和反事实删除都已有直接研究。单个组件很难再谈首创。真正缺少的是一套同时满足这些条件的风险状态：按日更新，严格区分可用时间与事件/日观测边界，保留原子证据回指和政策版本，并在模型升级或证据更正后重放。

本方案的贡献由一组可验证约束构成。三类证据语义决定哪些数据能进入递归记忆，五个固定槽保存不同来源的信息；训练时用当前参数重算 30 天状态，线上快照只服务推理和审计；政策不进入状态更新器，DecisionTrace 将日级判断连回事件与内容证据。如果 C2 在相同数据和预算下达到同等结果，或者状态变化无法定位到触发证据，核心主张就不成立。

|已有工作|已解决的问题|本文如何使用|本文新增约束|
|---|---|---|---|
|FOUNDv2、TokenMinds|统一离散用户表示与未来监督|时点建模和未来表示预测|证据驱动的连续更新与可重放快照|
|TokenRec、BEAT|掩码量化与层级 Token|多表征单元与容量诊断|固定语义连续槽，不训练码本|
|MSM\-BD、BotSAI|多模态互补与特异表示|模态编码器、slot、缺失模态训练|每个 slot 绑定时间和 evidence\_id|
|H2GCN、HGT、Todyformer、GQT|异配、异构、动态图与图 Token|ego/neighbor 分路、时间与边类型编码|关系快照每日覆盖 RELATION 观测槽|
|ERASER、GraphMask、CF\-GNNExplainer、CoGE|理由忠实度和图反事实|删除、保留和分布一致替换|统一 evidence\_id 的离线评估与 DecisionTrace|

# 4\. 方法

## 4\.1 证据账本与两类日输入

系统按用户和自然日更新。当天数据先进入 EvidenceLedger，再拆成事件增量 $\Delta E_{u,d}$ 与日级观测 $O_{u,d}$。请求、行为事件及其绑定的文本和图片属于事件增量，用于更新跨日记忆；滚动统计、关系快照和资料字段属于日级观测，每天重算并覆盖同名槽位。两者不能混用：把“近 7 日次数”递归写入状态会重复累计历史事件，而把事件只保留为当天快照又会丢掉跨日顺序。

每条证据保存 evidence\_id、user\_id、event\_time、available\_time、source\_version、locator、quality\_flags 和撤回状态。模型在第 $d$ 日只能读取 $available\_time\le cutoff(d)$ 的记录。迟到、撤回或更正不覆盖旧版本，而是生成新账本版本并从最近可用快照重放。

## 4\.2 请求、事件与内容的层级编码

行为数据按 request\_id → event\_id → text\_id/image\_id 组织。event\_id 用于聚合、去重和回放；语义输入使用稳定的 event\_type\_code、event\_name、对象类型、结果、时间间隔和上下文，不直接嵌入随机 event\_id。一个事件中的连续请求保留为有序子序列，经请求编码器聚合后生成一个顶层事件 Token。这样可以保留重试、连击和失败—成功转换，同时避免高频事件占满用户序列。图 2 中每个事件单元都对应一个顶层事件 Token。

*图 2　请求、事件与内容证据的层级组织*

单个事件最多保留 32 条请求：最早 8 条、最近 16 条，再从中间按时间分层抽样 8 条。被截断的请求仍参与次数、持续时间、错误率和结果转移统计。每个用户单日最多保留 64 个顶层事件 Token，30 日窗口最多 512 个；超限后按近期优先、事件类型和时段做确定性分层抽样，不使用风险标签。跨日 event\_id 按业务日拆成 event\_day\_id，当日只聚合 cutoff 前已可用的请求，后续请求作为下一日增量。上游没有 event\_id 时，按同一用户、场景和对象聚合；连续请求间隔超过 5 分钟即开启新事件。5 分钟只是启动值，E0 将结合到达间隔分布和 1/5/10/30 分钟敏感性分析确定最终阈值。

## 4\.3 文本、图片与重复证据

文本和图片主要来自事件请求，资料简介和头像作为独立观测，不与事件内容混合。文本回看 30 日，每日最多 8 条、窗口最多 64 条，单条最多 256 个语言 Token，总预算 8192。图片同样回看 30 日，每日最多 4 张、窗口最多 16 张，总视觉 Token 预算约 4096。超限时优先保留与高信息事件绑定、时间较近和类型少见的内容，再做确定性分层抽样。

重复内容不应反复占用编码预算，但重复次数本身可能是风险信号。文本先做规范化哈希，近重复初始阈值为 embedding 余弦相似度 0\.95；图片结合内容哈希、pHash（汉明距离不超过 6）和视觉 embedding（余弦相似度 0\.97）判断。每组保留代表项、最新项和差异项，并记录 repeat\_count、first\_time、last\_time 和 context\_count。OCR、二维码、人物、关键区域、请求上下文或处理结果不同的内容不得合并。所有阈值均在 E0 的人工抽样集上校准。

## 4\.4 多模态编码器与统一接口

|模态|内部一手候选|外部一手候选|统一输出|
|---|---|---|---|
|行为统计|TIBMLLM Behavior Encoder：字段向量化、6 层 Transformer 和 \[CLS\] 聚合 \[I1\]|FT\-Transformer：数值与类别字段统一为 field token \[25\]|字段 Token、池化向量、缺失 mask、统计窗口与字段引用|
|行为序列|风控行为序列原始项目：MIU/NTM 递推用户状态 \[I3\]|Q\-Anchor：长期多源事件层次编码 \[33\]；MIMN/UIC：事件触发状态更新 \[34\]|顶层事件 Token、请求摘要、时间间隔与 event\_id 引用|
|文本|Qwen3\-VL 官方语言分支与 tokenizer \[27,36\]|不另设骨干|文本 Token、池化向量、span、语言和 evidence\_id|
|图片|Qwen3\-VL 官方视觉分支与 merger \[27,36\]|不另设骨干|视觉 Token、池化向量、patch/region、OCR 对齐和 asset\_id|
|关系观测|内部 GraphSAGE 子图 embedding \[I4\]|HGT 异构关系编码 \[6\]|日级关系 Token、边类型、时间和路径引用|

Qwen3\-VL 的文本与图片使用同一个冻结 checkpoint：$H^{txt}_{u,d}=\mathrm{LM}_{Qwen3\text{-}VL}(\mathrm{Tok}(X^{txt}_{u,d}))$，$H^{img}_{u,d}=\mathrm{Merge}(\mathrm{ViT}_{Qwen3\text{-}VL}(X^{img}_{u,d}))$。模型结构和输入接口以官方技术报告、仓库及微调代码为准 \[27,36,37\]，内部 MLLM 流程只用于确认 SFT／LoRA 的工程入口 \[I5\]。v1 冻结文本和视觉骨干，仅训练各模态 Projector、StateUpdater 与 Detector；是否解冻 merger、视觉塔或语言层由 E1 消融决定。编码器统一输出固定维度向量、有界 Token、有效位 mask、证据定位和版本号。行为统计、行为序列和关系观测的候选方案必须在相同数据、输出维度、训练步数和下游网络下比较。

## 4\.5 固定语义槽与日级状态更新

用户状态由 BEHAVIOR、STATISTICS、CONTENT、IMAGE、RELATION 五类固定语义槽及持久身份槽组成。RELATION 是当天关系观测，不另建可递归的图状态。事件增量先生成候选记忆 $\widetilde H_{u,d}$，再通过更新门吸收到前一日记忆：

$\widetilde H_{u,d}=\mathrm{CrossAttn}(H^{mem}_{u,d-1},\Delta E_{u,d}),\qquad g_{u,d}=\sigma(W_g[H^{mem}_{u,d-1};\widetilde H_{u,d};\phi(\Delta d)]),$

$H^{mem}_{u,d}=(1-g_{u,d})\odot\mathrm{Decay}(H^{mem}_{u,d-1},\Delta d)+g_{u,d}\odot\widetilde H_{u,d},$

$S_{u,d}=\mathrm{Compose}(H^{mem}_{u,d},\mathrm{Project}(O_{u,d})).$

第一式只允许新增事件进入递归记忆；第三式用当天重算的观测覆盖 STATISTICS、RELATION 和资料观测，滚动特征不会重复累积。若 $\Delta E_{u,d}=\varnothing$，更新门固定为 0，递归分量只做确定性衰减。当天也没有新的统计、关系或资料观测时，系统沿用最近一次有效观测，并在 $q_{u,d}$ 与 DecisionTrace 中记录 stale\_days、last\_observation\_time 和 missing\_reason。Detector 仍使用历史状态、现有证据池和当日 policy\_version 推理；无新增数据不会中断判断。没有兼容版本快照时，从最近 30 日 EvidenceLedger 重建状态。状态过期或证据不足时输出 abstain，不用零向量伪装正常输入。每日 cutoff 后保存 $C_{u,d}=\mathrm{Snapshot}(S_{u,d},M_{u,d},V_{model})$。线上推理可以继承兼容版本快照，参数训练则必须用当前参数从序列起点展开。只有模型版本、状态版本和证据前缀完全一致，才启用推理前缀复用；机制边界参考 Q\-Anchor、SGLang 与 OmniRec 的原始资料 \[33,35,I6\]。图 1 的虚线回路只表示证据更正后的离线重放，不参与日常前向计算。

## 4\.6 Policy\-conditioned Detector 与 DecisionTrace

StateUpdater 不读取政策。Detector 在每日状态生成后接收 $S_{u,d}$、状态变化 $\Delta S_{u,d}$、政策文本表示 $E_{p,d}$ 及其适用 mask $M_{p,d}$：

$H^{D}_{u,d}=\mathrm{Transformer}([S_{u,d};\Delta S_{u,d};E_{p,d};M_{p,d}]),\qquad \hat y_{u,d}=\sigma(W_y h^D_{u,d}).$

v1 输出风险概率、可选风险类型、证据引用和 abstain 分数。风险类型与严重度只有在标签审计通过后才参与训练。政策只进入 Detector，这能隔离状态更新路径，但不能证明表征在统计意义上与政策无关。Policy Swap 只用于敏感性检查，不作因果解释。

状态更新时同时维护有界证据池。设 $a_{e,k,d}$ 为证据 $e$ 对槽 $k$ 的交叉注意力，$R_{k,d}$ 合并当天证据和衰减后的上一日证据后，仅保留分数最高的 16 个 evidence\_id；覆盖式观测直接携带当天 locator。Detector 对各槽的权重记为 $b_{k,d}$，证据分数为 $r_{e,d}=\sum_k b_{k,d}a_{e,k,d}$。最终引用从各槽高分证据中按模态配额选取，确保单一高频模态不会占满列表。图 3 展示风险结果如何沿槽位权重回到事件、文本、图片和关系证据。

*图 3　DecisionTrace 从风险结果回溯到原始证据*

DecisionTrace 保存 user\_id、date、state\_version、policy\_version、risk\_score、score\_delta、evidence\_ids、slot\_deltas 和 abstain。线上只记录更新门、槽位证据池和最终引用；删除与重放仅针对告警用户和评估样本执行。这些分数属于模型内部归因，只有通过 E4 的删除、只保留和随机等量对照，才能称为忠实引用，不能据此解释现实因果。系统负责风险识别和证据呈现，不直接生成处罚或流量处置。

# 5\. 学习目标

## 5\.1 日级风险目标

首轮用户池可从被举报用户启动，以较低成本获得风险富集样本。举报只作为弱标签；未举报用户仍是未标注样本，不能直接视为负例。线上拦截受规则、模型和处置策略共同影响，记为中等标签；统一政策口径下的人审结论记为强标签。每条监督记录都保存标签来源、强度、产生时间、成熟时间和政策版本。

$\mathcal L_{risk}=-\frac{1}{\sum_{u,d}m_{u,d}w_{s(u,d)}}\sum_{u,d}m_{u,d}w_{s(u,d)}\left[q_{u,d}\log \hat y_{u,d}+(1-q_{u,d})\log(1-\hat y_{u,d})\right].$

其中 $s\in\{weak,medium,strong\}$ 表示标签强度，$m_{u,d}$ 表示标签已越过成熟窗口。软目标 $q_{u,d}$ 和来源权重 $w_s$ 由三类标签与人审重叠样本的精确率、一致率估计，不预设常数。同一用户日在同一政策版本下出现多种标签时，强标签覆盖中等和弱标签；冲突记录保留来源并标记为 conflict，不进入校准集。举报用于候选发现、正例富集和辅助训练，线上拦截可进入加权监督，人审标签承担主训练、校准和主测试。采样器限制单个用户对 batch 的贡献，避免长周期风险用户主导梯度。风险类型和严重度只有在强标签覆盖率与一致性通过审计后，才加入辅助头。

## 5\.2 下一日表示预测

状态预训练以次日冻结编码器表示为目标。令 $z^{+}_{u,d+1}$ 表示第 $d+1$ 日事件增量经冻结 Encoder 得到的池化向量，$z^{-}$ 取同批其他用户或相隔较远日期的表示，对比目标为：

$\mathcal L_{future}=-\sum_{u,d}\log\frac{\exp(\mathrm{sim}(P(S_{u,d}),z^{+}_{u,d+1})/\tau)}{\exp(\mathrm{sim}(P(S_{u,d}),z^{+}_{u,d+1})/\tau)+\sum_{z^-}\exp(\mathrm{sim}(P(S_{u,d}),z^-)/\tau)}.$

没有次日事件的样本不计算该项，不能把“无事件”伪造成零向量目标。正负样本均满足同一 available\_time 截断；同一用户相邻日期不作为负例。

## 5\.3 无变化日稳定约束

无新增事件日仍保留在训练和推理序列中，模型依靠历史状态与已有证据完成当日判断。稳定约束只作用于更严格的“无变化日”：当天没有事件增量，滚动统计、关系快照和资料字段也没有因窗口滚动或补录而改变。此时，前后状态差异应接近确定性衰减结果：

$\mathcal L_{stable}=\sum_{(u,d)\in\mathcal N}\left\|S_{u,d}-\mathrm{Compose}(\mathrm{Decay}(H^{mem}_{u,d-1},1),\mathrm{Project}(O_{u,d}))\right\|_2^2.$

该约束不依赖人工标注的“低影响证据”，也不使用尚未建立的数据删除监督。证据删除、只保留和重放都放在离线忠实度评估中，避免把模型自己的证据排序反过来当成训练真值。

## 5\.4 联合训练与校准

v1 的联合目标为：

$\mathcal L=\lambda_r\mathcal L_{risk}+\lambda_f\mathcal L_{future}+\lambda_s\mathcal L_{stable}.$

训练先在未标注序列上优化 $\mathcal L_{future}$，再加入成熟风险标签做联合训练；$\mathcal L_{stable}$ 只在确定的无变化日生效。模型冻结后，再用独立校准集完成概率校准，不把校准写进训练损失。每个 30 日样本的前 7 日只建立状态，后 23 日产生监督。每次前向都用当前参数从第 1 日展开，batch 之间截断梯度，不读取线上缓存。

# 6\. 数据准备

## 6\.1 时间范围、样本单位与切分

原始序列最长保存 60 日，首轮实验统一使用目标日及此前 29 日，共 30 日。行为、文本、图片、统计和关系观测采用同一历史长度，避免模态间可见范围不一致。样本主键由 user\_id、target\_date、data\_version 和 label\_version 组成；每日 cutoff、业务时区和迟到容忍期在取数前冻结。

首轮候选用户可从被举报用户池抽取，用作正例富集的启动集。验证、校准和测试必须同时加入按曝光、活跃度、地区和时间匹配的背景用户，才能估计误报、校准概率，并避免模型只学到“容易被举报”的特征。背景用户在没有成熟结论前保持 unlabeled，不能因为“未举报”或“未拦截”被标成负例。

训练、验证、校准、测试和 out\-of\-time 测试按自然时间切分。相邻集合之间至少留出“30 日回看窗口 \+ 标签成熟窗口”的隔离带，避免同一原始证据同时出现在训练输入和测试输入。标签、统计和关系边都按 available\_time 截断，不能用当前全量表回填历史快照。用户可以跨时间段重复出现，以模拟真实线上复用；新用户冷启动则使用从未在训练段出现的 user\_id 子集单独评估。

## 6\.2 原始表与事件层级

|数据层|主键/外键|核心字段|落盘产物|
|---|---|---|---|
|请求|request\_id；外键 event\_id、user\_id|request\_time、scene、object、result、error\_code、text\_ids、image\_ids|按事件排序的请求子序列|
|事件|event\_id；外键 user\_id|event\_type\_code、event\_name、start/end\_time、request\_count、结果转移统计|顶层事件 Token 与 evidence\_id 清单|
|文本|text\_id；外键 request\_id/event\_id|raw\_text、language、hash、span、available\_time|去重组、代表项与重复特征|
|图片|image\_id；外键 request\_id/event\_id|asset\_uri、hash、pHash、OCR、region、available\_time|去重组、代表项与重复特征|
|日观测|user\_id、date、feature\_version|滚动统计、关系摘要、资料字段、缺失原因|STATISTICS/RELATION/资料观测槽|

event\_id 是数据组织键，event\_type\_code 与 event\_name 是语义字段。若同一 request\_id、text\_id 或 image\_id 在多条记录中出现，先按 source\_version 和 available\_time 解决重复，再进入事件聚合。缺少 event\_id 的请求使用 4\.2 节的会话化规则生成 synthetic\_event\_id，并显式标注 id\_source=sessionized，便于单独评估误差。

## 6\.3 截断、去重与容量审计

启动配置为：每事件 32 条请求、每用户每日 64 个事件、30 日 512 个事件；文本每日 8 条、30 日 64 条、总计 8192 语言 Token；图片每日 4 张、30 日 16 张、总计约 4096 视觉 Token。配置不是经验常数。正式训练前按用户活跃度和风险类别统计 P50/P90/P95/P99，报告被截断用户比例、被截断证据比例、截断前后类型覆盖和峰值显存。若 P95 用户的关键类型覆盖低于 95%，优先改进分层抽样，再考虑扩容。

文本和图片去重在时间切分后、编码前完成，哈希及相似度模型版本写入数据清单。去重组的 repeat\_count 等统计只使用目标日 cutoff 前的成员。对抽样的重复组做双人复核，分别计算误合并率和漏合并率；含 OCR、二维码、人像或处理结果差异的样本单列。阈值未通过复核时只启用精确哈希，不阻塞主实验。

## 6\.4 EvidenceEnvelope 合同

|字段|用途|硬检查|
|---|---|---|
|evidence\_id / semantic\_type|稳定引用及五类语义槽路由|全局唯一；类型属于固定枚举|
|request\_id / event\_id / id\_source|恢复请求—事件层级|外键可解析；合成事件可识别|
|event\_time / available\_time / timezone|时间排序与时点截断|available\_time 不晚于样本 cutoff|
|source\_version / encoder\_version|数据与表示复现|版本不可为空；可定位配置|
|locator|字段、文本 span、图片 region、关系路径回指|抽样解析成功率为 100%|
|dedup\_group / repeat\_features|压缩重复内容并保留频率|组内成员时间均不越过 cutoff|
|quality\_flags / missing\_reason|区分真实缺失、延迟和处理失败|缺失值不能伪装成普通零值|

## 6\.5 训练序列、标签与版本

每个训练样本包含连续 30 个日包 $\{\Delta E_{u,d},O_{u,d}\}_{d=1}^{30}$。前 7 日用于冷启动 burn\-in，不计算风险损失；第 8—30 日在标签成熟后计算监督。第 $d$ 日训练时，P 与 C2 都只能读取样本第 1 日至第 $d$ 日的相同前缀。正式测试在第 30 日评估完整回看窗口，并单独报告第 8—29 日的冷启动曲线。一个 batch 内用当前参数完整展开 30 日，严禁从线上 snapshot\_store 读取隐藏状态。显存不足时可按日分段做截断反向传播，但每个新 batch 仍须从同一样本第 1 日重算，不能跨 batch 继承计算图。

标签表至少包含 label\_time、maturity\_time、label\_source、label\_strength、policy\_version、review\_case\_id、intervention\_model\_version、appeal\_status 和 censor\_flag。三类标签分开落盘：

|来源|强度|训练用途|不能推出的结论|
|---|---|---|---|
|用户举报|弱|候选用户发现、正例富集、辅助损失或 PU 学习|未举报不是负例；举报不等于风险成立|
|线上拦截|中|按人审交集估计可靠度后进入加权监督|未拦截不是负例；拦截结果受策略和旧模型选择影响|
|人审结论|强|主监督、概率校准、冻结测试及标签可靠度估计|仍需检查审核一致率、政策版本和申诉翻转|

同一用户日出现多源标签时保留全部来源，训练视图按“强标签优先、冲突样本隔离”生成。主结果只在强标签测试集报告，弱标签和中等标签结果另列。模型参数、Encoder、Projector、数据清单、抽样规则、标签映射和校准器由同一 run\_id 绑定。模型升级后用新版本重放 30 日账本，不继承旧模型生成的隐藏状态。

# 7\. 实验设计

## 7\.1 研究问题

实验围绕四个问题展开。RQ1：在相同 30 日证据、编码器和计算预算下，日级递归状态能否超过每天从窗口重算的连续状态？RQ2：差异究竟来自递归更新，还是参数量、Token 数或额外证据？RQ3：DecisionTrace 引用的证据是否真正影响预测，重放能否恢复同一状态？RQ4：面对时间外数据、缺失模态和高活跃用户，模型的风险识别、校准和资源成本是否仍可接受？

## 7\.2 基线与消融

### 7\.2\.1 TIBMLLM 内部多模态风控基线

第一条主基线是 B0（TIBMLLM），按原始项目文档复现。账号统计特征经过字段向量化后输入 6 层 Transformer Behavior Encoder，由 \[CLS\] 形成行为表示；同一批特征按模板转成自然语言，交给冻结的 Qwen2\-0\.5B Text Encoder，两侧用 ITC 对齐。图片分支使用 SigLIP\-ViT 和带 Pooling 的 Vision Projector，行为与视觉表示再经独立 Projector 接入 Qwen2\-0\.5B。下游同时保留 Linear 判别头和自回归生成头；端到端阶段冻结主要 Encoder 与 LLM 参数，只训练 LoRA。\[I1\]

B0 只复现原文已有的行为统计、文本和图片链路，不扩展到行为事件序列、递归状态或政策条件判断。它用于估计现有业务路线在当前数据上的可达水平。由于骨干、输入组织和参数量都与 EviState 不同，B0 只作业务参考，不能用来证明递归状态的因果增益。

### 7\.2\.2 快照式连续状态基线

主对照 C2（Snapshot Continuous\-Slots）不是已有系统的复现，而是根据 Slot Attention、Perceiver、BLIP\-2 与 LLaVA 的一手机制构造快照模型：可学习查询把变长多模态输入压缩到固定数量的槽位，再经 Projector 映射成 Detector 的输入 Token \[29–32\]。内部 RcMLLM 项目提供了 Projector 写入语言模型输入位置的相邻实现 \[I2\]。C2 与 EviState 使用相同的 30 日样本、Encoder、Projector、固定语义槽、Detector、标签和参数预算。唯一差异是 C2 在每个监督日根据当时可见前缀重算状态，不传递前一日记忆。第 30 日使用完整 30 日窗口，第 8—29 日用于配对的冷启动训练。对模态 $m$，Encoder 输出 $H_m\in\mathbb R^{B\times L_m\times d_m}$，再通过 Adapter、模态嵌入、时间嵌入和缺失状态嵌入映射到统一空间：

$S_{user}=\mathrm{SlotFusion}(\{A_m(H_m),M_m,\Delta t_m\}_m)\in\mathbb R^{B\times K\times H}.$

State Projector 与 LayerNorm 再把槽位投影为 Detector 输入 Token：

$T_{user}=\mathrm{LN}(S_{user})W_{state}+b_{state}\in\mathbb R^{B\times K\times D}.$

$T_{user}$ 直接输入与 P 相同的 Detector。C2 不做递归更新，也不读取 P 的历史快照。只有当 C2 与 P 在训练用户日、数据上限、抽样结果、随机种子、总参数量和训练 FLOPs 上配对，结果差异才可归因于状态更新方式。固定槽数量、语义分工和配对门禁属于本报告的实验设计，不能归因于上述论文或内部项目。

C1（Continuous\-Single）仅用于结构诊断：将 C2 的多个槽池化为单一 $z_{user}$，再补齐投影层，使总参数量接近。C1 不是业务基线，也不进入主结论；它只检验多槽收益是否来自额外输入容量。

### 7\.2\.3 日级递归状态模型

P 是唯一候选交付模型。事件触发的记忆更新参考内部风控行为序列项目和 MIMN／UIC \[I3,34\]，长期多源事件的日级增量更新参考 Q\-Anchor \[33\]；“事件进入递归记忆，统计与关系观测按日覆盖”是本方案的组合设计。P 按 4\.5 节处理事件增量和覆盖式观测，当天没有新增数据时仍用历史状态与当前政策推理。P 与 C2 使用相同的 30 日样本和 7 日 burn\-in。为了避免 P 因复用历史状态获得额外计算优势，训练和评估同时报告每用户日的 Encoder FLOPs、StateUpdater／SlotFusion FLOPs、峰值显存和状态存储。计算预算若不能在 10% 内对齐，只报告质量—成本曲线，不宣称递归结构有净增益。

|编号|输入与状态路径|用途|能否支持主结论|
|---|---|---|---|
|B0：TIBMLLM|原文行为/文本/图片表示接入 Qwen2\-0\.5B|现有业务路线参考|否，架构与输入不完全同构|
|C1|30 日窗口重算单一连续向量|单向量与多槽结构诊断|否，仅作诊断|
|C2|30 日窗口重算固定语义连续槽|递归更新的严格配对基线|是|
|P|每日事件增量递归更新，日观测覆盖|本文交付模型|是|

### 7\.2\.4 系统消融

系统消融限于可执行项：移除前驱状态、错误地递归累计日观测、去掉时间间隔、去掉 $\mathcal L_{future}$、去掉 $\mathcal L_{stable}$、移除单一模态、移除状态变化输入、移除政策输入。available\_time 截断是数据正确性的底线，不能作为可关闭的消融；允许未来信息进入输入的实验一律无效。

## 7\.3 指标

主指标采用用户日 AUPRC，同时报告 AUROC、固定召回下的精确率、每千用户日误报数和 Brier score。阈值只在强标签校准集确定，主测试结果以人审强标签为准；线上拦截中标签和举报弱标签分别报告敏感性结果。有可靠首次风险日的样本报告首次预警提前量分布，否则只报告当日检测。所有指标还要在 out\-of\-time 集，以及语言、地区、活跃度、事件数和模态缺失切片上单列。

状态侧报告无变化日漂移、30 日重放一致性、槽位利用率、更新门分布和单用户状态存储量。对无新增多模态数据日，单列风险分漂移、历史证据命中率、stale\_days 分布和 abstain 率，检查模型能否利用已有状态推理，并在状态过旧时退出。DecisionTrace 评估 citation precision/recall、删除后的 comprehensiveness、只保留引用证据时的 sufficiency，以及随机等量证据对照。工程指标包括预处理吞吐、编码缓存命中率、训练峰值显存、每用户日 FLOPs、日级更新延迟和更正重放成本。

## 7\.4 核心实验矩阵

|实验|控制变量|主要指标|可证伪结论|
|---|---|---|---|
|E0 数据、标签与容量审计|30 日数据；各上限与去重阈值只在训练段分析|覆盖率、截断率、误合并/漏合并、标签一致率、泄漏检查|数据能够按时点复现，默认容量不会系统性丢失关键类型|
|E1 Encoder 选择|结构化模态逐个二选一；文本和图片固定冻结 Qwen3\-VL|验证 AUPRC、吞吐、显存、定位成功率|所选 Encoder 在质量—成本上不劣且证据可回指|
|E2 最小闭环|冻结 Encoder；训练 Projector、StateUpdater、Detector|训练是否收敛、日级 AUPRC、重放一致性、资源消耗|单卡/既定集群预算内可完成一次端到端训练与评估|
|E3 C2 与 P 配对比较|相同样本、抽样、编码器、槽、Detector、参数量与计算预算|AUPRC、OOT AUPRC、提前量、存储和 FLOPs|P 的收益来自日级递归，而非额外数据或容量|
|E4 DecisionTrace 忠实度|引用证据删除、只保留、随机等量删除及账本重放|comprehensiveness、sufficiency、citation precision/recall、重放误差|引用能反映模型依赖且状态可以复现|
|E5 时间外与鲁棒性|冻结模型；时间、语言、地区、活跃度、模态缺失和无新增数据日切片|AUPRC、误报、Brier、risk\-coverage、更新延迟|主结论不依赖单一时间段或完整模态；无新增数据日仍可用历史状态推理|

# 8\. 工程实现、训练顺序与开发进度

## 8\.1 实现边界

代码分为 schema、ledger、event\_builder、dedup、label\_builder、encoders、state\_updater、snapshot\_store、detector、decision\_trace、trainer 和 evaluation。schema 定义请求、事件、内容、日观测、标签与版本；ledger 处理时点过滤、撤回和重放；event\_builder 实现请求子序列与事件上限；dedup 生成重复组和频率特征；label\_builder 保留举报、线上拦截和人审三类来源，并生成训练视图。snapshot\_store 只服务推理与审计：无新增数据日由 inference runner 读取兼容版本状态和现有证据，训练器不得把缓存隐藏状态作为输入。

v1 不实现独立图状态、离散量化、日内流式更新或独立核验模型。关系数据通过日级 RELATION 观测槽接入。编码器、抽样器和状态更新器都暴露版本号与确定性重放接口；训练启动前校验证据清单、标签成熟时间和资源预算。

## 8\.2 分阶段训练

D0 先冻结数据口径，包括 30 日窗口、cutoff、迟到规则、事件会话化、容量上限、去重、标签成熟窗和时间切分。E0 在训练段完成容量审计与结构化 Encoder 选择。文本和图片先按 Qwen3\-VL 官方微调接口冻结骨干，内部 MLLM 流程只提供工程入口；最终冻结范围由 E1 消融确定 \[37,I5\]。任何阈值调整都生成新的 data\_version。

M0 先训练最小闭环：固定 Encoder，只训练 Projector、StateUpdater 和二分类 Detector，目标函数为 $\mathcal L_{future}$ 与 $\mathcal L_{risk}$。闭环收敛后再加入无变化日稳定约束和 DecisionTrace。C2 与 P 共用训练脚本，状态构造通过配置切换，避免两条路线积累无法核对的实现差异。

模型冻结后，在校准集拟合温度或等距回归，再运行 E3—E5。B0 可与主线并行复现，不是 P 启动的前置条件；即使复现失败，也只记录原因，不阻塞主实验。

## 8\.3 十二周开发计划

|周期|开发重点|实验与产出|阶段门禁|
|---|---|---|---|
|第 1–2 周|账本、标签与容量审计|请求—事件层级、30 日样本、时点截断、去重抽检、三类标签可靠度与资源估算|时间穿越为 0；随机样本可回源；一次训练预算经小样本实测|
|第 3–4 周|编码器与统一接口|结构化 Encoder 二选一；Qwen3\-VL 文本/图片离线缓存；证据 locator 验证|所有模态输出、mask、版本和定位字段通过合同测试|
|第 5–6 周|C2 与最小训练闭环|快照多槽、风险二分类、未来表示预测、校准与 OOT 冒烟测试|损失下降；验证指标优于常数模型；完整训练可在预算内结束|
|第 7–8 周|P 日级递归状态|7 日 burn\-in、23 日监督、观测覆盖、重放与无变化日稳定约束|训练不读取线上快照；同版本重放一致；无变化日漂移受控|
|第 9 周|DecisionTrace|更新门、候选证据、槽变化和最终引用记录；删除/保留评估管线|引用可解析；随机样本能从 trace 回到原始请求或内容|
|第 10–11 周|配对比较与鲁棒性|C2/P 等预算比较、消融、OOT、缺失模态和高活跃切片|主表输入范围与计算差异可核对；关键切片无不可接受退化|
|第 12 周|冻结与报告|独立校准、置信区间、资源账单、失败案例和可复现实验清单|五项硬门全部通过；冻结测试集未被用于调参|

## 8\.4 五项硬门

|门禁|通过条件|失败处理|
|---|---|---|
|数据门|所有输入满足 available\_time 截断；抽样证据可回源；训练与测试窗口无重叠|停止训练，重建 data\_version|
|训练门|当前参数完整展开日序列；无缓存状态混入；损失和梯度有限|回退最小闭环，逐项开启辅助目标|
|标签门|举报／拦截／人审分层；成熟窗口、来源可靠度、冲突与删失规则明确|主实验退回人审强标签；弱／中标签仅作候选与敏感性分析|
|资源门|30 日样本能在既定 GPU、显存和周期内完成；离线缓存容量明确|先降低 batch 或采用日分段 TBPTT，再按审计结果调整上限|
|归因门|C2 与 P 的数据、参数和计算预算可核对，唯一结构差异是日级递归|仅报告质量—成本结果，不宣称递归结构优越|

## 8\.5 实验纪律与回退

主指标、关键切片、非劣界、随机种子和停止规则要在查看冻结测试集前登记。验证集用于模型选择，校准集用于阈值和概率校准，测试集只运行冻结候选。配置、代码提交、data\_version、label\_version、模型、校准器和结果表由同一 run\_id 绑定。

一旦发现时间穿越、窗口重叠或证据不可回源，全部实验退回 D0。若 P 无法重放、无变化日持续漂移，或训练依赖线上缓存，则停止发布并修正状态路径。某个模态未能按时准备时，使用显式 missing\_reason 运行缺失模态版本，不能用零向量假装数据存在。B0 复现失败只影响业务参考结果，不中断 C2/P 主实验。

# 9\. 局限、风险与原创性口径

日级递归会累积模型误差，模型升级又需要重放历史账本，因此总成本未必低于窗口重算。30 日窗口可能漏掉更早信号；512 个事件、64 条文本和 16 张图片也会截断极高活跃用户。去重阈值、事件会话化和关系观测都会带来误差。举报、线上拦截和人审来自不同选择机制，混合使用会产生样本偏差与成熟延迟；从被举报用户启动数据准备，也不能代表全量用户分布。来源分层、强标签主测试、背景用户对照、版本重放和切片评估只能控制这些问题，无法消除它们。

对外表述应限定为：EviState 将请求—事件—内容证据组织、覆盖式日观测、可重放的连续状态更新、政策条件检测和 DecisionTrace 放进同一套训练与评估协议，并用严格配对的快照连续状态检验递归更新的净收益。不能声称首次提出动态用户表征、多模态风险识别、连续状态或删除解释。现有文献检索只能说明当前可见工作的边界，不能证明绝对首创；方法贡献是否成立，要看 E3 和 E4 能否分别支持状态收益与证据忠实度。

隐私与合规是方法边界的一部分。训练数据应执行最小化收集、访问控制、去标识化和保留期限，输出只保留完成判断所需的证据摘要与引用。下游处置必须由独立系统按权限执行，不能仅凭本模型的风险概率直接决定。

# 10\. 结论

EviState 已形成一套可直接进入实验的日级用户风险识别方案。系统先把请求聚合为事件，将事件绑定的文本和图片写入增量证据；滚动统计、关系快照和资料字段按日覆盖。当天没有新增多模态数据时，系统沿用兼容版本的历史状态与现有证据，记录陈旧时长后继续推理；状态过期或证据不足时拒答。Detector 结合当前政策完成判断，DecisionTrace 保存状态变化和证据引用。训练采用 30 日序列、7 日 burn\-in 和 23 日监督，线上状态更新与离线参数训练相互隔离。

下一阶段按顺序完成数据与标签审计、Encoder 冻结、最小闭环、C2/P 配对比较、DecisionTrace 忠实度评估和时间外测试，不再增加模块。五项硬门把失败定位到数据、训练、标签、资源或实验归因。只有 P 在同等数据和预算下稳定优于 C2，同时通过重放与证据评估，日级递归状态才进入最终交付。

# 参考文献

\[1\] FOUNDv2: Learning Unified User Quantized Tokenizers for User Representation\. [arXiv:2508\.00956v3](https://arxiv.org/abs/2508.00956v3)\.

\[2\] TokenMinds: Discrete User Tokens for Large\-Scale Recommendation\. [arXiv:2606\.25147](https://arxiv.org/abs/2606.25147)\.

\[3\] TokenRec: Learning to Tokenize ID for LLM\-based Generative Recommendations\. [arXiv:2406\.10450v3](https://arxiv.org/abs/2406.10450v3)\.

\[4\] BEAT: Behavior\-Enhanced Discrete User and Item Tokens\. [arXiv:2512\.15614v1](https://arxiv.org/abs/2512.15614v1)\.

\[5\] H2GCN: Beyond Homophily in Graph Neural Networks\. [arXiv:2006\.11468v2](https://arxiv.org/abs/2006.11468v2)\.

\[6\] Heterogeneous Graph Transformer\. [arXiv:2003\.01332](https://arxiv.org/abs/2003.01332)\.

\[7\] Todyformer: Towards Scalable Dynamic Graph Learning with Temporal Tokenization\. [arXiv:2402\.05944](https://arxiv.org/abs/2402.05944)\.

\[9\] Graph Quantized Tokenization\. [arXiv:2410\.13798v2](https://arxiv.org/abs/2410.13798v2)\.

\[10\] MSM\-BD: Multi\-Source Multimodal Bot Detection\. [arXiv:2501\.00204](https://arxiv.org/abs/2501.00204)\.

\[11\] BotSAI: Multimodal Social Bot Detection with Invariant and Specific Representations\. [arXiv:2408\.03096](https://arxiv.org/abs/2408.03096)\.

\[13\] ERASER: A Benchmark to Evaluate Rationalized NLP Models\. [arXiv:1911\.03429v2](https://arxiv.org/abs/1911.03429v2)\.

\[14\] GraphMask: Interpreting Graph Neural Networks for NLP with Differentiable Edge Masking\. [arXiv:2010\.00577v3](https://arxiv.org/abs/2010.00577v3)\.

\[15\] CF\-GNNExplainer: Counterfactual Explanations for Graph Neural Networks\. [arXiv:2102\.03322v4](https://arxiv.org/abs/2102.03322v4)\.

\[16\] CoGE: Distribution\-Compliant Counterfactual Explanations for Graph Neural Networks\. [arXiv:2010\.13663v1](https://arxiv.org/abs/2010.13663v1)\.

\[23\] Explaining Temporal Graph Models through an Explorer\-Navigator Framework\. [ICLR 2023](https://iclr.cc/virtual/2023/poster/11343)\.

\[24\] TempME: Towards the Explainability of Temporal Graph Neural Networks via Motif Discovery\. [arXiv:2310\.19324](https://arxiv.org/abs/2310.19324)\.

\[25\] Revisiting Deep Learning Models for Tabular Data \(FT\-Transformer\)\. [arXiv:2106\.11959](https://arxiv.org/abs/2106.11959)\.

\[26\] Self\-Attentive Sequential Recommendation \(SASRec\)\. [arXiv:1808\.09781](https://arxiv.org/abs/1808.09781)\.

\[27\] Qwen3\-VL Technical Report\. [arXiv:2511\.21631](https://arxiv.org/abs/2511.21631)\.

\[28\] Qwen3\-VL\-Embedding: Advancing Multimodal Retrieval and Representational Learning\. [arXiv:2601\.04720v2](https://arxiv.org/abs/2601.04720v2)\.

\[29\] Locatello et al\. Object\-Centric Learning with Slot Attention\. [arXiv:2006\.15055](https://arxiv.org/abs/2006.15055)\.

\[30\] Jaegle et al\. Perceiver: General Perception with Iterative Attention\. [arXiv:2103\.03206](https://arxiv.org/abs/2103.03206)\.

\[31\] Li et al\. BLIP\-2: Bootstrapping Language\-Image Pre\-training with Frozen Image Encoders and Large Language Models\. [arXiv:2301\.12597v3](https://arxiv.org/abs/2301.12597v3)\.

\[32\] Liu et al\. Visual Instruction Tuning\. [arXiv:2304\.08485](https://arxiv.org/abs/2304.08485)\.

\[33\] Query as Anchor: Scenario\-Adaptive User Representation via Large Language Model\. [arXiv:2602\.14492v2](https://arxiv.org/abs/2602.14492v2)\.

\[34\] Pi et al\. Practice on Long Sequential User Behavior Modeling for Click\-Through Rate Prediction\. [arXiv:1905\.09248v3](https://arxiv.org/abs/1905.09248v3)\.

\[35\] Zheng et al\. SGLang: Efficient Execution of Structured Language Model Programs\. [arXiv:2312\.07104v2](https://arxiv.org/abs/2312.07104v2)\.

\[36\] Qwen Team\. Qwen3\-VL official repository\. [GitHub](https://github.com/QwenLM/Qwen3-VL)\.

\[37\] Qwen Team\. Qwen3\-VL fine\-tuning framework\. [GitHub](https://github.com/QwenLM/Qwen3-VL/tree/main/qwen-vl-finetune)\.

\[38\] Hu et al\. LoRA: Low\-Rank Adaptation of Large Language Models\. [arXiv:2106\.09685v2](https://arxiv.org/abs/2106.09685v2)\.

\[I1\] TIBMLLM 原始项目文档：行为统计编码、行为—文本对比学习与图文行为多模态训练。[内部文档](https://bytedance.larkoffice.com/docx/Rc41dTTI0oxhgmxelrfcugjrnNg)\.

\[I2\] RcMLLM 原始项目文档：LLaVA 式视觉 Projector 与 special\-token 输入接口。[内部文档](https://bytedance.larkoffice.com/docx/PSmodBspDo8zWJx7ykMcLtMDnfc)\.

\[I3\] 行为序列模型在风控中的应用：MIU／NTM 记忆矩阵与事件触发用户状态更新。[内部文档](https://bytedance.larkoffice.com/wiki/wikcniiZrxzRzIIw400jrRMy8Ge)\.

\[I4\] 多视图子图采样与 GraphSAGE 对比学习方案。[内部文档](https://bytedance.larkoffice.com/docx/IzIqdlm6Qo0TuvxQCNtco7iEnSd)\.

\[I5\] MLLM 训练流程：SFT／LoRA 训练入口与配置。[内部文档](https://bytedance.larkoffice.com/docx/VqxOdkyidojTikxrCVDcsSvMnjf)\.

\[I6\] OmniRec 用户序列 Append 与缓存原始项目文档。[内部文档](https://bytedance.larkoffice.com/docx/Hv90dmfqGoxqKnxVsPWcLQIpnKf)\.
