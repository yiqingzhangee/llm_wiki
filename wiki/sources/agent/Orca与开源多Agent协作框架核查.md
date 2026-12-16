# Orca与开源多Agent协作框架核查

核查日期：2026-12-10。来源为官方仓库、文档、Anthropic 生产经验与公开问题正文。未安装框架、运行横评或访谈用户。

完整来源、15 条问题正文索引、分层比较与圆桌讨论见 [调研报告](../../../Orca与多Agent协作框架调研-2026-12-10.md)。

## 框架现状

| 项目 | 当前核查结果 | 主要证据 |
|---|---|---|
| Orca | MIT 编码开发环境；包含实验性编排，Run、Task、Dispatch、Inbox 与决策门不能混为单一状态 | [仓库](https://github.com/stablyai/orca)、[编排文档](https://orca.dev/docs/cli/orchestration) |
| Paradev | 原 Superset 项目，当前 MIT；旧官网 ELv2 描述与当前仓库存在时间/制品口径差异 | [当前 README](https://raw.githubusercontent.com/paradevai/paradev/main/README.md)、[许可证](https://raw.githubusercontent.com/paradevai/paradev/main/LICENSE.md) |
| cmux | 终端、工作区、浏览器、通知与 CLI；原生客户端 GPL-3.0-or-later，云等组件 BSL 1.1 | [仓库及组件许可说明](https://github.com/manaflow-ai/cmux) |
| LangGraph | 核心 MIT；图、状态与恢复；Checkpointer 和 Store 用途分开 | [多 Agent 模式](https://docs.langchain.com/oss/python/langchain/multi-agent)、[持久化](https://docs.langchain.com/oss/python/langgraph/persistence)、[许可证](https://raw.githubusercontent.com/langchain-ai/langgraph/main/LICENSE) |
| CrewAI | 核心 MIT；顺序/层级 Crew 与事件驱动 Flow 并存 | [流程](https://docs.crewai.com/en/concepts/processes)、[Flows](https://docs.crewai.com/en/concepts/flows)、[许可证](https://raw.githubusercontent.com/crewAIInc/crewAI/main/LICENSE) |
| AutoGen | 当前 README 标注归档且不再由微软维护；代码 MIT；新项目官方推荐 Microsoft Agent Framework | [当前仓库](https://github.com/microsoft/autogen) |
| Microsoft Agent Framework | MIT；图式顺序、并发、交接、群组、检查点、人工介入与遥测 | [仓库](https://github.com/microsoft/agent-framework)、[许可证](https://raw.githubusercontent.com/microsoft/agent-framework/main/LICENSE) |

Crystal README 已标注弃用；Claude Squad 本次无法取得有效仓库正文，未作当前能力推荐。

## 公开反馈

本次定向案例反复暴露生命周期/恢复、交接/状态和人工控制问题：

- [Orca #62819](https://github.com/stablyai/orca/issues/62819)：群组机器人停止后，排队消息卡住。
- [Orca #62804](https://github.com/stablyai/orca/issues/62804)：子任务完成不等于持续会话结束，自动关闭妨碍后续工作。
- [Orca #46474](https://github.com/stablyai/orca/issues/46474)：长会话中执行回合已结束，生命周期仍显示工作中；作者提供现场记录，本次未复现。
- [Paradev #10492](https://github.com/ParadevAI/Paradev/issues/10492)：更新后恢复启动失败，既不继续也不提供接续提示；正文包含模拟执行者的代码复现。
- [LangGraph #6208](https://github.com/langchain-ai/langgraph/issues/6208)：同节点多个中断只恢复一个就可能重跑；属于维护者优化讨论。
- [Paradev #10345](https://github.com/ParadevAI/Paradev/issues/10345)：交接长会话末尾会漏掉原目标、纠错与失败。
- [CrewAI #10124](https://github.com/crewAIInc/crewAI/issues/10124)：复制后的知识源共享可变对象，可能污染并发执行状态；属于代码级问题报告。
- [LangGraph #9556](https://github.com/langchain-ai/langgraph/issues/9556)：并行工具结果间插入其他消息，导致持久线程被供应商拒绝；属于协议顺序问题。
- [Orca #62796](https://github.com/stablyai/orca/issues/62796)：上游超时自动重试长时间仅显示等待，用户难以诊断；上游超时与工作台可见性分别归因。
- [Orca #60678](https://github.com/stablyai/orca/issues/60678)：群组运行中只能排队，难以像单会话一样实时纠偏；作者承认可能遗漏快捷入口。
- [Paradev #10815](https://github.com/ParadevAI/Paradev/issues/10815)：用户希望显示起始、心跳与预计汇报时间，避免把状态写进工作区名称；属于功能请求。
- [CrewAI #9799](https://github.com/crewAIInc/crewAI/issues/9799)：异常、超时或恢复可能重复工具副作用；正文明确为 AI 辅助审计和玩具工具复现，不证明生产发生率。
- [Paradev #10447](https://github.com/ParadevAI/Paradev/issues/10447)：逐条审查意见立即触发 Agent，用户希望先批量审完。
- [CrewAI #9290](https://github.com/crewAIInc/crewAI/issues/9290)：Flow 检查点与并发/人工暂停恢复的社区复现汇总。
- [LangGraph #9072](https://github.com/langchain-ai/langgraph/issues/9072)：父图交接与并发状态丢失讨论；列表显示已关闭，后续变体不能直接当成当前已修复或仍有问题。

完整报告使用 15 个条目，含使用报告、功能请求、维护者讨论与明示 AI 辅助的审计材料。只据此识别风险机制，不推算全网投诉排名、用户人数或发生率；有复现代码不等于本报告已重跑。

## 生产经验与结论边界

[Anthropic 的生产研究系统](https://www.anthropic.com/engineering/multi-agent-research-system)支持独立探索与多上下文的价值，也指出重复工作、分工、协调和紧密耦合编码任务的局限。公开提升并非同总 token 预算横评，不能据此宣称多 Agent 普遍优于单 Agent。

框架官方所称生产级属于定位，本次没有验证 SLA、稳定性或同任务成本。综合分析见 [[多Agent协作的真实需求与交付成本]]。

## 圆桌使用记录

本次依用户指定的 [Roundtable Seminar 正文](https://raw.githubusercontent.com/fwfuuu-design/Roundtable_Seminar/main/SKILL.md)执行一轮模拟，覆盖需求判断和设计问题。未安装技能、未验证宿主导入；同模型模拟西蒙、布鲁克斯、吴恩达和蔡斯，不代表真人意见或独立专家验证。

归属与解析问题继续参照 [[圆桌研讨技能与外部评价核查]]。关联 [[Agent框架选型与工程维度]]、[[多Agent系统研究趋势与工程映射]]。

## 来源

- 本页框架表与反馈列表中的官方资料和公开问题正文。
- [完整调研报告及 34 项来源清单](../../../Orca与多Agent协作框架调研-2026-12-10.md)。

整理更新：2026-12-13；补齐既有研究的证据链接，未重新核查项目或问题的最新状态。
