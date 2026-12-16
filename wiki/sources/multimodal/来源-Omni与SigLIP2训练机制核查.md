# 来源-Omni与SigLIP2训练机制核查

核查日期：2026-12-14。本次使用以下公开原始资料，支持 [[Omni多模态理解与生成训练]] 和 [[SigLIP2视觉语言表征训练]]。未运行训练或独立复现实验；不是截至核查日的全部 Omni 模型调研。

## 原始资料与章节

| 编号 | 来源 | 核读内容 |
|---|---|---|
| S1 | [Qwen2.5-Omni，arXiv:2503.20215v1](https://arxiv.org/html/2503.20215v1) | 第 2 节编码器、时间交错、TMRoPE、Thinker–Talker；第 3 节预训练；第 4 节指令与语音后训练 |
| S2 | [Qwen3-Omni，arXiv:2509.17765v1](https://arxiv.org/html/2509.17765v1) | 第 2 节 AuT、TM-RoPE、多 codebook 与 ConvNet；第 3 节三阶段预训练；第 4 节 Thinker 与 Talker 后训练 |
| S3 | [SigLIP 2，arXiv:2502.14786v1](https://arxiv.org/html/2502.14786v1) | 第 2.1—2.5 节架构、数据、sigmoid+LocCa、自蒸馏与掩码预测、分辨率/NaFlex、ACID |
| S4 | [Qwen3-VL，arXiv:2511.21631v1](https://arxiv.org/html/2511.21631v1) | 架构中的两层 MLP、2×2 压缩、DeepStack、时间戳及四阶段预训练概述 |
| S5 | [LLaVA-1.5，arXiv:2310.03744v2](https://arxiv.org/html/2310.03744v2) | 图文对齐与视觉指令微调、MLP 连接器与数据设计；证明简单视觉语言接口本身可实现图像理解 |
| S6 | [SigLIP 2 官方 checkpoint 文档](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/image_text/README_siglip2.md) | 标准与 NaFlex 的实现/预处理差异、多语言 tokenizer 与已发布 checkpoint |

## 关键核查结果

- Omni 与视觉语言模型在结构上有延续关系；连续输入表示不必先转成文字词表 token。
- 图文对齐、音文对齐、跨模态任务和语音输出使用不同监督信号，不能统称为一种对比损失。
- Qwen3-VL 的显式时间戳与 Qwen3-Omni 的 TM-RoPE 分属不同实现；不能从相同系列名称推断它们完全一致。
- SigLIP 2 标准路线最后 20% 增加自监督，NaFlex 不使用这两个自监督目标；小模型 ACID 精修通过数据选择隐式蒸馏。
- SigLIP 2 的训练期辅助 decoder 不在发布模型中；Gemma tokenizer 不等于完整 Gemma LLM。

## 数字与归因边界

SigLIP 2 的 400 亿 examples 是训练曝光量；Qwen3-Omni 的 AuT 数据含伪标注，不能表述为全人工监督。Qwen3-Omni 第 3 节的总 token 近似描述与各模态分项之和不完全一致，本次不据此提供精确规模建议。

论文报告的性能改善属于作者实验。编码器、连接器、主干、数据和训练阶段共同影响能力；没有模块消融时，不能把全部收益归因于 merger 或 SigLIP 2。

*最后更新：2026-12-14*
