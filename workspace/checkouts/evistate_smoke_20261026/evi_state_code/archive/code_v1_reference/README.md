# OmniRisk：Evidence-Grounded Dynamic Risk State

按日递归更新的用户风险状态 + 可回溯证据的风险识别框架。设计依据技术报告
《Evidence-Grounded Dynamic Risk State：面向持续更新与可核验过程的用户风险识别》（2026-09 修订稿）。

## 目录

```
src/omnirisk/
  schema.py            证据/请求/事件/内容/标签合同（§6.2, §6.4）
  ledger.py            EvidenceLedger：版本化、按 available_time 时点过滤、更正与撤回（§4.1）
  event_builder.py     请求→事件会话化、32 条请求截断、按业务日切分、确定性分层抽样（§4.2）
  dedup.py             文本/图片近重复分组与重复特征（§4.3）
  label_builder.py     举报/拦截/人审三源标签 → 训练视图（§5.1, §6.5）
  sequence.py          30 日 DayPacket 构造、无变化日判定、证据前缀哈希
  encoders/            冻结编码器：事件序列、统计、关系、Qwen3-VL-4B 文本/视觉
  batching.py          编码输出 → SequenceBatch
  state_updater.py     固定语义槽；P（日级递归）与 C2（前缀重算）共享全部模块（§4.5, §7.2）
  detector.py          政策条件 Detector：风险、拒答、槽权重（§4.6）
  model.py / losses.py L_risk / L_future / L_stable（§5）
  trainer.py           状态模型训练：GPU、bf16、torchrun DDP
  snapshot_store.py    线上快照（仅推理/审计，训练器不依赖）
  inference.py         日级推理：兼容快照复用或 30 日重建，陈旧/证据不足时拒答
  decision_trace.py    证据池、引用配额、DecisionTrace
  evaluation/          指标（AUPRC 等）与忠实度（删除/只保留/随机对照/重放）
  training/            每个模态单独一个训练目录
    probe.py           结构化模态 E1 共享训练器（编码器 + 线性风险探针，GPU）
    behavior/          行为序列编码器训练
    statistics/        行为统计编码器训练
    relation/          关系观测编码器训练
    content/           文本 SFT / DPO 样本构造（Qwen3-VL-4B LoRA）
    image/             图片 SFT / DPO 样本构造（Qwen3-VL-4B LoRA）
  posttrain/           Qwen 官方框架启动器、SFT/DPO 样本渲染、SFT LoRA 合并
scripts/
  training/<modality>/ 各模态训练启动脚本
  posttrain/           官方框架环境安装、SFT LoRA 基础脚本
configs/               base.yaml、posttrain/datasets.json
```

## 环境

```bash
uv sync                      # 主环境（状态模型、各模态编码器训练）
uv run pytest                # 无 GPU 时测试自动落到 CPU
```

所有训练默认 `device=cuda`，检测不到 GPU 直接报错，不静默退回 CPU。多卡用 `torchrun` 启动即进入 DDP。

## 各模态训练

结构化模态（E1 编码器二选一，同数据、同探针、同步数）：

```bash
SAMPLES=data/behavior_probe.pt   scripts/training/behavior/train_encoder.sh
SAMPLES=data/statistics_probe.pt scripts/training/statistics/train_encoder.sh
SAMPLES=data/relation_probe.pt   scripts/training/relation/train_encoder.sh
```

样本文件由 `training.probe.build_samples(windows, <modality>.train.extract)` 生成后 `torch.save`；模态缺失的用户日直接跳过，不补零。

## Qwen3-VL-4B SFT LoRA（官方 qwen-vl-finetune）

官方框架与主环境依赖不兼容（torch 2.6 / transformers 4.57 / deepspeed / flash-attn），单独建环境：

```bash
scripts/posttrain/setup_qwen_finetune.sh        # 克隆固定 commit 的 QwenLM/Qwen3-VL 并安装依赖
source third_party/.venv-qwen-finetune/bin/activate
scripts/training/content/sft_lora_qwen3vl_4b.sh # 文本
scripts/training/image/sft_lora_qwen3vl_4b.sh   # 图片
scripts/posttrain/sft_lora_qwen3vl_4b.sh        # 多模态联合
```

数据集在 `configs/posttrain/datasets.json` 登记，由 `omnirisk.posttrain.launch_sft` 运行时注入官方 `data_dict`，
再调用官方 `train()`，不修改官方代码。官方 LoRA 只挂在 LLM 的 `q/k/v/o_proj` 上，视觉塔冻结。
SFT 目标只来自人审强标签且无冲突的用户日。

## Qwen3-VL-4B DPO（ms-swift）

官方 qwen-vl-finetune 不支持 DPO，DPO 使用 ms-swift 4.5.3（需要 `transformers<5.17`，同样单独建环境）：

```bash
scripts/posttrain/setup_swift.sh
source third_party/.venv-swift/bin/activate
scripts/training/content/dpo_lora_qwen3vl_4b.sh   # 文本
scripts/training/image/dpo_lora_qwen3vl_4b.sh     # 图片
DATASET=... SFT_ADAPTER=... scripts/posttrain/dpo_lora_qwen3vl_4b.sh   # 多模态联合
```

- 偏好对由人审标签决定：chosen = 与人审一致的判定 + 引用证据；rejected = 翻转后的判定、无证据。
  prompt 与 SFT 完全相同（`build_review_prompt`）。
- 设置 `SFT_ADAPTER` 时，先用 `omnirisk.posttrain.merge_lora` 把官方框架产出的 SFT LoRA 合并进底座，再在合并模型上训练新的 DPO LoRA。
  置空 `SFT_ADAPTER=` 则直接从 `BASE_MODEL` 开始。
- 视觉塔冻结（`--freeze_vit true`），LoRA 挂在 LLM 全部线性层；默认 `beta=0.1`、`rpo_alpha=0.1`（附加 chosen 上的 SFT 损失）。
- ms-swift 从启动目录解析图片路径，构造 DPO 样本时用 `image_root` 写成绝对路径。

## 硬门与测试对应

| 门禁 | 测试 |
|-|-|
| 未来信息不进入当日状态（P 与 C2） | `test_future_days_do_not_affect_past_outputs` |
| 无新增事件时更新门为 0，只做确定性衰减 | `test_gate_is_zero_without_new_events` |
| 同版本重放一致；逐日推理 = 完整展开 | `test_replay_is_deterministic...`、`test_incremental_steps_match_full_unroll` |
| 快照续算 = 30 日重建；迟到更正使快照失效 | `test_snapshot_path_matches_full_rebuild`、`test_prefix_hash_changes_on_late_correction` |
| C2 与 P 参数量一致 | `test_p_and_c2_share_parameter_count` |
| 燃烧期不计风险损失；弱/中标签不产生负例 | `test_burn_in_days_are_unsupervised`、`test_training_view_rules` |
