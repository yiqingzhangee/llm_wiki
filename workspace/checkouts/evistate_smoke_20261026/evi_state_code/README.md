# EviState

证据表征研究代码。当前主线每日独立读取七个 UTC 自然日内、截止时点前可用的证据，不跨日期传播隐藏状态。旧 P/C2 递归模块用于历史工程测试。

## 安装和检查

需要 Python 3.11 及以上。`uv.lock` 固定依赖；CPU 冒烟不需要大模型权重。

```bash
uv sync --locked --group dev
uv run pytest -q
uv run ruff check src tests
```

`archive/` 是历史参考，未纳入上述活动代码检查。

## 先运行 10 条，再运行 100 条

以下每条记录指一个用户、一个业务域、一个决策日的锚点。每个锚点生成行为与统计两行，因此 10/100 个锚点对应 20/200 行输入。省略 `--input` 时自动生成合成数据，数据只写入本次输出目录。

```bash
uv run python -m evi_state.training.representation_smoke \
  --records 10 --steps 1 --device cpu --output-dir outputs/smoke10_attempt1
uv run python -m evi_state.training.representation_smoke \
  --records 100 --steps 1 --device cpu --output-dir outputs/smoke100_attempt1
```

入口分别完成两类模型的一次优化、checkpoint 保存与哈希校验、冻结编码、两次独立重载后的编码一致性检查。重复运行必须使用新的输出目录。一次优化最多读取 8 个训练锚点，冻结编码覆盖所选全部锚点；`--steps 1` 不表示所有记录都参与优化。

验收：进程退出码为 0；`receipt.json` 中 `status="passed"`；两模型 `updated_parameters>0`、`encoded_records` 等于请求条数、`reload_equal=true`。同时保留输入、两个 `model.pt`、两个训练 `manifest.json` 和两个编码 JSONL。小样本可能没有验证用户或缺少不同取值；相应验证损失为 `null`，`validation_status` 解释原因，不能据此报告泛化效果。

行为编码使用随机初始化的 Hugging Face `BertModel`，执行事件类别掩码恢复；它是 BERT4Rec 思路的工程适配，不是作者模型复现。统计编码采用 `rtdl-revisiting-models==0.0.2` 的默认 FT-Transformer，配合 VIME 式实际改变掩码 BCE 与两倍数值重建 MSE。当前统计输入仅有 `vv_1d`、`comment_cnt_1d`、`publish_cnt_1d`、`like_cnt_click_1d` 四个 D-1 计数，不代表完整统计特征或 TIBMLLM 复现。合成冒烟通过仅说明工程链路可运行。

参考：[BERT4Rec 作者实现](https://github.com/FeiSun/BERT4Rec)、[FT-Transformer 作者实现](https://github.com/yandex-research/rtdl-revisiting-models)、[VIME 作者实现](https://github.com/jsyoon0823/VIME)。

## 使用真实导出

先准备每个锚点恰好三行的原始 JSONL：`feature=ANCHOR`、`BEHAVIOR_SEQUENCE`、`STATISTICS`，其余共同字段为 `user_id`、`business_type`、`date`、整数 `as_of_time`、`data_version=evistate_timefix_v1` 和 `payload_json`。行为 payload 包含对齐的 `event_ids`、`event_names`、`event_times`、`available_times`、`request_counts`、`raw_event_count`、`selected_event_count`、`is_truncated`；最多保留 512 个事件。统计 payload 包含上述四计数、D-1 的 `feature_snapshot_date` 与 `behavior_missing_flag=0`。

另提供统计来源 JSONL，每个锚点一行，含共同身份字段、`modality=statistics`、真实发布时刻 `available_time`、`evidence_id`、稳定 `hive://` 定位 `locator`、`origin` 和 `provenance`。发布时刻必须来自真实来源核验，不可用分区日或截止时刻臆造。

```bash
uv run python -m evi_state.training.external_repr prepare \
  --raw /mnt/data/export.jsonl \
  --statistics-provenance /mnt/data/statistics_provenance.jsonl \
  --output outputs/prepared_attempt1.jsonl
uv run python -m evi_state.training.representation_smoke \
  --input outputs/prepared_attempt1.jsonl --records 10 --steps 1 \
  --device cpu --output-dir outputs/real10_attempt1
```

真实输入先完整校验，再按完整锚点键排序取前 10/100 个；缺模态、重复、未来可用证据或非法值直接失败。训练决策日只允许 `20260923–20261022`，`20261023` 起不得进入预训练。`SHA256(user_id UTF-8) % 10 == 0` 划为验证侧，其余训练侧；同用户跨日及 COMMENT/FEED 不改变切分。90/10 是哈希分桶比例，小样本不保证精确人数。词表和数值边界仅从训练侧拟合；验证/编码中出现未见事件名称会失败，须先核验统一事件映射。统计每个 VIME 批次至少需要两个不同样本。真实数据仍需另外审计跨用户重复证据、政策留出和标签来源；该入口不承担正式研究数据冻结。

若要分别训练和冻结编码：

```bash
uv run python -m evi_state.training.external_repr train \
  --input outputs/prepared_attempt1.jsonl --modality behavior \
  --steps 1 --batch-size 8 --device cpu --output-dir outputs/behavior_attempt1
uv run python -m evi_state.training.external_repr encode \
  --input outputs/prepared_attempt1.jsonl --model-dir outputs/behavior_attempt1 \
  --device cpu --output outputs/behavior_vectors_attempt1.jsonl
```

`--modality statistics` 使用同一输入独立训练统计编码器。编码结果保存证据 ID、定位、输入摘要及模型哈希。

## 通过 TensorTok 提交

1. 在 Merlin 选择当次可用的真实模板、镜像和资源队列；固定此仓库分支及完整 commit。先以 10 个合成锚点检查依赖、挂载和输出，再提交新的 100 锚点任务。无需为这两类编码器加载 Qwen 权重，CPU 已可验证；GPU 验证时选择实际有配额的资源并将入口改为 `--device cuda`。
2. 配置任务工作目录为检出的仓库根目录。使用支持 Python、uv 和 PyTorch 的镜像，给每次任务独立的持久输出挂载。下面将 `/mnt/output` 作为需自行配置的挂载示例，不能直接当作平台默认路径。
3. 完整 Bash 入口示例（10 条）：

```bash
set -euo pipefail
uv sync --locked --group dev
uv run python -m evi_state.training.representation_smoke \
  --records 10 --steps 1 --device cpu \
  --output-dir /mnt/output/evistate_smoke10_attempt1
```

4. 在 Merlin 复制 `Json(用于API)`，粘贴至 TensorTok 的任务 JSON 输入区。创建前回读模板、代码 commit、入口命令、资源、任务名、优先级、保障时长及输出挂载，确保没有残留旧任务配置。预计时长需覆盖首次依赖安装，按当次镜像实测填写。
5. 创建后记录任务 ID，检查详情配置与日志，按上述退出码和 `receipt.json` 验收。10 条通过后，创建独立的 100 条任务，修改记录数、任务名和输出目录。正式训练重新初始化模型，不能复用冒烟 checkpoint 作为基座。

本仓库入口只处理本地或已挂载文件，不执行 Hive 查询、不上传私有数据、不调用 TensorTok 创建 API。模板、镜像、队列和持久存储由提交者配置；本次本地验证不能代替 TensorTok 任务成功回执。

## 四模态扩展

`python -m evi_state.training.window_run` 保留四模态独立窗口入口，真实文本和图片需要正确准备的媒体和 Qwen 模型资产。当前两模态冒烟未覆盖媒体模型下载、图片读取、Qwen 推理、Soft Tokens 压缩、政策条件下游或线上提交。Qwen LoRA 路径还需要官方微调框架、冻结模型版本与 CUDA；DPO 不在本次范围。
