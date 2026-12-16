# EviState 模型与实验：数据分析查询

执行环境为 SG Hive。用户执行查询并返回结果；本次仅生成文件、读取代码和解析语法。

先执行现有单日文件：
`/Users/bytedance/Documents/0_evi_state_project/data_engineering/sql/evistate_report_modality_coverage_20261004.sql`。
它查询 20261004，输出 COMMENT/FEED 四模态的物理行数、用户数、非空代理、
重复行、Driver 匹配数和未匹配数。正常有 8 行。
非空代理不证明证据有效、可编码或发布时间正确。

单日键、重复和覆盖结果通过后，再执行本目录
`01_report_metrics_20260923_20261022.sql`。
六处物理读取的日期范围均为 20260923–20261022，
业务域为 COMMENT/FEED，数据版本为 evistate_timefix_v1。
每个样本的七日证据仍从 D-6 到 cutoff，首日历史为 20260917。
查询读取聚合供给，不核验这段历史的实际完整性。

30 日输出字段：
`check_name, date, business_type, numerator, denominator, status, description`。
返回这些字段及完整结果；达到 LIMIT 10000 时视为可能裁剪，先缩小日期范围。
不要只返回 PASS 行，也不要把 UNAVAILABLE 或 NULL 填为零。

主要报表对应：

| check_name | 报表内容 |
|---|---|
| rows/* | 物理行数、非空代理、用户数、无效键、重复 |
| keys/* | 独立 Driver 与特征的双向键核对 |
| eligible/userdays | 五表唯一、cutoff/version 一致的每日合格 user-day |
| eligible/deduplicated_users | 域内全窗口去重用户 |
| eligible/cross_domain_deduplicated_users | 跨 COMMENT/FEED 去重用户 |
| sources/* | 人审、举报、发布及缺失/未知来源，类别可重叠 |
| caps/* | 行为 512 段、文本 32 内容、图片 16 内容的截断与饱和 |
| labels/* | 附着标签路径数量、来源/强度、可用时间及政策版本检查 |

成熟强正负例仍为 UNAVAILABLE：必须有权威审核时间、成熟期、
正负映射和申诉/撤回记录才能计算。
44 维统计供给仍为 UNAVAILABLE，当前字段合同尚未落盘验证。
本 SQL 不计算预训练效果、压缩保真度、模型准确率或计算成本，
也不能代替各模态权威上游重建审计。

两份最终 SQL 均执行了 Aeolus Hive 解析：

```text
aeolus query-editor query parse --region sg --engine hive --file FINAL_SQL --json
data.status = SUCCESS
data.ok = true
```

| 文件 | 解析时间（+08:00） | SHA-256 |
|---|---|---|
| 单日覆盖 | 2026-10-26 16:42:05 | bd78d7e04636994c5706d369d5126a4b57691d734dd9e3361c2857050653f868 |
| 新日期 30 日报表 | 2026-10-26 16:42:25 | 00942ca49824e89d973f3c0b76da785714d2d76d8e4a0555e594fe58e46e7b0d |

新文件与原 `01_report_metrics_20260922_20261021.sql` 的区别仅为六处日期谓词
及顶部日期说明。原文件、原回执和 EviState 文档均未修改。
解析成功不证明查询权限、实际结果或数据正确性。未提交 Hive 查询。
