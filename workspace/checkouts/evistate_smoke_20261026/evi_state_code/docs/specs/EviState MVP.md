# EviState MVP 数据准备与训练输入方案

*实施稿 · 2026年9月*

**最终口径**：MVP由七张核心训练表和一张事件回填计划表组成。人审按用户形成锚点并全量保留；举报按target形成锚点，排除同用户人审后稳定抽样最多5万条。行为日表使用三个平行数组，事件来自dm\_risk\.dwd\_shark\_tiktok\_antispam\_detail\_hi；embedding在训练阶段生成，不写入Hive。

# 1\. 目标与范围

EviState首轮目标是跑通从风险锚点、历史证据、模型输入到HDFS训练快照的完整链路。模型判断一个用户在指定as\_of\_time是否存在风险，同时保留可以回查的事件、文本和图片证据。

MVP不建设全量用户仓库，不保存embedding，不接入关系图，也不把线上拦截作为标签来源。用户只有在首次进入举报或人审候选集合后，才进入证据计算范围。

## 1\.1 固定约束

- 所有业务时间统一使用UTC；Hive内的as\_of\_time与event\_time保存10位Unix秒。

- date、evidence\_day和history\_start\_day使用yyyyMMdd字符串。

- 行为事件必须满足event\_time早于as\_of\_time；文本和图片必须同时满足content\_time与available\_time早于as\_of\_time。

- as\_of\_time使用BIGINT Unix秒，展示时转换为UTC yyyy\-MM\-dd HH:mm:ss。

- 七张核心表和事件回填计划表均按date、business\_type分区；business\_type当前只允许social和feed。

- 事件日表的date就是事件发生日；回填计划中的evidence\_day表示待读取的事件分区，不能与计划生成日date混用。

# 2\. 样本与锚点

## 2\.1 样本主键

模型预测主体是user\_id与as\_of\_time。同一用户在不同时间可以形成多个样本；同一user\_id与as\_of\_time只保留一条最终模型输入。

## 2\.2 锚点优先级

1. 人审以user\_id为主体。当天存在有效人审记录时，每个用户只保留最早可用的一条人审结果，anchor\_scope写USER、target\_id写NULL，并删除该用户当天的全部举报锚点。

2. 当天没有人审时，举报按user\_id与target\_id去重，每个target只保留最早一次有效举报；去重后按date、business\_type稳定随机保留最多5万条REPORT锚点。

3. 同一用户当天有三个不同target被举报时，抽样前保留三个TARGET粒度锚点；如果多个target的as\_of\_time相同，最终模型输入合并成一个用户时点样本，并保留完整report\_evidence数组。

4. 举报原因作为弱监督类别；人审三级标签和is\_redirection作为强监督信号。原始监督字段不得在锚点表中压成0或1，也不得用举报原因覆盖人审标签。

## 2\.3 回看窗口

每个样本最多回看30个自然日。history\_start\_day取注册日与锚点日前29天中的较晚者。事件任务通过回填计划逐日补齐date分区；锚点日把三个平行数组按下标展开，只保留event\_time早于as\_of\_time的事件。统计特征暂不做小时级截断，锚点日使用前一日已经完成的统计快照。

## 2\.4 训练目标生成

锚点表只保存原始监督信息。训练加载器根据版本化标签映射生成具体任务：人审一级、二级、三级标签分别用于层级分类头，is\_redirection用于导流二分类头；如需总体风险二分类，再由人审标签按审核通过的映射生成risk\_target。举报原因仅用于弱监督训练，不进入强监督验证集和测试集。样本权重由训练配置根据anchor\_source或label\_strength动态计算，不写入Hive。标签映射版本随data\_version记录，任何映射调整都必须重新产出训练数据。

# 3\. 核心表与回填计划

长期训练接口仍由七张核心表组成：锚点表、用户池、三张日级证据表、锚点截断表和最终模型输入表。事件链路另有一张回填计划表，用于把当天锚点转换为待处理的user\_id与evidence\_day；它是任务协调表，不是模型输入表。

## 3\.1 dwd\_evistate\_anchor\_increment\_di

HUMAN\_REVIEW的条件粒度为business\_type、user\_id、as\_of\_time，REPORT的条件粒度为business\_type、user\_id、target\_id、as\_of\_time。as\_of\_time统一保存10位Unix秒。人审按用户形成锚点，anchor\_scope写USER且target\_id写NULL；举报按target形成锚点，anchor\_scope写TARGET。

|字段|类型|含义|
|---|---|---|
|user\_id|STRING|稳定脱敏用户标识|
|anchor\_scope / target\_id|STRING / STRING|人审写USER与NULL；举报写TARGET与被举报主体ID|
|as\_of\_time|BIGINT|UTC Unix秒；模型可见信息的截止时点|
|anchor\_source / source\_record\_id|STRING / STRING|HUMAN\_REVIEW或REPORT及原始记录ID|
|report\_reason|STRING|举报原因；人审记录写NULL|
|review\_label\_l1|STRING|人审一级标签；举报记录写NULL|
|review\_label\_l2 / review\_label\_l3|MAP\<STRING,STRING\>|人审二、三级标签；举报记录写NULL|
|is\_redirection|BIGINT|人审是否导流，取0或1；举报记录写NULL|
|label\_strength|STRING|人审写STRONG，举报写WEAK|
|text\_list / image\_list|ARRAY\<STRING\>|锚点记录直接携带的文本与图片引用|
|history\_start\_day|STRING|注册日与锚点日前29天中的较晚日期，yyyyMMdd|
|date / business\_type|STRING / STRING|锚点业务日与social或feed分区|

## 3\.2 dws\_evistate\_user\_pool\_di

粒度为business\_type、user\_id。该表用于统计特征和内容任务的长期候选用户管理，不再作为事件回填任务的取数入口。

|字段|类型|含义|
|---|---|---|
|user\_id|STRING|截至date已经进入候选范围的用户|
|history\_start\_day|STRING|该用户最早需要计算的证据日|
|date / business\_type|STRING / STRING|每日快照与业务类型分区|

## 3\.3 dwd\_evistate\_event\_backfill\_plan\_di

粒度为business\_type、date、user\_id、evidence\_day。计划表只从锚点表生成，不依赖事件结果表或用户池。当天锚点表已经完成人审全保留和举报抽样，计划阶段不得再次抽样。

|字段|类型|含义|
|---|---|---|
|user\_id|STRING|当天需要补充事件证据的用户|
|evidence\_day|STRING|本次需要读取的单日事件分区，yyyyMMdd|
|anchor\_source|STRING|当天触发该用户样本的锚点来源；同日人审优先|
|date / business\_type|STRING / STRING|计划生成日与业务类型分区|

首次出现在近30日锚点中的用户，从max\(history\_start\_day，date\-29\)补到date；重复出现的用户，从max\(history\_start\_day，近29日最近锚点日\+1\)补到date。该规则表达应处理的日期，任务幂等由后续覆盖门禁保证。

## 3\.4 dws\_evistate\_user\_event\_day\_di

该表已经按平行数组结构创建，粒度为business\_type、date、user\_id。date就是事件发生日。事件源为dm\_risk\.dwd\_shark\_tiktok\_antispam\_detail\_hi，只读取user\_id、event和event\_time，并应用版本化事件白名单。

|字段|类型|含义|
|---|---|---|
|user\_id|STRING|用户标识|
|event\_key\_list|ARRAY\<STRING\>|按事件时间升序排列的event字符串|
|event\_time\_list|ARRAY\<BIGINT\>|与event\_key\_list按下标对齐的Unix秒|
|request\_count\_list|ARRAY\<INT\>|与event\_key\_list按下标对齐的连续请求合并数量|
|is\_truncated|BOOLEAN|是否因超过日级保护上限而截断|
|source\_complete|BOOLEAN|该user\-day是否处理完成；无事件也写true|
|date / business\_type|STRING / STRING|事件发生日与业务类型分区|

## 3\.5 dws\_evistate\_user\_stat\_day\_di

粒度为business\_type、date、user\_id。直接保存上游已经完成的1日、7日和30日统计特征，不从单日值反推不能合并的窗口指标。

|字段|类型|含义|
|---|---|---|
|user\_id|STRING|用户标识|
|stat\_features|MAP\<STRING,DOUBLE\>|模型实际使用的统计值|
|stat\_as\_of\_time|BIGINT|统计快照覆盖到的最晚Unix秒|
|source\_complete / missing\_reason|BOOLEAN / STRING|区分无值与源数据异常|
|date / business\_type|STRING / STRING|统计日期与业务类型分区|

## 3\.6 dws\_evistate\_user\_content\_day\_di

粒度为business\_type、date、user\_id。文本和图片引用放在同一张内容日表；Hive不保存图片字节，也不保存embedding。

|字段|类型|含义|
|---|---|---|
|user\_id|STRING|用户标识|
|texts|ARRAY\<STRUCT\>|text\_id、text\_content、content\_time、available\_time|
|images|ARRAY\<STRUCT\>|image\_id、image\_uri、content\_time、available\_time|
|raw / selected计数|BIGINT|文本和图片的去重、截断审计|
|source\_complete / missing\_reason|BOOLEAN / MAP|内容源完整性|
|date / business\_type|STRING / STRING|内容发生日与业务类型分区|

## 3\.7 dws\_evistate\_anchor\_day\_cutoff\_di

粒度为business\_type、date、user\_id、as\_of\_time。该表长期保留，用于排查锚点日截断。行为侧只能使用event\_time截断，因为已确认的MVP事件源不提供available\_time；文本和图片仍同时检查content\_time与available\_time。

|字段|类型|含义|
|---|---|---|
|user\_id / as\_of\_time|STRING / BIGINT|用户与UTC Unix秒截止时点|
|history\_start\_day|STRING|30日窗口实际起始日|
|event\_key\_list / event\_time\_list / request\_count\_list|ARRAY|仅保留event\_time早于as\_of\_time的行为事件，三数组按下标对齐|
|stat\_features|MAP\<STRING,DOUBLE\>|前一日已完成的统计快照|
|texts / images|ARRAY\<STRUCT\>|content\_time与available\_time均早于as\_of\_time|
|report\_evidence|ARRAY\<STRUCT\>|同一用户时点的target\_id、report\_reason和source\_record\_id|
|review\_label\_l1 / l2 / l3|STRING / MAP / MAP|人审三级标签|
|is\_redirection / label\_strength|BIGINT / STRING|导流标记与监督强度|
|source\_complete / missing\_reason|BOOLEAN / MAP|排查源数据缺失|
|date / business\_type|STRING / STRING|锚点业务日与业务类型分区|

## 3\.8 ads\_evistate\_model\_input\_di

粒度为business\_type、date、user\_id、as\_of\_time、data\_version。该表是训练加载器唯一读取的Hive入口，包含30日四模态输入、原始监督字段和数据集划分。

|字段|类型|含义|
|---|---|---|
|user\_id / as\_of\_time|STRING / BIGINT|样本唯一键|
|event\_key\_list|ARRAY\<STRING\>|30日行为事件标识|
|event\_time\_list|ARRAY\<BIGINT\>|与event\_key\_list按下标对齐的Unix秒|
|request\_count\_list|ARRAY\<INT\>|与event\_key\_list按下标对齐的请求合并数量|
|stat\_features|MAP\<STRING,DOUBLE\>|模型所需统计特征|
|texts / images|ARRAY\<STRUCT\>|30日去重后的文本和图片引用|
|report\_evidence|ARRAY\<STRUCT\>|举报target、原因和来源记录|
|review\_label\_l1 / l2 / l3|STRING / MAP / MAP|人审原始层级标签|
|is\_redirection / label\_strength|BIGINT / STRING|导流目标与监督强度|
|dataset\_split / data\_version|STRING / STRING|TRAIN、VALID或TEST及数据版本|
|date / business\_type|STRING / STRING|样本业务日与业务类型分区|

# 4\. 表间生产关系

1. 当日人审和举报数据生成dwd\_evistate\_anchor\_increment\_di：人审全量保留；排除同用户人审覆盖的举报后，REPORT按日期与业务稳定随机保留最多5万条锚点。

2. dws\_evistate\_user\_pool\_di由前一日快照与当日锚点合并，但它不再控制事件回填范围。

3. dwd\_evistate\_event\_backfill\_plan\_di直接读取当天锚点和近29日历史锚点，生成待处理的user\_id与evidence\_day；计划阶段不再抽样。

4. 事件任务按evidence\_day单日读取dm\_risk\.dwd\_shark\_tiktok\_antispam\_detail\_hi，构建三条平行数组并写入对应date分区。

5. 统计和内容任务读取各自源表，用户池只用于这两类任务的长期范围管理。

6. 当日锚点按as\_of\_time过滤行为、文本和图片，生成dws\_evistate\_anchor\_day\_cutoff\_di。

7. 历史完整日证据与锚点日截断证据合并，生成ads\_evistate\_model\_input\_di。

# 5\. 序列构造

MVP行为源固定为dm\_risk\.dwd\_shark\_tiktok\_antispam\_detail\_hi。任务只读取user\_id、event和event\_time，event白名单由版本化SQL配置维护。

## 5\.1 请求到事件

按user\_id、event\_time和event排序。同一event的相邻请求时间差不超过5分钟时合并为一个事件，event\_time取组内最早Unix秒，request\_count记录合并请求数。event\_key直接使用event字符串，日表只保存三个按下标对齐的数组。

## 5\.2 日级保存与模型读取

- 日级Hive使用event\_key\_list、event\_time\_list、request\_count\_list三个平行数组，三者长度必须相等。

- 日级保护上限为2048个事件；超限时保留最近事件，写入前恢复时间升序，并将is\_truncated写true。

- Sequence Encoder预训练使用512事件窗口和256事件步长。

- 风险训练单日最多读取256个事件，30日总量最多2048个事件。

- 训练batch按长度分桶并动态补齐，通过attention\_mask屏蔽PAD。

## 5\.3 空日

源分区完整但用户没有行为时，三个数组均写空数组且source\_complete=true；源分区缺失或处理失败时，数组写NULL、source\_complete=false并阻断发布。NO\_EVENT只表示完整空日，不能替代数据缺失。

# 6\. 文本、图片与统计特征

文本按Unicode规范化后的SHA\-256精确去重，保留最早出现记录和重复次数。图片优先按文件哈希去重，没有哈希时按image\_id去重。文本和图片数量上限在最终模型输入阶段执行，默认分别为64条和16张。

统计特征直接读取上游已完成的1日、7日和30日特征。无法从单日值正确合并的指标不得在本任务内近似计算。锚点日暂用D\-1统计快照，stat\_as\_of\_time必须早于as\_of\_time。

# 7\. 建表DDL

下面DDL反映当前已确认接口。所有表的分区字段统一为date与business\_type；行为事件表使用已经创建的三平行数组结构。

```sql
CREATE TABLE IF NOT EXISTS security_dm.dwd_evistate_anchor_increment_di (
  user_id STRING,
  anchor_scope STRING,
  target_id STRING,
  as_of_time BIGINT,
  anchor_source STRING,
  source_record_id STRING,
  report_reason STRING,
  review_label_l1 STRING,
  review_label_l2 MAP<STRING,STRING>,
  review_label_l3 MAP<STRING,STRING>,
  is_redirection BIGINT,
  label_strength STRING,
  text_list ARRAY<STRING>,
  image_list ARRAY<STRING>,
  history_start_day STRING
) PARTITIONED BY (date STRING, business_type STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS security_dm.dws_evistate_user_pool_di (
  user_id STRING,
  history_start_day STRING
) PARTITIONED BY (date STRING, business_type STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS security_dm.dwd_evistate_event_backfill_plan_di (
  user_id STRING,
  evidence_day STRING,
  anchor_source STRING
) PARTITIONED BY (date STRING, business_type STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS security_dm.dws_evistate_user_event_day_di (
  user_id STRING,
  event_key_list ARRAY<STRING>,
  event_time_list ARRAY<BIGINT>,
  request_count_list ARRAY<INT>,
  is_truncated BOOLEAN,
  source_complete BOOLEAN
) PARTITIONED BY (date STRING, business_type STRING)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression'='zstd','ttl'='32');

CREATE TABLE IF NOT EXISTS security_dm.dws_evistate_user_stat_day_di (
  user_id STRING,
  stat_features MAP<STRING,DOUBLE>,
  stat_as_of_time BIGINT,
  source_complete BOOLEAN,
  missing_reason STRING
) PARTITIONED BY (date STRING, business_type STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS security_dm.dws_evistate_user_content_day_di (
  user_id STRING,
  texts ARRAY<STRUCT<text_id:STRING,text_content:STRING,
    content_time:BIGINT,available_time:BIGINT,repeat_count:INT>>,
  images ARRAY<STRUCT<image_id:STRING,image_uri:STRING,
    content_time:BIGINT,available_time:BIGINT,repeat_count:INT>>,
  raw_text_count BIGINT,
  selected_text_count BIGINT,
  raw_image_count BIGINT,
  selected_image_count BIGINT,
  source_complete BOOLEAN,
  missing_reason MAP<STRING,STRING>
) PARTITIONED BY (date STRING, business_type STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS security_dm.dws_evistate_anchor_day_cutoff_di (
  user_id STRING,
  as_of_time BIGINT,
  history_start_day STRING,
  anchor_source STRING,
  source_record_ids ARRAY<STRING>,
  event_key_list ARRAY<STRING>,
  event_time_list ARRAY<BIGINT>,
  request_count_list ARRAY<INT>,
  stat_features MAP<STRING,DOUBLE>,
  texts ARRAY<STRUCT<text_id:STRING,text_content:STRING,
    content_time:BIGINT,available_time:BIGINT,repeat_count:INT>>,
  images ARRAY<STRUCT<image_id:STRING,image_uri:STRING,
    content_time:BIGINT,available_time:BIGINT,repeat_count:INT>>,
  report_evidence ARRAY<STRUCT<target_id:STRING,report_reason:STRING,
    source_record_id:STRING>>,
  review_label_l1 STRING,
  review_label_l2 MAP<STRING,STRING>,
  review_label_l3 MAP<STRING,STRING>,
  is_redirection BIGINT,
  label_strength STRING,
  source_complete BOOLEAN,
  missing_reason MAP<STRING,STRING>,
  data_version STRING
) PARTITIONED BY (date STRING, business_type STRING)
STORED AS PARQUET;

CREATE TABLE IF NOT EXISTS security_dm.ads_evistate_model_input_di (
  user_id STRING,
  as_of_time BIGINT,
  event_key_list ARRAY<STRING>,
  event_time_list ARRAY<BIGINT>,
  request_count_list ARRAY<INT>,
  stat_features MAP<STRING,DOUBLE>,
  texts ARRAY<STRUCT<text_id:STRING,text_content:STRING,content_time:BIGINT>>,
  images ARRAY<STRUCT<image_id:STRING,image_uri:STRING,content_time:BIGINT>>,
  report_evidence ARRAY<STRUCT<target_id:STRING,report_reason:STRING,
    source_record_id:STRING>>,
  review_label_l1 STRING,
  review_label_l2 MAP<STRING,STRING>,
  review_label_l3 MAP<STRING,STRING>,
  is_redirection BIGINT,
  label_strength STRING,
  dataset_split STRING,
  data_version STRING
) PARTITIONED BY (date STRING, business_type STRING)
STORED AS PARQUET;
```

# 8\. 核心取数SQL

## 8\.1 当日新增锚点

Social与Feed使用各自已经确认的源表映射，但必须满足同一组不变量：人审按user\_id保留当天最早可用的一条结果，anchor\_scope写USER、target\_id写NULL、as\_of\_time使用人审结论可用时间；举报按user\_id与target\_id保留当天首次有效举报。当天存在人审时删除该用户全部举报锚点。

```sql
WITH human_review AS (
  SELECT
    user_id,
    'USER' AS anchor_scope,
    CAST(NULL AS STRING) AS target_id,
    review_time_unix AS as_of_time,
    'HUMAN_REVIEW' AS anchor_source,
    source_record_id,
    CAST(NULL AS STRING) AS report_reason,
    review_label_l1,
    review_label_l2,
    review_label_l3,
    is_redirection,
    'STRONG' AS label_strength,
    text_list,
    image_list
  FROM human_review_ranked
  WHERE user_rank=1
),
report_dedup AS (
  SELECT
    user_id,
    'TARGET' AS anchor_scope,
    target_id,
    report_time_unix AS as_of_time,
    'REPORT' AS anchor_source,
    source_record_id,
    report_reason,
    CAST(NULL AS STRING) AS review_label_l1,
    CAST(NULL AS MAP<STRING,STRING>) AS review_label_l2,
    CAST(NULL AS MAP<STRING,STRING>) AS review_label_l3,
    CAST(NULL AS BIGINT) AS is_redirection,
    'WEAK' AS label_strength,
    text_list,
    image_list
  FROM report_ranked
  WHERE target_rank=1
),
report_without_human AS (
  SELECT r.*
  FROM report_dedup r
  LEFT JOIN (SELECT DISTINCT user_id FROM human_review) h
    ON r.user_id=h.user_id
  WHERE h.user_id IS NULL
),
report_sampled AS (
  SELECT *
  FROM (
    SELECT r.*,
      ROW_NUMBER() OVER (
        ORDER BY HASH(CONCAT(r.user_id,r.target_id,'${date}')),
                 r.user_id,r.target_id
      ) AS sample_rank
    FROM report_without_human r
  ) t
  WHERE sample_rank<=50000
),
merged_anchor AS (
  SELECT * FROM human_review
  UNION ALL
  SELECT * FROM report_sampled
)
INSERT OVERWRITE TABLE security_dm.dwd_evistate_anchor_increment_di
PARTITION (date='${date}',business_type='${business_type}')
SELECT
  a.*,
  GREATEST(
    COALESCE(register_day,'${date-29}'),
    '${date-29}'
  ) AS history_start_day
FROM merged_anchor a
LEFT JOIN latest_user_register_day u
  ON a.user_id=u.user_id;
```

## 8\.2 用户池更新

```sql
INSERT OVERWRITE TABLE security_dm.dws_evistate_user_pool_di
PARTITION (date='${date}',business_type='${business_type}')
SELECT user_id,MIN(history_start_day) AS history_start_day
FROM (
  SELECT user_id,history_start_day
  FROM security_dm.dws_evistate_user_pool_di
  WHERE date='${date-1}' AND business_type='${business_type}'
  UNION ALL
  SELECT user_id,history_start_day
  FROM security_dm.dwd_evistate_anchor_increment_di
  WHERE date='${date}' AND business_type='${business_type}'
) t
GROUP BY user_id;
```

用户池可以与事件回填并行执行；事件回填只使用当天锚点和回填计划。

## 8\.3 事件回填计划与单日序列

回填计划直接读取锚点表。首次出现用户从history\_start\_day开始；近29日出现过的用户从最近锚点日下一天开始。锚点表中的REPORT已经完成5万条抽样，计划表必须全量保留当前分区用户。

```sql
WITH current_user_source AS (
  SELECT
    user_id,
    anchor_source,
    GREATEST(MIN(history_start_day),'${date-29}') AS first_allowed_day
  FROM security_dm.dwd_evistate_anchor_increment_di
  WHERE date='${date}'
    AND business_type='${business_type}'
    AND anchor_source IN ('HUMAN_REVIEW','REPORT')
  GROUP BY user_id,anchor_source
),
previous_anchor AS (
  SELECT user_id,MAX(date) AS latest_anchor_day
  FROM security_dm.dwd_evistate_anchor_increment_di
  WHERE date BETWEEN '${date-29}' AND '${date-1}'
    AND business_type='${business_type}'
  GROUP BY user_id
),
user_ranges AS (
  SELECT
    c.user_id,
    c.anchor_source,
    CASE WHEN p.user_id IS NULL THEN c.first_allowed_day
         ELSE GREATEST(c.first_allowed_day,DATE_FORMAT(
           DATE_ADD(TO_DATE(FROM_UNIXTIME(
             UNIX_TIMESTAMP(p.latest_anchor_day,'yyyyMMdd'))),1),
           'yyyyMMdd'))
    END AS backfill_start_day
  FROM current_user_source c
  LEFT JOIN previous_anchor p ON c.user_id=p.user_id
),
required_user_days AS (
  SELECT
    r.user_id,
    DATE_FORMAT(evidence_date,'yyyyMMdd') AS evidence_day,
    r.anchor_source
  FROM user_ranges r
  LATERAL VIEW EXPLODE(SEQUENCE(
    TO_DATE(FROM_UNIXTIME(UNIX_TIMESTAMP(r.backfill_start_day,'yyyyMMdd'))),
    TO_DATE(FROM_UNIXTIME(UNIX_TIMESTAMP('${date}','yyyyMMdd'))),
    INTERVAL 1 DAY
  )) day_list AS evidence_date
  WHERE r.backfill_start_day <= '${date}'
)
INSERT OVERWRITE TABLE security_dm.dwd_evistate_event_backfill_plan_di
PARTITION (date='${date}',business_type='${business_type}')
SELECT DISTINCT user_id,evidence_day,anchor_source
FROM required_user_days;
```

事件任务文件按D\-29到D顺序执行30个单日块，每个块只读取一个源分区。目标用户来自计划表中对应的evidence\_day，不使用用户池，也不使用30日BETWEEN直接扫描原始明细。

```sql
WITH planned_users AS (
  SELECT DISTINCT user_id
  FROM security_dm.dwd_evistate_event_backfill_plan_di
  WHERE date='${date}'
    AND business_type='${business_type}'
    AND evidence_day='${evidence_day}'
),
completed_users AS (
  SELECT DISTINCT user_id
  FROM security_dm.dws_evistate_user_event_day_di
  WHERE date='${evidence_day}'
    AND business_type='${business_type}'
    AND source_complete=TRUE
),
missing_users AS (
  SELECT p.user_id
  FROM planned_users p
  LEFT JOIN completed_users c ON p.user_id=c.user_id
  WHERE c.user_id IS NULL
),
raw_events AS (
  SELECT
    p.user_id,
    CAST(r.event AS STRING) AS event_key,
    CAST(r.event_time AS BIGINT) AS event_time
  FROM missing_users p
  JOIN dm_risk.dwd_shark_tiktok_antispam_detail_hi r
    ON p.user_id=CAST(r.user_id AS STRING)
  WHERE r.date='${evidence_day}'
    AND r.event_time IS NOT NULL
    AND r.event IN (${event_whitelist})
),
ordered_events AS (
  SELECT
    user_id,event_key,event_time,
    LAG(event_time) OVER (
      PARTITION BY user_id,event_key ORDER BY event_time
    ) AS previous_event_time
  FROM raw_events
),
event_boundaries AS (
  SELECT
    user_id,event_key,event_time,
    CASE WHEN previous_event_time IS NULL
           OR event_time-previous_event_time > 300
         THEN 1 ELSE 0 END AS group_start
  FROM ordered_events
),
request_groups AS (
  SELECT
    user_id,event_key,event_time,
    SUM(group_start) OVER (
      PARTITION BY user_id,event_key ORDER BY event_time
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS request_group
  FROM event_boundaries
),
merged_events AS (
  SELECT
    user_id,event_key,
    MIN(event_time) AS event_time,
    CAST(COUNT(1) AS INT) AS request_count
  FROM request_groups
  GROUP BY user_id,event_key,request_group
),
ranked_events AS (
  SELECT
    user_id,event_key,event_time,request_count,
    ROW_NUMBER() OVER (
      PARTITION BY user_id ORDER BY event_time DESC,event_key DESC
    ) AS recent_rank,
    COUNT(1) OVER (PARTITION BY user_id) AS merged_event_count
  FROM merged_events
),
event_aggregate AS (
  SELECT
    user_id,
    SORT_ARRAY(COLLECT_LIST(NAMED_STRUCT(
      'event_time',event_time,
      'event_key',event_key,
      'request_count',request_count
    ))) AS events,
    MAX(merged_event_count) > 2048 AS is_truncated
  FROM ranked_events
  WHERE recent_rank <= 2048
  GROUP BY user_id
),
sequence_result AS (
  SELECT
    m.user_id,
    COALESCE(TRANSFORM(a.events,x -> x.event_key),
      CAST(ARRAY() AS ARRAY<STRING>)) AS event_key_list,
    COALESCE(TRANSFORM(a.events,x -> x.event_time),
      CAST(ARRAY() AS ARRAY<BIGINT>)) AS event_time_list,
    COALESCE(TRANSFORM(a.events,x -> x.request_count),
      CAST(ARRAY() AS ARRAY<INT>)) AS request_count_list,
    COALESCE(a.is_truncated,FALSE) AS is_truncated
  FROM missing_users m
  LEFT JOIN event_aggregate a ON m.user_id=a.user_id
)
INSERT INTO TABLE security_dm.dws_evistate_user_event_day_di
PARTITION (date='${evidence_day}',business_type='${business_type}')
SELECT
  user_id,
  event_key_list,
  event_time_list,
  request_count_list,
  is_truncated,
  TRUE AS source_complete
FROM sequence_result;
```

三个数组必须在同一次有序聚合中生成。无事件用户也要写入三个空数组；只有源分区完成后才能写source\_complete=true。

## 8\.4 文本与图片去重

```sql
-- 文本按规范化内容哈希去重，保留最早记录。
ROW_NUMBER() OVER (
  PARTITION BY user_id,date,SHA2(normalized_text,256)
  ORDER BY content_time,text_id
) AS text_rank;

-- 图片优先按文件哈希去重，没有哈希时使用image_id。
ROW_NUMBER() OVER (
  PARTITION BY user_id,date,COALESCE(file_hash,image_id)
  ORDER BY content_time,image_id
) AS image_rank;
```

## 8\.5 锚点日截断

行为事件表没有available\_time，因此锚点日按event\_time严格截断。文本和图片仍要求content\_time与available\_time都早于as\_of\_time。统计特征读取锚点前一日已完成快照。

```sql
-- 三个数组先按下标展开，再用同一个条件过滤，最后重新按时间聚合。
SELECT
  a.user_id,
  a.as_of_time,
  e.event_key_list[pos] AS event_key,
  e.event_time_list[pos] AS event_time,
  e.request_count_list[pos] AS request_count
FROM security_dm.dwd_evistate_anchor_increment_di a
JOIN security_dm.dws_evistate_user_event_day_di e
  ON a.user_id=e.user_id
 AND e.date=a.date
 AND e.business_type=a.business_type
LATERAL VIEW POSEXPLODE(e.event_key_list) p AS pos,event_key
WHERE a.date='${date}'
  AND a.business_type='${business_type}'
  AND e.event_time_list[pos]<a.as_of_time;
```

## 8\.6 最终30日组装

完整历史日读取三个日级证据表，锚点日读取截断表。事件平行数组在最终表中仍按同一索引对齐；整窗最多保留2048个事件，文本64条，图片16张。同一user\_id与as\_of\_time存在多个举报target时只输出一行，并把target\_id、report\_reason和source\_record\_id收敛到report\_evidence数组。

```sql
SELECT
  user_id,
  as_of_time,
  SORT_ARRAY(COLLECT_LIST(NAMED_STRUCT(
    'target_id',target_id,
    'report_reason',report_reason,
    'source_record_id',source_record_id
  ))) AS report_evidence
FROM security_dm.dwd_evistate_anchor_increment_di
WHERE date='${date}'
  AND business_type='${business_type}'
  AND anchor_source='REPORT'
GROUP BY user_id,as_of_time;
```

# 9\. Sequence Encoder实现与训练指导

Hive保存真实变长平行数组，不补PAD。训练加载器从event\_key\_list、event\_time\_list和request\_count\_list生成event\_token\_ids、time\_gap\_bucket\_ids、request\_count\_bucket\_ids、day\_offset\_ids、position\_ids和attention\_mask。user\_id和source\_record\_id只用于追溯，不作为模型特征。

预训练把用户连续事件流切成长度512、步长256的窗口；风险训练按自然日编码，单日最多256个事件，30日最多2048个事件。每个自然日由Sequence Encoder输出固定4个行为Token，再与统计、文本和图片Token融合。

## 9\.1 首版实现决策

**实现边界**：首版只实现行为 Sequence Encoder，不在同一模块内加入统计、文本、图片、StateUpdater 或风险分类头。Encoder 接收预测时点前的事件字段，输出固定 4 个行为 Token；后续状态模型默认冻结该 Encoder，再训练 Projector、StateUpdater 和 Detector。

首版采用字段嵌入求和、4 层双向 Transformer 和 4 个可学习查询 Token。双向注意力只在已经通过 as\_of\_time 截断的历史前缀内部工作，不读取预测时点后的事件。模型词表键直接使用 Hive 中的 event\_key；event\_key、event\_time 和 request\_count 三个数组必须按下标严格对齐。

|接口|张量形状|约束|
|---|---|---|
|event\_token\_ids|\[B,L\]|0—4保留给PAD、UNK、MASK、NO\_EVENT、MISSING\_DATA；真实事件从5开始|
|辅助字段|\[B,L\]|time\_gap、request\_count、day\_offset与position按事件对齐|
|attention\_mask|\[B,L\]|Hive不补PAD；只在collator内动态补齐|
|behavior\_tokens|\[B,4,256\]|固定4个日级行为Token，供后续状态模型使用|
|event\_logits|\[B,L,V\]|仅用于Sequence预训练的masked\-event目标|

## 9\.2 首版代码

下面代码是一份单文件参考实现，对应后续代码目录中的dataset、collator、model和loss四个模块。当前文档版本已经完成Python语法检查；运行时前向和反向必须在安装PyTorch的训练环境内执行。

```python
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


PAD_ID = 0
UNK_ID = 1
MASK_ID = 2
NO_EVENT_ID = 3
MISSING_DATA_ID = 4
FIRST_EVENT_ID = 5
IGNORE_INDEX = -100


@dataclass(frozen=True)
class SequenceConfig:
    event_vocab_size: int
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 512
    num_behavior_tokens: int = 4
    time_gap_buckets: int = 32
    request_count_buckets: int = 16
    day_offset_buckets: int = 31


def _to_epoch_seconds(value: Any) -> int:
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    dt = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _log_bucket(value: int, bucket_count: int) -> int:
    if value <= 0:
        return 0
    return min(int(math.log2(value)) + 1, bucket_count - 1)


class SequenceCollator:
    """Convert ads_evistate_model_input_di rows into padded model tensors."""

    def __init__(
        self,
        config: SequenceConfig,
        event_vocab: Mapping[str, int],
        mask_probability: float = 0.15,
        training: bool = True,
    ) -> None:
        self.config = config
        self.event_vocab = event_vocab
        self.mask_probability = mask_probability
        self.training = training

    def _build_one(self, row: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if row.get("source_complete") is False:
            raise ValueError("source_complete=false must be blocked before training")

        cutoff = _to_epoch_seconds(row["as_of_time"])
        event_keys = list(row.get("event_key_list") or [])
        event_times = list(row.get("event_time_list") or [])
        request_counts = list(row.get("request_count_list") or [])
        lengths = {len(event_keys), len(event_times), len(request_counts)}
        if len(lengths) != 1:
            raise ValueError("event parallel arrays must have the same length")

        events = sorted(
            zip(event_times, event_keys, request_counts),
            key=lambda item: (_to_epoch_seconds(item[0]), str(item[1])),
        )
        for event_time, _, _ in events:
            if _to_epoch_seconds(event_time) >= cutoff:
                raise ValueError("event_time must be before as_of_time")

        events = events[-self.config.max_seq_len :]
        if not events:
            return {
                "event_token_ids": torch.tensor([NO_EVENT_ID], dtype=torch.long),
                "time_gap_bucket_ids": torch.tensor([0], dtype=torch.long),
                "request_count_bucket_ids": torch.tensor([0], dtype=torch.long),
                "day_offset_ids": torch.tensor([0], dtype=torch.long),
                "position_ids": torch.tensor([0], dtype=torch.long),
                "attention_mask": torch.tensor([1], dtype=torch.long),
                "mlm_labels": torch.tensor([IGNORE_INDEX], dtype=torch.long),
            }

        event_ids: list[int] = []
        gap_ids: list[int] = []
        count_ids: list[int] = []
        day_ids: list[int] = []
        previous_time: int | None = None

        for raw_time, event_key, raw_count in events:
            event_time = _to_epoch_seconds(raw_time)
            gap_minutes = 0 if previous_time is None else (event_time - previous_time) // 60
            previous_time = event_time
            request_count = max(int(raw_count or 1), 1)
            day_offset = min(max((cutoff - event_time) // 86400, 0), 30)

            event_ids.append(self.event_vocab.get(str(event_key), UNK_ID))
            gap_ids.append(_log_bucket(gap_minutes, self.config.time_gap_buckets))
            count_ids.append(
                _log_bucket(request_count, self.config.request_count_buckets)
            )
            day_ids.append(day_offset)

        input_ids = torch.tensor(event_ids, dtype=torch.long)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        if self.training:
            eligible = input_ids >= FIRST_EVENT_ID
            masked = (torch.rand(input_ids.shape) < self.mask_probability) & eligible
            if eligible.any() and not masked.any():
                first_index = torch.nonzero(eligible, as_tuple=False)[0, 0]
                masked[first_index] = True
            labels[masked] = input_ids[masked]
            input_ids[masked] = MASK_ID

        length = len(event_ids)
        return {
            "event_token_ids": input_ids,
            "time_gap_bucket_ids": torch.tensor(gap_ids, dtype=torch.long),
            "request_count_bucket_ids": torch.tensor(count_ids, dtype=torch.long),
            "day_offset_ids": torch.tensor(day_ids, dtype=torch.long),
            "position_ids": torch.arange(length, dtype=torch.long),
            "attention_mask": torch.ones(length, dtype=torch.long),
            "mlm_labels": labels,
        }

    @staticmethod
    def _pad(values: Sequence[torch.Tensor], fill_value: int) -> torch.Tensor:
        max_length = max(value.numel() for value in values)
        output = values[0].new_full((len(values), max_length), fill_value)
        for index, value in enumerate(values):
            output[index, : value.numel()] = value
        return output

    def __call__(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        samples = [self._build_one(row) for row in rows]
        batch: dict[str, torch.Tensor] = {}
        for key in samples[0]:
            fill = IGNORE_INDEX if key == "mlm_labels" else 0
            batch[key] = self._pad([sample[key] for sample in samples], fill)
        return batch


class EventSequenceEncoder(nn.Module):
    def __init__(self, config: SequenceConfig) -> None:
        super().__init__()
        self.config = config
        self.event_embedding = nn.Embedding(
            config.event_vocab_size, config.d_model, padding_idx=PAD_ID
        )
        self.gap_embedding = nn.Embedding(config.time_gap_buckets, config.d_model)
        self.count_embedding = nn.Embedding(
            config.request_count_buckets, config.d_model
        )
        self.day_embedding = nn.Embedding(config.day_offset_buckets, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.input_norm = nn.LayerNorm(config.d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)
        self.behavior_queries = nn.Parameter(
            torch.randn(config.num_behavior_tokens, config.d_model) * 0.02
        )
        self.readout = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(config.d_model)
        self.mlm_head = nn.Linear(config.d_model, config.event_vocab_size)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hidden = (
            self.event_embedding(batch["event_token_ids"])
            + self.gap_embedding(batch["time_gap_bucket_ids"])
            + self.count_embedding(batch["request_count_bucket_ids"])
            + self.day_embedding(batch["day_offset_ids"])
            + self.position_embedding(batch["position_ids"])
        )
        hidden = self.input_norm(hidden)
        padding_mask = batch["attention_mask"] == 0
        hidden = self.encoder(hidden, src_key_padding_mask=padding_mask)

        queries = self.behavior_queries.unsqueeze(0).expand(hidden.size(0), -1, -1)
        behavior_tokens, _ = self.readout(
            queries,
            hidden,
            hidden,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        return {
            "behavior_tokens": self.output_norm(behavior_tokens),
            "event_logits": self.mlm_head(hidden),
        }


def masked_event_loss(
    event_logits: torch.Tensor, mlm_labels: torch.Tensor
) -> torch.Tensor:
    if not (mlm_labels != IGNORE_INDEX).any():
        return event_logits.sum() * 0.0
    return F.cross_entropy(
        event_logits.reshape(-1, event_logits.size(-1)),
        mlm_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def smoke_step(model: EventSequenceEncoder, batch: Mapping[str, torch.Tensor]) -> float:
    model.train()
    outputs = model(batch)
    loss = masked_event_loss(outputs["event_logits"], batch["mlm_labels"])
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss: {loss.item()}")
    loss.backward()
    expected_shape = (
        batch["event_token_ids"].size(0),
        model.config.num_behavior_tokens,
        model.config.d_model,
    )
    if tuple(outputs["behavior_tokens"].shape) != expected_shape:
        raise AssertionError(
            f"behavior token shape mismatch: {outputs['behavior_tokens'].shape}"
        )
    return float(loss.detach())

```

## 9\.3 数据与词表准备

1. 只从TRAIN分区拟合event\_vocab。VALID、TEST中的新事件统一映射为UNK，不能回看测试集扩词表。

2. 词表键固定为event\_key；词表文件必须与data\_version、源码commit和训练run\_id绑定。

3. Sequence预训练按用户连续事件流构造512事件窗口、256事件步长；构窗必须发生在用户和时间切分之后。

4. 风险训练按自然日调用同一Encoder：单日最多256事件，30日合计最多2048事件；超限时保留最近事件后恢复时间升序。

5. 三个事件数组长度不一致、event\_time不早于as\_of\_time或source\_complete=false时直接失败，不把缺失伪装成NO\_EVENT。

```yaml
model:
  d_model: 256
  n_heads: 8
  n_layers: 4
  dim_feedforward: 1024
  num_behavior_tokens: 4
  max_seq_len: 512
data:
  pretrain_window: 512
  pretrain_stride: 256
  risk_max_events_per_day: 256
  risk_max_events_30d: 2048
  mask_probability: 0.15
train:
  optimizer: adamw
  learning_rate: 3.0e-4
  weight_decay: 0.01
  warmup_ratio: 0.03
  max_grad_norm: 1.0
  precision: bf16
  early_stop_metric: valid_masked_event_loss
  early_stop_patience: 3

```

## 9\.4 训练指导

### 9\.4\.1 阶段A：单batch冒烟

先使用1000名锚点用户的一天数据运行一个batch。成功条件是：4个行为Token形状稳定、loss有限、反向传播完成、PAD位置不参与注意力、空日只生成NO\_EVENT、任何越过as\_of\_time的事件都会触发失败。冒烟失败时不得启动全量预训练。

### 9\.4\.2 阶段B：行为序列预训练

在TRAIN用户的未标注事件窗口上优化masked\-event交叉熵。默认mask比例15%，模型从头训练，使用AdamW、学习率3e\-4、权重衰减0\.01、3% warmup、余弦衰减和梯度裁剪1\.0。以VALID masked\-event loss早停；先跑1%样本确认吞吐和收敛，再扩至全量。

首版不要同时加入下一事件、时间间隔等多个辅助头。只有masked\-event基线稳定后，才以单变量实验加入time\-gap辅助损失，并要求下游风险指标也同步改善。

### 9\.4\.3 阶段C：30日风险训练

Sequence Encoder先冻结，每个自然日输出4个行为Token，30日最多形成120个行为Token。状态模型从第1日重新展开，前7日只做burn\-in，第8—30日计算风险与下一日表示目标；batch之间不读取线上隐藏状态，也不跨batch继承计算图。

首轮只训练Projector、StateUpdater和Detector；头部学习率可从1e\-3起步。若冻结Encoder明显欠拟合，再以消融方式只解冻最后1—2层，并使用不高于3e\-5的学习率。举报弱监督只进入TRAIN；VALID和TEST只使用人审强监督样本。

```bash
# 1. 语法与依赖检查
python -m py_compile sequence_encoder_mvp.py

# 2. 训练环境内先跑单 batch；失败时不要启动全量任务
python train_sequence.py --config configs/sequence_mvp.yaml --max_steps 1

# 3. 通过后启动序列预训练
python train_sequence.py --config configs/sequence_mvp.yaml

# 4. 固定同一 checkpoint，进入 30 日状态模型训练
python train_state.py --sequence_ckpt outputs/sequence/best.pt --burn_in_days 7

```

## 9\.5 损失、监控与验收

Sequence预训练只优化masked\-event loss。状态模型沿用历史方案的联合目标：风险监督、下一日表示预测和无变化日稳定约束；三类损失分阶段打开，不在第一次训练中同时调权重。

|门禁|必须报告|通过标准|
|---|---|---|
|数据安全|越界事件数、source\_complete失败数、跨split用户数|三项均为0|
|词表质量|UNK率、低频事件覆盖、词表版本|VALID与TEST的UNK率按业务类型可解释且无异常跃升|
|容量|P50/P95长度、512与2048截断率、空日率|按business\_type和label\_strength分别报告|
|预训练|train/valid loss、吞吐、峰值显存、梯度范数|valid loss稳定优于事件频率基线，连续3次评估无改善则停止|
|下游有效性|PR\-AUC、ROC\-AUC、Brier、顺序置乱与长度消融|相对最强结构化基线的增益可复现；置乱顺序后性能应下降|
|可回退性|checkpoint、event\_vocab、config、data\_version、run\_id|五项能够一一对应并从HDFS快照重放|

## 9\.6 已知边界与下一步

- 当前代码没有包含分布式训练、checkpoint保存、指标上报和Parquet DataLoader；这些属于接入训练框架后的第二批代码。

- MISSING\_DATA保留为诊断语义，但可发布训练集不应出现该Token；source\_complete=false必须在数据门禁处失败。

- 4个行为Token暂时不预设可解释语义。只有加入显式槽位监督或稳定的注意力约束后，才能把单个Token命名为特定风险维度。

- 下一批代码优先补train\_sequence\.py、Parquet IterableDataset、checkpoint与离线评估，再接StateUpdater；不要先引入文本、图片或关系模态。

设计上下文可回看[EviState技术方案](https://bytedance.my.larkoffice.com/docx/EGtRdPlDWoyBqaxWfRrmvCTmyEb)和[Qwen事件序列分类PoC](https://bytedance.my.larkoffice.com/docx/VYszdBFngoxwO7xPKRxmnMWUyHh)。前者负责状态更新与联合训练边界，后者提供事件序列基线、时间切分和消融纪律。

# 10\. 空值与缺失值

|场景|保存规则|
|---|---|
|源数据完整但没有活动|数组写空数组，计数写0，source\_complete=true|
|源分区未完成或读取失败|字段写NULL，source\_complete=false，记录missing\_reason并阻断发布|
|数值无法计算|写NULL，不使用\-1、0或极小值代替|
|文本清洗后为空|不生成文本元素，不保存空字符串或字符串null|
|图片缺失|不生成图片元素；缺图不删除用户样本|
|时间未知|写NULL并阻断进入模型输入，不用1970年时间代替|

# 11\. 定时SQL与Agent分工

|环节|执行主体|职责|
|---|---|---|
|T01 当日锚点|定时SQL|人审按用户全量保留；排除人审覆盖后，REPORT稳定抽样最多5万条|
|T02 用户池|定时SQL|维护统计和内容任务使用的长期候选用户快照；不作为事件回填上游|
|T03 回填计划|定时SQL|直接从当天及近29日锚点生成user\_id、evidence\_day、anchor\_source，不再次抽样|
|T04 事件30日回填|定时SQL|按D\-29到D顺序执行30个单日块，只读取dm\_risk\.dwd\_shark\_tiktok\_antispam\_detail\_hi对应date分区|
|T05 覆盖门禁|定时SQL|核对计划中的user\-day均已写入，三个事件数组长度一致且无重复user\-day|
|T06 锚点日截断|定时SQL|行为按event\_time过滤；文本图片按content\_time与available\_time过滤|
|统计和内容日表|定时SQL|读取各自源表，执行30日范围、去重、数量上限和完整性检查|
|T07 最终模型输入|定时SQL|组装30日证据、原始标签、dataset\_split和data\_version|
|事件白名单与版本|Agent|维护event过滤清单、渲染单日任务、记录SQL版本，失败时停止发布|
|图片材料化与HDFS发布|Agent|下载图片、校验SHA、生成分片和训练Manifest|
|训练冒烟|Agent|验证平行数组加载、四模态单batch前向、loss和反向传播|

# 12\. 质量门禁

- 七张核心表与事件回填计划表的business\_type只能是social或feed，分区字段统一使用date。

- HUMAN\_REVIEW必须满足anchor\_scope=USER、target\_id为空、is\_redirection为0或1；同一用户当天最多保留一条。

- REPORT必须满足anchor\_scope=TARGET、target\_id非空；同一user\_id与target\_id当天最多保留一条。

- 同一用户当天存在HUMAN\_REVIEW时不得再出现REPORT；完成排除和去重后，REPORT每个date与business\_type最多5万条。

- 人审记录必须保留三级标签和is\_redirection，report\_reason为空；举报记录的report\_reason非空，人审字段为空。

- 回填计划覆盖当天锚点中的全部用户，计划阶段不得再次抽样；同一user\_id与evidence\_day只能出现一条。

- event\_key\_list、event\_time\_list、request\_count\_list长度必须相等；event\_time\_list按升序排列，request\_count均大于0。

- 锚点日行为事件的event\_time必须早于as\_of\_time；文本和图片的content\_time与available\_time必须同时早于as\_of\_time。

- source\_complete=false的user\-day不得写入可发布训练集；完整空日必须写三个空数组和source\_complete=true。

- 最终输入表不得出现同一user\_id、as\_of\_time重复记录；REPORT弱监督样本只能进入TRAIN。

- 同一user\_id不得跨TRAIN、VALID和TEST；事件、文本和图片截断率按业务类型和标签来源分别报告。

```sql
-- 锚点粒度或来源字段不一致。
SELECT user_id,target_id,as_of_time,anchor_source
FROM security_dm.dwd_evistate_anchor_increment_di
WHERE date='${date}'
  AND business_type='${business_type}'
  AND (
    (anchor_source='HUMAN_REVIEW' AND (
      anchor_scope<>'USER' OR target_id IS NOT NULL OR
      report_reason IS NOT NULL OR review_label_l1 IS NULL OR
      review_label_l2 IS NULL OR review_label_l3 IS NULL OR
      is_redirection NOT IN (0,1) OR label_strength<>'STRONG'
    )) OR
    (anchor_source='REPORT' AND (
      anchor_scope<>'TARGET' OR target_id IS NULL OR
      report_reason IS NULL OR review_label_l1 IS NOT NULL OR
      review_label_l2 IS NOT NULL OR review_label_l3 IS NOT NULL OR
      is_redirection IS NOT NULL OR label_strength<>'WEAK'
    ))
  );

-- 三个平行数组长度不一致。
SELECT user_id,date
FROM security_dm.dws_evistate_user_event_day_di
WHERE date BETWEEN '${date-29}' AND '${date}'
  AND business_type='${business_type}'
  AND (
    SIZE(event_key_list)<>SIZE(event_time_list) OR
    SIZE(event_key_list)<>SIZE(request_count_list)
  );

-- 回填计划缺少对应user-day结果。
SELECT p.user_id,p.evidence_day
FROM security_dm.dwd_evistate_event_backfill_plan_di p
LEFT JOIN security_dm.dws_evistate_user_event_day_di e
  ON p.user_id=e.user_id
 AND p.evidence_day=e.date
 AND p.business_type=e.business_type
WHERE p.date='${date}'
  AND p.business_type='${business_type}'
  AND (e.user_id IS NULL OR e.source_complete<>TRUE);

-- 锚点日行为越过预测时点。
SELECT user_id,as_of_time,pos,event_time_list[pos] AS event_time
FROM security_dm.dws_evistate_anchor_day_cutoff_di
LATERAL VIEW POSEXPLODE(event_time_list) p AS pos,event_time
WHERE date='${date}'
  AND business_type='${business_type}'
  AND event_time_list[pos]>=as_of_time;

-- 最终输入主键重复。
SELECT user_id,as_of_time,COUNT(*) AS row_count
FROM security_dm.ads_evistate_model_input_di
WHERE date='${date}' AND business_type='${business_type}'
GROUP BY user_id,as_of_time
HAVING COUNT(*)>1;
```

# 13\. HDFS训练快照

Agent只从ads\_evistate\_model\_input\_di读取最终样本。Parquet一行对应一个user\_id与as\_of\_time；图片字节写入tar分片，Hive和Parquet只保存图片索引。embedding由训练过程调用Qwen3\-VL生成，可在单次训练目录缓存，但不回写Hive。

```text
releases/business_type=${business_type}/${data_version}/
  records/split=train/part-*.parquet
  records/split=valid/part-*.parquet
  records/split=test/part-*.parquet
  images/shard-*.tar
  image_index/part-*.parquet
  meta/dataset_manifest.json
  meta/schema.json
  meta/quality_report.json
  meta/files.sha256
  _SUCCESS
```

# 14\. 开发顺序与验收

1. 确认举报、人审、注册、统计、文本和图片源表字段；行为事件源固定为dm\_risk\.dwd\_shark\_tiktok\_antispam\_detail\_hi的user\_id、event与event\_time。

2. 创建或核对七张核心表与事件回填计划表，先用1000名锚点用户跑通一天。

3. 逐条回查50个样本，核对人审USER粒度、举报TARGET粒度、REPORT 5万抽样和时间截断。

4. 执行首次用户30日回填，核对计划date、evidence\_day与事件表date没有混用，并确认三个事件数组严格对齐。

5. 生成HDFS训练快照，完成SHA回读校验。

6. 完成四模态单batch前向和反向传播后冻结data\_version。

**MVP完成条件**：七张核心Hive表和事件回填计划表可按date、business\_type稳定重建；模型输入中不存在预测时点之后的数据；锚点截断记录能追溯到原始人审或举报记录；HDFS快照可被训练加载器读取并完成四模态单batch训练。
