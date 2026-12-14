-- Read-only report metrics. User executes; this file does not write any table.
-- Decision dates: 20260923-20261022; source release: evistate_timefix_v1.
-- Each decision independently uses UTC D-6 through cutoff. No recurrence,
-- burn-in, seven-day Driver intersection, or claim of validated 44 statistics.
-- Metadata checked in SG on 2026-10-26. Counts are observations, not freeze gates.
-- For the minimum sample, change ALL FIVE branch date predicates to
-- date = '20261004', and the driver_details predicate likewise; parse again.
-- Only after reviewing that sample should the user run this exact 30-day file.
SET spark.sql.session.timeZone=UTC;

WITH feature_rows AS (
    SELECT date AS date, business_type AS business_type,
           CAST(user_id AS STRING) AS user_id,
           CAST(as_of_time AS BIGINT) AS as_of_time,
           data_version AS data_version, 'ANCHOR' AS modality,
           1 AS payload_present, CAST(NULL AS BIGINT) AS raw_count,
           CAST(NULL AS BIGINT) AS selected_count, CAST(NULL AS BIGINT) AS cap,
           CAST(NULL AS INT) AS cap_count_invalid,
           CAST(NULL AS INT) AS behavior_time_invalid
    FROM security_dm.dim_evistate_mvp_user_di
    WHERE date BETWEEN '20260923' AND '20261022'
      AND business_type IN ('COMMENT', 'FEED')
      AND data_version = 'evistate_timefix_v1'
    UNION ALL
    SELECT date AS date, business_type AS business_type,
           CAST(user_id AS STRING) AS user_id,
           CAST(as_of_time AS BIGINT) AS as_of_time,
           data_version AS data_version, 'BEHAVIOR' AS modality,
           CASE WHEN SIZE(event_ids) > 0 THEN 1 ELSE 0 END AS payload_present,
           CAST(raw_event_count AS BIGINT) AS raw_count,
           CAST(selected_event_count AS BIGINT) AS selected_count,
           CAST(512 AS BIGINT) AS cap,
           CASE WHEN raw_event_count IS NULL OR selected_event_count IS NULL
                      OR raw_event_count < 0 OR selected_event_count < 0
                      OR selected_event_count > raw_event_count
                      OR selected_event_count <> LEAST(raw_event_count, 512)
                      OR is_truncated IS NULL
                      OR is_truncated <> (raw_event_count > 512)
                      OR (selected_event_count > 0 AND
                          (event_ids IS NULL OR event_names IS NULL
                           OR event_times IS NULL OR available_times IS NULL
                           OR request_counts IS NULL
                           OR SIZE(event_ids) <> selected_event_count
                           OR SIZE(event_names) <> selected_event_count
                           OR SIZE(event_times) <> selected_event_count
                           OR SIZE(available_times) <> selected_event_count
                           OR SIZE(request_counts) <> selected_event_count))
                      OR (selected_event_count = 0 AND
                          (SIZE(event_ids) > 0 OR SIZE(event_names) > 0
                           OR SIZE(event_times) > 0 OR SIZE(available_times) > 0
                           OR SIZE(request_counts) > 0))
                THEN 1 ELSE 0 END AS cap_count_invalid,
           CASE WHEN ARRAY_MAX(event_times) > as_of_time
                      OR ARRAY_MAX(available_times) > as_of_time
                      OR ARRAY_MIN(event_times) < UNIX_TIMESTAMP(
                          DATE_FORMAT(DATE_SUB(TO_DATE(FROM_UNIXTIME(
                              UNIX_TIMESTAMP(date, 'yyyyMMdd'))), 6), 'yyyyMMdd'),
                          'yyyyMMdd')
                THEN 1 ELSE 0 END AS behavior_time_invalid
    FROM security_dm.dws_evistate_mvp_user_sequence_di_v2
    WHERE date BETWEEN '20260923' AND '20261022'
      AND business_type IN ('COMMENT', 'FEED')
      AND data_version = 'evistate_timefix_v1'
    UNION ALL
    SELECT date AS date, business_type AS business_type,
           CAST(user_id AS STRING) AS user_id,
           CAST(as_of_time AS BIGINT) AS as_of_time,
           data_version AS data_version, 'STATISTICS' AS modality,
           CASE WHEN behavior_missing_flag = 0 THEN 1 ELSE 0 END AS payload_present,
           CAST(NULL AS BIGINT) AS raw_count,
           CAST(NULL AS BIGINT) AS selected_count, CAST(NULL AS BIGINT) AS cap,
           CAST(NULL AS INT) AS cap_count_invalid,
           CAST(NULL AS INT) AS behavior_time_invalid
    FROM security_dm.dws_evistate_mvp_user_stat_feature_di_v2
    WHERE date BETWEEN '20260923' AND '20261022'
      AND business_type IN ('COMMENT', 'FEED')
      AND data_version = 'evistate_timefix_v1'
    UNION ALL
    SELECT date AS date, business_type AS business_type,
           CAST(user_id AS STRING) AS user_id,
           CAST(as_of_time AS BIGINT) AS as_of_time,
           data_version AS data_version, 'TEXT' AS modality,
           CASE WHEN SIZE(report_comment_texts) > 0 OR SIZE(post_comment_texts) > 0
                      OR SIZE(report_title_texts) > 0 OR SIZE(post_title_texts) > 0
                      OR SIZE(report_video_ocr_texts) > 0 OR SIZE(post_video_ocr_texts) > 0
                      OR SIZE(report_video_asr_texts) > 0 OR SIZE(post_video_asr_texts) > 0
                THEN 1 ELSE 0 END AS payload_present,
           CAST(raw_content_count AS BIGINT) AS raw_count,
           CAST(selected_content_count AS BIGINT) AS selected_count,
           CAST(32 AS BIGINT) AS cap,
           CASE WHEN raw_content_count IS NULL OR selected_content_count IS NULL
                      OR raw_content_count < 0 OR selected_content_count < 0
                      OR selected_content_count <> LEAST(raw_content_count, 32)
                      OR GREATEST(COALESCE(SIZE(report_content_ids), 0), 0)
                         + GREATEST(COALESCE(SIZE(post_content_ids), 0), 0) <> selected_content_count
                      OR is_truncated IS NULL
                      OR is_truncated <> (raw_content_count > 32)
                THEN 1 ELSE 0 END AS cap_count_invalid,
           CAST(NULL AS INT) AS behavior_time_invalid
    FROM security_dm.dws_evistate_mvp_user_text_di_v2
    WHERE date BETWEEN '20260923' AND '20261022'
      AND business_type IN ('COMMENT', 'FEED')
      AND data_version = 'evistate_timefix_v1'
    UNION ALL
    SELECT date AS date, business_type AS business_type,
           CAST(user_id AS STRING) AS user_id,
           CAST(as_of_time AS BIGINT) AS as_of_time,
           data_version AS data_version, 'IMAGE' AS modality,
           CASE WHEN selected_image_count > 0 THEN 1 ELSE 0 END AS payload_present,
           CAST(raw_content_count AS BIGINT) AS raw_count,
           CAST(selected_content_count AS BIGINT) AS selected_count,
           CAST(16 AS BIGINT) AS cap,
           CASE WHEN raw_content_count IS NULL OR selected_content_count IS NULL
                      OR raw_content_count < 0 OR selected_content_count < 0
                      OR selected_content_count <> LEAST(raw_content_count, 16)
                      OR (business_type = 'COMMENT' AND
                          GREATEST(COALESCE(SIZE(report_comment_id_list), 0), 0)
                          + GREATEST(COALESCE(SIZE(post_comment_id_list), 0), 0) <> selected_content_count)
                      OR (business_type = 'FEED' AND
                          GREATEST(COALESCE(SIZE(report_video_id_list), 0), 0)
                          + GREATEST(COALESCE(SIZE(post_video_id_list), 0), 0)
                          + GREATEST(COALESCE(SIZE(report_photomode_item_id_list), 0), 0)
                          + GREATEST(COALESCE(SIZE(post_photomode_item_id_list), 0), 0) <> selected_content_count)
                      OR is_truncated IS NULL
                      OR is_truncated <> (raw_content_count > 16)
                THEN 1 ELSE 0 END AS cap_count_invalid,
           CAST(NULL AS INT) AS behavior_time_invalid
    FROM security_dm.dws_evistate_mvp_user_image_di_v2
    WHERE date BETWEEN '20260923' AND '20261022'
      AND business_type IN ('COMMENT', 'FEED')
      AND data_version = 'evistate_timefix_v1'
),
-- Step 1: bounded-scope row counts and independent bidirectional key checks.
marked_rows AS (
    SELECT date AS date, business_type AS business_type, user_id AS user_id,
           as_of_time AS as_of_time, data_version AS data_version,
           modality AS modality, payload_present AS payload_present,
           raw_count AS raw_count, selected_count AS selected_count, cap AS cap,
           cap_count_invalid AS cap_count_invalid,
           behavior_time_invalid AS behavior_time_invalid,
           CASE WHEN user_id IS NULL OR LENGTH(TRIM(user_id)) = 0
                      OR as_of_time IS NULL
                      OR as_of_time < UNIX_TIMESTAMP(date, 'yyyyMMdd')
                      OR as_of_time >= UNIX_TIMESTAMP(date, 'yyyyMMdd') + 86400
                THEN 1 ELSE 0 END AS invalid_key
    FROM feature_rows
),
row_summary AS (
    SELECT scope_date AS date, business_type AS business_type, modality AS modality,
           COUNT(1) AS source_rows, SUM(payload_present) AS payload_present_rows,
           SUM(invalid_key) AS invalid_key_rows,
           COUNT(DISTINCT CASE WHEN user_id IS NOT NULL AND LENGTH(TRIM(user_id)) > 0
                               THEN user_id END) AS distinct_users,
           SUM(COALESCE(behavior_time_invalid, 0)) AS behavior_time_invalid_rows
    FROM marked_rows
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type, modality
),
userday_modality_counts AS (
    SELECT date AS date, business_type AS business_type, user_id AS user_id,
           modality AS modality, COUNT(1) AS userday_rows
    FROM marked_rows
    GROUP BY date, business_type, user_id, modality
),
userday_modality_summary AS (
    SELECT scope_date AS date, business_type AS business_type, modality AS modality,
           SUM(userday_rows - 1) AS duplicate_userday_extra_rows
    FROM userday_modality_counts
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type, modality
),
key_counts AS (
    SELECT date AS date, business_type AS business_type, user_id AS user_id,
           as_of_time AS as_of_time, data_version AS data_version,
           modality AS modality, invalid_key AS invalid_key, COUNT(1) AS key_rows
    FROM marked_rows
    GROUP BY date, business_type, user_id, as_of_time, data_version, modality, invalid_key
),
key_summary AS (
    SELECT scope_date AS date, business_type AS business_type, modality AS modality,
           SUM(key_rows - 1) AS duplicate_extra_rows
    FROM key_counts
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type, modality
),
driver_keys AS (
    SELECT k.date AS date, k.business_type AS business_type, k.user_id AS user_id,
           k.as_of_time AS as_of_time, k.data_version AS data_version
    FROM key_counts k
    INNER JOIN userday_modality_counts u
      ON k.date = u.date AND k.business_type = u.business_type
     AND k.user_id = u.user_id AND k.modality = u.modality
    WHERE k.modality = 'ANCHOR' AND k.invalid_key = 0
      AND k.key_rows = 1 AND u.userday_rows = 1
),
driver_expectations AS (
    -- Expand ONLY observed unique valid Driver keys, never date/domain grids.
    SELECT d.date AS date, d.business_type AS business_type, d.user_id AS user_id,
           d.as_of_time AS as_of_time, d.data_version AS data_version,
           expected_modality AS modality
    FROM driver_keys d
    LATERAL VIEW EXPLODE(ARRAY('BEHAVIOR', 'STATISTICS', 'TEXT', 'IMAGE'))
        modalities AS expected_modality
),
actual_feature_keys AS (
    SELECT k.date AS date, k.business_type AS business_type, k.user_id AS user_id,
           k.as_of_time AS as_of_time, k.data_version AS data_version,
           k.modality AS modality, k.key_rows AS key_rows, u.userday_rows AS userday_rows
    FROM key_counts k
    INNER JOIN userday_modality_counts u
      ON k.date = u.date AND k.business_type = u.business_type
     AND k.user_id = u.user_id AND k.modality = u.modality
    WHERE k.modality <> 'ANCHOR' AND k.invalid_key = 0
),
reconciliation AS (
    SELECT COALESCE(d.date, f.date) AS date,
           COALESCE(d.business_type, f.business_type) AS business_type,
           COALESCE(d.modality, f.modality) AS modality,
           CASE WHEN d.user_id IS NOT NULL THEN 1 ELSE 0 END AS expected_key,
           CASE WHEN f.user_id IS NOT NULL THEN 1 ELSE 0 END AS actual_key,
           CASE WHEN d.user_id IS NOT NULL AND f.key_rows = 1 AND f.userday_rows = 1
                THEN 1 ELSE 0 END AS matched_key,
           CASE WHEN d.user_id IS NULL AND f.user_id IS NOT NULL
                THEN 1 ELSE 0 END AS feature_without_driver,
           CASE WHEN d.user_id IS NOT NULL AND
                          (f.user_id IS NULL OR f.key_rows <> 1 OR f.userday_rows <> 1)
                THEN 1 ELSE 0 END AS driver_without_unique_feature
    FROM driver_expectations d
    FULL OUTER JOIN actual_feature_keys f
      ON d.date = f.date AND d.business_type = f.business_type
     AND d.user_id = f.user_id AND d.as_of_time = f.as_of_time
     AND d.data_version = f.data_version AND d.modality = f.modality
),
reconciliation_summary AS (
    SELECT scope_date AS date, business_type AS business_type, modality AS modality,
           SUM(expected_key) AS driver_keys, SUM(actual_key) AS actual_keys,
           SUM(matched_key) AS matched_keys,
           SUM(feature_without_driver) AS feature_without_driver,
           SUM(driver_without_unique_feature) AS driver_without_unique_feature
    FROM reconciliation
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type, modality
),
-- Step 2: each eligible user-day has EXACTLY one row in each of the five tables.
eligible AS (
    SELECT date AS date, business_type AS business_type, user_id AS user_id,
           MIN(as_of_time) AS as_of_time, MIN(data_version) AS data_version
    FROM marked_rows
    GROUP BY date, business_type, user_id
    HAVING COUNT(1) = 5 AND COUNT(DISTINCT modality) = 5
       AND MAX(invalid_key) = 0 AND MIN(as_of_time) = MAX(as_of_time)
       AND COUNT(DISTINCT data_version) = 1
),
eligible_summary AS (
    SELECT scope_date AS date, business_type AS business_type,
           COUNT(1) AS userdays, COUNT(DISTINCT user_id) AS users,
           COUNT(DISTINCT date) AS observed_decision_dates
    FROM eligible
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type
),
-- Step 3: eligible cohort source and cap observations, daily and all 30 days.
driver_details AS (
    SELECT date AS date, business_type AS business_type,
           CAST(user_id AS STRING) AS user_id, CAST(as_of_time AS BIGINT) AS as_of_time,
           data_version AS data_version, sample_source_types AS sample_source_types,
           label_count AS label_count, label_paths AS label_paths
    FROM security_dm.dim_evistate_mvp_user_di
    WHERE date BETWEEN '20260923' AND '20261022'
      AND business_type IN ('COMMENT', 'FEED')
      AND data_version = 'evistate_timefix_v1'
),
eligible_driver AS (
    SELECT d.date AS date, d.business_type AS business_type, d.user_id AS user_id,
           d.as_of_time AS as_of_time, d.sample_source_types AS sample_source_types,
           d.label_count AS label_count, d.label_paths AS label_paths
    FROM driver_details d
    INNER JOIN eligible e
      ON d.date = e.date AND d.business_type = e.business_type AND d.user_id = e.user_id
     AND d.as_of_time = e.as_of_time AND d.data_version = e.data_version
),
source_labels_summary AS (
    SELECT scope_date AS date, business_type AS business_type, COUNT(1) AS userdays,
           SUM(CASE WHEN ARRAY_CONTAINS(sample_source_types, 'HUMAN_REVIEW') THEN 1 ELSE 0 END) AS human_review,
           SUM(CASE WHEN ARRAY_CONTAINS(sample_source_types, 'REPORT') THEN 1 ELSE 0 END) AS report,
           SUM(CASE WHEN ARRAY_CONTAINS(sample_source_types, 'POST') THEN 1 ELSE 0 END) AS post,
           SUM(CASE WHEN sample_source_types IS NULL OR SIZE(sample_source_types) <= 0
                    THEN 1 ELSE 0 END) AS missing_source,
           SUM(GREATEST(COALESCE(SIZE(label_paths), 0), 0)) AS label_path_occurrences,
           SUM(CASE WHEN label_paths IS NULL OR SIZE(label_paths) <= 0
                    THEN 1 ELSE 0 END) AS unlabelled,
           SUM(CASE WHEN label_paths IS NULL THEN 1 ELSE 0 END) AS null_label_array,
           SUM(CASE WHEN label_count IS NULL
                          OR label_count <> GREATEST(COALESCE(SIZE(label_paths), 0), 0)
                    THEN 1 ELSE 0 END) AS label_count_mismatch
    FROM eligible_driver
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type
),
unknown_source_users AS (
    SELECT d.date AS date, d.business_type AS business_type, d.user_id AS user_id
    FROM eligible_driver d
    LATERAL VIEW EXPLODE(d.sample_source_types) sources AS source_type
    WHERE source_type IS NULL OR LENGTH(TRIM(source_type)) = 0
       OR source_type NOT IN ('HUMAN_REVIEW', 'REPORT', 'POST')
    GROUP BY d.date, d.business_type, d.user_id
),
unknown_source_summary AS (
    SELECT scope_date AS date, business_type AS business_type, COUNT(1) AS unknown_source
    FROM unknown_source_users
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type
),
cap_summary AS (
    SELECT scope_date AS date, f.business_type AS business_type, f.modality AS modality,
           COUNT(1) AS eligible_rows,
           SUM(CASE WHEN f.cap_count_invalid = 0 THEN 1 ELSE 0 END) AS valid_count_rows,
           SUM(CASE WHEN f.cap_count_invalid = 0 AND f.raw_count > f.cap THEN 1 ELSE 0 END) AS truncated,
           SUM(CASE WHEN f.cap_count_invalid = 0 AND f.selected_count = f.cap THEN 1 ELSE 0 END) AS saturated,
           SUM(COALESCE(f.cap_count_invalid, 1)) AS invalid_count_rows
    FROM marked_rows f
    INNER JOIN eligible e
      ON f.date = e.date AND f.business_type = e.business_type AND f.user_id = e.user_id
     AND f.as_of_time = e.as_of_time AND f.data_version = e.data_version
    LATERAL VIEW EXPLODE(ARRAY(f.date, 'ALL_30D')) scopes AS scope_date
    WHERE f.modality IN ('BEHAVIOR', 'TEXT', 'IMAGE')
    GROUP BY scope_date, f.business_type, f.modality
),
-- Step 4: attached path observations only. Mature targets are unavailable.
label_rows AS (
    SELECT d.date AS date, d.business_type AS business_type, d.user_id AS user_id,
           d.as_of_time AS as_of_time, label.label_path_id AS label_path_id,
           label.label_source AS label_source, label.label_strength AS label_strength,
           label.label_available_time AS label_available_time,
           label.policy_version AS policy_version
    FROM eligible_driver d
    LATERAL VIEW EXPLODE(d.label_paths) labels AS label
),
label_summary AS (
    SELECT scope_date AS date, business_type AS business_type, COUNT(1) AS path_rows,
           COUNT(DISTINCT label_path_id) AS distinct_path_ids,
           SUM(CASE WHEN label_path_id IS NULL OR LENGTH(TRIM(label_path_id)) = 0
                    THEN 1 ELSE 0 END) AS invalid_path_ids,
           SUM(CASE WHEN label_available_time IS NULL OR label_available_time > as_of_time
                    THEN 1 ELSE 0 END) AS unavailable_or_future_path,
           SUM(CASE WHEN policy_version IS NULL OR LENGTH(TRIM(policy_version)) = 0
                    THEN 1 ELSE 0 END) AS missing_policy
    FROM label_rows
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type
),
label_distribution AS (
    SELECT scope_date AS date, business_type AS business_type,
           COALESCE(label_source, '<NULL>') AS label_source,
           COALESCE(label_strength, '<NULL>') AS label_strength, COUNT(1) AS path_rows
    FROM label_rows
    LATERAL VIEW EXPLODE(ARRAY(date, 'ALL_30D')) scopes AS scope_date
    GROUP BY scope_date, business_type, COALESCE(label_source, '<NULL>'),
             COALESCE(label_strength, '<NULL>')
),
metrics AS (
    SELECT CONCAT('rows/', r.modality, '/', m.name) AS check_name,
           r.date AS date, r.business_type AS business_type,
           CAST(m.n AS BIGINT) AS numerator, CAST(m.d AS BIGINT) AS denominator,
           m.status AS status, m.description AS description
    FROM row_summary r
    LEFT JOIN key_summary k
      ON r.date = k.date AND r.business_type = k.business_type AND r.modality = k.modality
    LEFT JOIN userday_modality_summary u
      ON r.date = u.date AND r.business_type = u.business_type AND r.modality = u.modality
    LATERAL VIEW EXPLODE(ARRAY(
        NAMED_STRUCT('name', 'source_rows', 'n', r.source_rows, 'd', r.source_rows,
                     'status', 'OBSERVED', 'description', 'Physical rows with duplicates retained. Use daily 20261004 for the modality table.'),
        NAMED_STRUCT('name', 'payload_present_rows', 'n', r.payload_present_rows, 'd', r.source_rows,
                     'status', 'PROXY', 'description', 'Behavior IDs, Statistics behavior source flag, any Text array, Image native URL count. Not encoding success.'),
        NAMED_STRUCT('name', 'distinct_users', 'n', r.distinct_users, 'd', r.source_rows,
                     'status', 'OBSERVED', 'description', 'Nonempty user IDs, including keys that may fail cutoff or uniqueness. Not the eligible cohort.'),
        NAMED_STRUCT('name', 'invalid_key_or_cutoff_rows', 'n', r.invalid_key_rows, 'd', r.source_rows,
                     'status', CASE WHEN r.invalid_key_rows = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Null/empty user or null/out-of-day cutoff. Should be zero.'),
        NAMED_STRUCT('name', 'duplicate_extra_rows', 'n', COALESCE(k.duplicate_extra_rows, 0), 'd', r.source_rows,
                     'status', CASE WHEN COALESCE(k.duplicate_extra_rows, 0) = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Sum count-1 per full date/domain/user/cutoff/version key, including invalid keys.'),
        NAMED_STRUCT('name', 'duplicate_userday_extra_rows', 'n', COALESCE(u.duplicate_userday_extra_rows, 0), 'd', r.source_rows,
                     'status', CASE WHEN COALESCE(u.duplicate_userday_extra_rows, 0) = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Sum count-1 per date/domain/user/modality, also detecting multiple different cutoffs in one user-day.')
    )) expanded AS m
    UNION ALL
    SELECT CONCAT('keys/', r.modality, '/', m.name) AS check_name,
           r.date AS date, r.business_type AS business_type,
           CAST(m.n AS BIGINT) AS numerator, CAST(m.d AS BIGINT) AS denominator,
           m.status AS status, m.description AS description
    FROM reconciliation_summary r
    LATERAL VIEW EXPLODE(ARRAY(
        NAMED_STRUCT('name', 'valid_unique_driver_keys', 'n', r.driver_keys, 'd', r.driver_keys,
                     'status', 'OBSERVED', 'description', 'Independent valid Driver user-days, exactly one row per user/day/domain.'),
        NAMED_STRUCT('name', 'matched_driver_keys', 'n', r.matched_keys, 'd', r.driver_keys,
                     'status', CASE WHEN r.driver_keys = 0 THEN 'UNAVAILABLE'
                                    WHEN r.matched_keys = r.driver_keys THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Expected Driver keys with exactly one feature row for the entire user-day and matching cutoff/version.'),
        NAMED_STRUCT('name', 'driver_keys_without_unique_feature', 'n', r.driver_without_unique_feature, 'd', r.driver_keys,
                     'status', CASE WHEN r.driver_without_unique_feature = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Expected Driver minus uniquely matched feature, including absent partitions, mismatched cutoff and duplicates.'),
        NAMED_STRUCT('name', 'feature_keys_without_expected_driver', 'n', r.feature_without_driver, 'd', r.actual_keys,
                     'status', CASE WHEN r.feature_without_driver = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Reverse check: valid distinct feature keys absent from independent valid unique Driver keys.'),
        NAMED_STRUCT('name', 'feature_keys_not_uniquely_matched', 'n', r.actual_keys - r.matched_keys, 'd', r.actual_keys,
                     'status', CASE WHEN r.actual_keys = r.matched_keys THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Valid actual feature keys not a unique user-day match, including duplicate feature keys.')
    )) expanded AS m
    UNION ALL
    SELECT CONCAT('eligible/', m.name) AS check_name, r.date AS date,
           r.business_type AS business_type, CAST(m.n AS BIGINT) AS numerator,
           CAST(m.d AS BIGINT) AS denominator, m.status AS status, m.description AS description
    FROM row_summary r
    LEFT JOIN eligible_summary e
      ON r.date = e.date AND r.business_type = e.business_type
    LATERAL VIEW EXPLODE(ARRAY(
        NAMED_STRUCT('name', 'userdays', 'n', COALESCE(e.userdays, 0), 'd', r.source_rows,
                     'status', 'OBSERVED', 'description', 'Daily five-table keymatched user count. ALL_30D is summed eligible user-days, not a seven-day intersection.'),
        NAMED_STRUCT('name', 'deduplicated_users', 'n', COALESCE(e.users, 0), 'd', COALESCE(e.userdays, 0),
                     'status', 'OBSERVED', 'description', 'Distinct users in eligible user-days. ALL_30D is deduplicated across decision dates within domain.'),
        NAMED_STRUCT('name', 'observed_decision_dates', 'n', COALESCE(e.observed_decision_dates, 0),
                     'd', CAST(CASE WHEN r.date = 'ALL_30D' THEN 30 ELSE 1 END AS BIGINT),
                     'status', CASE WHEN COALESCE(e.observed_decision_dates, 0)
                                         = CASE WHEN r.date = 'ALL_30D' THEN 30 ELSE 1 END
                                    THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Dates with eligible user-days. Missing dates are not zero-filled.')
    )) expanded AS m
    WHERE r.modality = 'ANCHOR'
    UNION ALL
    SELECT CONCAT('sources/', m.name) AS check_name, s.date AS date,
           s.business_type AS business_type, CAST(m.n AS BIGINT) AS numerator,
           CAST(s.userdays AS BIGINT) AS denominator, 'OBSERVED' AS status,
           'Eligible user-days with source membership. Categories overlap. Missing/unknown are not negatives.' AS description
    FROM source_labels_summary s
    LEFT JOIN unknown_source_summary u
      ON s.date = u.date AND s.business_type = u.business_type
    LATERAL VIEW EXPLODE(ARRAY(
        NAMED_STRUCT('name', 'HUMAN_REVIEW', 'n', s.human_review),
        NAMED_STRUCT('name', 'REPORT', 'n', s.report),
        NAMED_STRUCT('name', 'POST', 'n', s.post),
        NAMED_STRUCT('name', 'missing', 'n', s.missing_source),
        NAMED_STRUCT('name', 'unknown', 'n', COALESCE(u.unknown_source, 0))
    )) expanded AS m
    UNION ALL
    SELECT CONCAT('caps/', c.modality, '/', m.name) AS check_name, c.date AS date,
           c.business_type AS business_type, CAST(m.n AS BIGINT) AS numerator,
           CAST(m.d AS BIGINT) AS denominator, m.status AS status, m.description AS description
    FROM cap_summary c
    LATERAL VIEW EXPLODE(ARRAY(
        NAMED_STRUCT('name', 'truncation_rate', 'n', c.truncated, 'd', c.valid_count_rows,
                     'status', CASE WHEN c.valid_count_rows = 0 THEN 'UNAVAILABLE'
                                    WHEN c.invalid_count_rows > 0 THEN 'PARTIAL' ELSE 'OBSERVED' END,
                     'description', 'Pre-cap count exceeds 512 compressed runs / 32 Text contents / 16 Image contents. Denominator is count-valid eligible rows.'),
        NAMED_STRUCT('name', 'saturation_rate', 'n', c.saturated, 'd', c.valid_count_rows,
                     'status', CASE WHEN c.valid_count_rows = 0 THEN 'UNAVAILABLE'
                                    WHEN c.invalid_count_rows > 0 THEN 'PARTIAL' ELSE 'OBSERVED' END,
                     'description', 'Selected count equals cap, not necessarily truncation. Image cap counts contents, not URLs or frames.'),
        NAMED_STRUCT('name', 'invalid_or_missing_count_rows', 'n', c.invalid_count_rows, 'd', c.eligible_rows,
                     'status', CASE WHEN c.invalid_count_rows = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Missing/negative counts, array count mismatch, wrong retained count or inconsistent truncation flag. Excluded from rate denominators.')
    )) expanded AS m
    UNION ALL
    SELECT 'time/BEHAVIOR/outside_window_or_after_cutoff' AS check_name,
           r.date AS date, r.business_type AS business_type,
           CAST(r.behavior_time_invalid_rows AS BIGINT) AS numerator,
           CAST(r.source_rows AS BIGINT) AS denominator,
           CASE WHEN r.behavior_time_invalid_rows = 0 THEN 'PARTIAL' ELSE 'FAIL' END AS status,
           'Array extrema only: UTC D-6 <= event time <= cutoff and availability <= cutoff. Null elements and upstream coverage still need independent evidence audit.' AS description
    FROM row_summary r
    WHERE r.modality = 'BEHAVIOR'
    UNION ALL
    SELECT CONCAT('labels/', m.name) AS check_name, s.date AS date,
           s.business_type AS business_type, CAST(m.n AS BIGINT) AS numerator,
           CAST(m.d AS BIGINT) AS denominator, m.status AS status, m.description AS description
    FROM source_labels_summary s
    LATERAL VIEW EXPLODE(ARRAY(
        NAMED_STRUCT('name', 'path_occurrences', 'n', s.label_path_occurrences, 'd', s.userdays,
                     'status', 'OBSERVED', 'description', 'Attached path-array elements across eligible user-days, not mature positive/negative labels.'),
        NAMED_STRUCT('name', 'unlabelled_userdays', 'n', s.unlabelled, 'd', s.userdays,
                     'status', 'OBSERVED', 'description', 'Null or empty attached label array, never interpreted as strong negative.'),
        NAMED_STRUCT('name', 'null_label_array_userdays', 'n', s.null_label_array, 'd', s.userdays,
                     'status', 'OBSERVED', 'description', 'Separately reports null arrays, which do not prove absence of upstream labels.'),
        NAMED_STRUCT('name', 'label_count_mismatch', 'n', s.label_count_mismatch, 'd', s.userdays,
                     'status', CASE WHEN s.label_count_mismatch = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Stored label_count differs from attached array length, or is null.')
    )) expanded AS m
    UNION ALL
    SELECT CONCAT('labels/', m.name) AS check_name, l.date AS date,
           l.business_type AS business_type, CAST(m.n AS BIGINT) AS numerator,
           CAST(l.path_rows AS BIGINT) AS denominator, m.status AS status, m.description AS description
    FROM label_summary l
    LATERAL VIEW EXPLODE(ARRAY(
        NAMED_STRUCT('name', 'distinct_path_ids', 'n', l.distinct_path_ids,
                     'status', 'OBSERVED', 'description', 'Distinct attached path IDs within scope. ALL_30D avoids counting repeated path IDs across dates.'),
        NAMED_STRUCT('name', 'invalid_path_ids', 'n', l.invalid_path_ids,
                     'status', CASE WHEN l.invalid_path_ids = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Null/empty attached label_path_id.'),
        NAMED_STRUCT('name', 'missing_or_future_available_time', 'n', l.unavailable_or_future_path,
                     'status', CASE WHEN l.unavailable_or_future_path = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Attached label_available_time missing or after decision cutoff. This is not review maturity time.'),
        NAMED_STRUCT('name', 'missing_policy_version', 'n', l.missing_policy,
                     'status', CASE WHEN l.missing_policy = 0 THEN 'PASS' ELSE 'FAIL' END,
                     'description', 'Attached policy version missing. Policy and appeal semantics still require a label contract.')
    )) expanded AS m
    UNION ALL
    SELECT CONCAT('labels/source=', l.label_source, '/strength=', l.label_strength) AS check_name,
           l.date AS date, l.business_type AS business_type,
           CAST(l.path_rows AS BIGINT) AS numerator, CAST(s.label_path_occurrences AS BIGINT) AS denominator,
           'OBSERVED_NOT_MATURE' AS status,
           'Raw attached source/strength distribution only. No inference from report reason, redirection, or absent labels to strong targets.' AS description
    FROM label_distribution l
    INNER JOIN source_labels_summary s
      ON l.date = s.date AND l.business_type = s.business_type
    UNION ALL
    SELECT m AS check_name, r.date AS date, r.business_type AS business_type,
           CAST(NULL AS BIGINT) AS numerator, CAST(NULL AS BIGINT) AS denominator,
           'UNAVAILABLE' AS status,
           'Need authoritative review_available_time, outcome-to-positive/negative mapping, maturity horizon/as-of time, policy version and appeal/censor/retraction history. label_available_time alone is insufficient.' AS description
    FROM row_summary r
    LATERAL VIEW EXPLODE(ARRAY('labels/mature_strong_positive_userdays',
                              'labels/mature_strong_negative_userdays')) missing AS m
    WHERE r.modality = 'ANCHOR'
    UNION ALL
    SELECT 'statistics/validated_44_feature_supply' AS check_name,
           r.date AS date, r.business_type AS business_type,
           CAST(NULL AS BIGINT) AS numerator, CAST(44 AS BIGINT) AS denominator,
           'UNAVAILABLE' AS status,
           '44 is proposed: 42 values plus 2 missing flags. Current source has 70 features/flags. Full 44 recomputation, true source availability and window completeness are not verified.' AS description
    FROM row_summary r
    WHERE r.modality = 'STATISTICS'
    UNION ALL
    SELECT 'eligible/cross_domain_deduplicated_users' AS check_name, 'ALL_30D' AS date,
           'ALL_DOMAINS' AS business_type, CAST(COUNT(DISTINCT user_id) AS BIGINT) AS numerator,
           CAST(COUNT(1) AS BIGINT) AS denominator, 'OBSERVED' AS status,
           'Distinct users across both domains. Denominator is domain-specific eligible user-days, not unique date/user pairs.' AS description
    FROM eligible
)
SELECT check_name AS check_name, date AS date, business_type AS business_type,
       numerator AS numerator, denominator AS denominator, status AS status,
       description AS description
FROM metrics
ORDER BY date, business_type, check_name
LIMIT 10000;
