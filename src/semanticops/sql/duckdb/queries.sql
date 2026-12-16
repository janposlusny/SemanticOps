-- name: set_utc
SET TimeZone = 'UTC';

-- name: init_dp_schema
CREATE TABLE IF NOT EXISTS customer_conversations (
    conversation_id VARCHAR PRIMARY KEY,
    language VARCHAR,
    text VARCHAR,
    updated_at VARCHAR
);

CREATE TABLE IF NOT EXISTS customer_conversations_history (
    conversation_id VARCHAR NOT NULL,
    source_version INTEGER NOT NULL,
    language VARCHAR,
    text VARCHAR,
    updated_at VARCHAR,
    is_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (conversation_id, source_version)
);

CREATE TABLE IF NOT EXISTS erased_records (
    input_record_id VARCHAR PRIMARY KEY,
    erased_at VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS production_runs (
    run_id VARCHAR PRIMARY KEY,
    transformation_id VARCHAR NOT NULL,
    release_id VARCHAR NOT NULL,
    spend_date VARCHAR NOT NULL,
    reserved_budget_micros BIGINT NOT NULL DEFAULT 0 CHECK (reserved_budget_micros >= 0),
    confirmed_spend_micros BIGINT NOT NULL DEFAULT 0 CHECK (confirmed_spend_micros >= 0),
    uncertain_spend_micros BIGINT NOT NULL DEFAULT 0 CHECK (uncertain_spend_micros >= 0),
    cost_bound_violated BOOLEAN NOT NULL DEFAULT FALSE,
    cost_bound_violated_at VARCHAR,
    status VARCHAR NOT NULL,
    started_at VARCHAR NOT NULL,
    finished_at VARCHAR
);

CREATE TABLE IF NOT EXISTS results (
    transformation_id VARCHAR NOT NULL,
    input_record_id VARCHAR NOT NULL,
    input_revision VARCHAR NOT NULL,
    release_id VARCHAR NOT NULL,
    result_json VARCHAR NOT NULL,
    processed_at VARCHAR NOT NULL,
    execution_attempt_id VARCHAR,
    PRIMARY KEY (transformation_id, input_record_id, input_revision, release_id)
);

CREATE TABLE IF NOT EXISTS result_failures (
    transformation_id VARCHAR NOT NULL,
    input_record_id VARCHAR NOT NULL,
    input_revision VARCHAR NOT NULL,
    release_id VARCHAR NOT NULL,
    retry_count INTEGER NOT NULL CHECK (retry_count >= 1),
    last_error_code VARCHAR NOT NULL,
    last_failed_at VARCHAR NOT NULL,
    PRIMARY KEY (transformation_id, input_record_id, input_revision, release_id)
);

CREATE TABLE IF NOT EXISTS publication_history (
    transformation_id VARCHAR NOT NULL,
    generation INTEGER NOT NULL CHECK (generation >= 1),
    previous_generation INTEGER NOT NULL CHECK (previous_generation = generation - 1),
    publication_id VARCHAR NOT NULL UNIQUE,
    release_id VARCHAR NOT NULL,
    manifest_json VARCHAR NOT NULL,
    authorisation_id VARCHAR NOT NULL,
    authorisation_kind VARCHAR NOT NULL,
    execution_plan_id VARCHAR,
    execution_attempt_id VARCHAR,
    source_snapshot_ref VARCHAR NOT NULL,
    published_by VARCHAR NOT NULL,
    published_at VARCHAR NOT NULL,
    PRIMARY KEY (transformation_id, generation)
);

-- name: upsert_source
INSERT INTO customer_conversations (conversation_id, language, text, updated_at)
VALUES (?, ?, ?, ?)
ON CONFLICT (conversation_id) DO UPDATE SET
    language = excluded.language,
    text = excluded.text,
    updated_at = excluded.updated_at;

-- name: record_source_version
INSERT INTO customer_conversations_history (
    conversation_id, source_version, language, text, updated_at, is_deleted
) VALUES (?, ?, ?, ?, ?, FALSE);

-- name: delete_source
DELETE FROM customer_conversations WHERE conversation_id = ?;

-- name: record_deleted_version
INSERT INTO customer_conversations_history (
    conversation_id, source_version, language, text, updated_at, is_deleted
) VALUES (?, ?, NULL, NULL, ?, TRUE);

-- name: record_erasure
INSERT INTO erased_records (input_record_id, erased_at)
VALUES (?, ?)
ON CONFLICT (input_record_id) DO UPDATE SET erased_at = excluded.erased_at;

-- name: erase_results
DELETE FROM results WHERE input_record_id = ?;

-- name: erase_failures
DELETE FROM result_failures WHERE input_record_id = ?;

-- name: get_latest_source_version
SELECT COALESCE(MAX(source_version), 0) FROM customer_conversations_history;

-- name: load_live_source_rows
SELECT src.{source_record_id}, {fields_sql} FROM {source_table} src {where_sql} ORDER BY src.{source_record_id};

-- name: load_snapshot_source_rows
SELECT {source_record_id}, {fields_sql}
FROM (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY {source_record_id} ORDER BY source_version DESC
    ) AS rn
    FROM {source_table}_history
    WHERE source_version <= ?
)
WHERE rn = 1 AND is_deleted = FALSE
ORDER BY {source_record_id};

-- name: query_pending_from_view
SELECT v.input_record_id, v.input_revision, {fields_sql}
FROM {view_name} v
JOIN {source_table} src ON src.{source_record_id} = v.input_record_id
WHERE v.result_status = 'PENDING'
ORDER BY v.input_record_id ASC;

-- name: create_production_run
INSERT INTO production_runs (
    run_id, transformation_id, release_id, spend_date,
    reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
    cost_bound_violated, cost_bound_violated_at, status, started_at, finished_at
) VALUES (?, ?, ?, ?, 0, 0, 0, FALSE, NULL, 'RUNNING', ?, NULL);

-- name: get_production_run
SELECT run_id, transformation_id, release_id, spend_date,
       reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
       cost_bound_violated, cost_bound_violated_at, status, started_at, finished_at
FROM production_runs WHERE run_id = ?;

-- name: has_production_cost_bound_violation
SELECT COUNT(*) FROM production_runs
WHERE transformation_id = ? AND spend_date = ? AND release_id = ?
  AND cost_bound_violated = TRUE;

-- name: production_balance
SELECT release_id, reserved_budget_micros,
       confirmed_spend_micros, uncertain_spend_micros
FROM production_runs
WHERE run_id = ?;

-- name: reserve_chunk
UPDATE production_runs
SET reserved_budget_micros = ?
WHERE run_id = ?;

-- name: finish_run
UPDATE production_runs
SET uncertain_spend_micros = uncertain_spend_micros + reserved_budget_micros,
    reserved_budget_micros = 0,
    status = ?,
    finished_at = ?
WHERE run_id = ?
RETURNING run_id;

-- name: daily_production_spend_micros
SELECT COALESCE(
    SUM(confirmed_spend_micros + uncertain_spend_micros + reserved_budget_micros),
    0
)
FROM production_runs
WHERE transformation_id = ? AND spend_date = ?;

-- name: get_committed_result_keys
SELECT input_record_id, input_revision
FROM results
WHERE transformation_id = ? AND release_id = ?;

-- name: get_exhausted_failure_keys
SELECT input_record_id, input_revision
FROM result_failures
WHERE transformation_id = ? AND release_id = ? AND retry_count >= ?;

-- name: writable_ids
SELECT o.id FROM unnest(?::VARCHAR[]) AS o (id)
WHERE
    o.id IN (SELECT src.{source_record_id} FROM {source_table} AS src {where_sql})
    AND o.id NOT IN (SELECT input_record_id FROM erased_records);

-- name: existing_results
SELECT input_record_id, input_revision FROM results
WHERE
    transformation_id = ? AND release_id = ?
    AND input_record_id IN (SELECT unnest(?::VARCHAR[]));

-- name: insert_results
INSERT INTO results (
    transformation_id, release_id, processed_at, execution_attempt_id,
    input_record_id, input_revision, result_json
)
SELECT ?, ?, ?, ?, unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), unnest(?::VARCHAR[])
ON CONFLICT DO NOTHING;

-- name: record_failure
INSERT INTO result_failures (
    transformation_id, input_record_id, input_revision, release_id,
    retry_count, last_error_code, last_failed_at
) VALUES (?, ?, ?, ?, 1, ?, ?)
ON CONFLICT (transformation_id, input_record_id, input_revision, release_id)
DO UPDATE SET
    retry_count = result_failures.retry_count + 1,
    last_error_code = excluded.last_error_code,
    last_failed_at = excluded.last_failed_at;

-- name: count_results
SELECT COUNT(*) FROM results;

-- name: sweep_results
DELETE FROM results
WHERE input_record_id IN (SELECT input_record_id FROM erased_records);

-- name: sweep_failures
DELETE FROM result_failures
WHERE input_record_id IN (SELECT input_record_id FROM erased_records);

-- name: get_current_generation
SELECT COALESCE(MAX(generation), 0) FROM publication_history WHERE transformation_id = ?;

-- name: get_current_publication
SELECT {columns} FROM publication_history
WHERE transformation_id = ?
ORDER BY generation DESC LIMIT 1;

-- name: lookup_publication_by_id
SELECT {columns} FROM publication_history
WHERE publication_id = ?;

-- name: lookup_plan_publication
SELECT {columns} FROM publication_history
WHERE transformation_id = ? AND execution_plan_id = ?
  AND release_id = ? AND previous_generation = ?;

-- name: is_release_published
SELECT 1 FROM publication_history WHERE release_id = ? LIMIT 1;

-- name: list_publications
SELECT {columns} FROM publication_history
WHERE transformation_id = ?
ORDER BY generation ASC;

-- name: commit_publication
INSERT INTO publication_history (
    transformation_id, generation, previous_generation, publication_id,
    release_id, manifest_json, authorisation_id, authorisation_kind,
    execution_plan_id, execution_attempt_id, source_snapshot_ref,
    published_by, published_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);

-- name: query_current_results
SELECT v.transformation_id, v.generation, v.release_id, v.input_record_id,
       v.input_revision, v.result_json, v.execution_attempt_id,
       v.processed_at, v.failure_error_code, v.result_status,
       src.language, src.text
FROM {view_name} v
JOIN customer_conversations src ON src.conversation_id = v.input_record_id
ORDER BY v.input_record_id ASC;

-- name: invalid_history
SELECT publication_id FROM publication_history WHERE transformation_id = ?
QUALIFY generation <> row_number() OVER (ORDER BY generation)
     OR previous_generation <> generation - 1
     OR count(*) OVER (PARTITION BY publication_id) <> 1
     OR json_extract_string(manifest_json, '$.release_id') IS DISTINCT FROM release_id
LIMIT 1;

-- name: publication_metadata
SELECT to_json(list(p)) FROM (
    SELECT publication_id, previous_generation, release_id,
           authorisation_id, authorisation_kind, execution_plan_id, execution_attempt_id
    FROM publication_history WHERE transformation_id = ?
) p;

-- name: invalid_read_model
WITH producers AS (
    SELECT run_id AS id FROM production_runs WHERE transformation_id = ?
    UNION ALL SELECT unnest(?::VARCHAR[])
)
SELECT v.input_record_id FROM {view_name} v
LEFT JOIN erased_records e USING (input_record_id)
LEFT JOIN producers p ON p.id = v.execution_attempt_id
WHERE e.input_record_id IS NOT NULL
   OR v.release_id IS DISTINCT FROM (
       SELECT release_id FROM publication_history
       WHERE transformation_id = ? ORDER BY generation DESC LIMIT 1
   )
   OR (v.result_status = 'READY' AND (
       v.result_json IS NULL OR coalesce(v.input_revision, '') = ''
       OR v.release_id = '' OR coalesce(p.id, '') = ''
   ))
LIMIT 1;

-- name: invalid_result
SELECT input_record_id FROM results
GROUP BY transformation_id, input_record_id, input_revision, release_id
HAVING count(*) > 1 OR NOT bool_and(json_valid(result_json)) LIMIT 1;

-- name: over_daily
WITH runs AS (
    SELECT *,
           confirmed_spend_micros + uncertain_spend_micros + reserved_budget_micros AS used
    FROM production_runs WHERE transformation_id = ?
)
SELECT spend_date FROM runs GROUP BY spend_date
HAVING sum(used) > ? AND (
    NOT bool_or(cost_bound_violated) OR sum(reserved_budget_micros) > 0
    OR max(started_at) FILTER (WHERE used > 0) > max(cost_bound_violated_at)
) LIMIT 1;

-- name: current_results_view
CREATE OR REPLACE VIEW {view_name} AS
WITH current_pub AS (
    SELECT transformation_id, release_id, generation, published_at
    FROM publication_history
    WHERE transformation_id = '{transformation_id}'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY transformation_id ORDER BY generation DESC) = 1
),
source_with_rev AS (
    SELECT
        src.{source_record_id} AS input_record_id,
        {rev_sql} AS input_revision
    FROM {source_table} src
    {where_sql}
)
SELECT
    p.transformation_id,
    p.generation,
    p.release_id,
    s.input_record_id,
    s.input_revision,
    r.result_json,
    r.execution_attempt_id,
    r.processed_at,
    f.last_error_code AS failure_error_code,
    CASE
        WHEN r.result_json IS NOT NULL THEN 'READY'
        WHEN f.retry_count >= {max_result_retries} THEN 'FAILED'
        ELSE 'PENDING'
    END AS result_status
FROM current_pub p
CROSS JOIN source_with_rev s
LEFT JOIN results r
    ON r.transformation_id = p.transformation_id
   AND r.input_record_id = s.input_record_id
   AND r.input_revision = s.input_revision
   AND r.release_id = p.release_id
LEFT JOIN result_failures f
    ON f.transformation_id = p.transformation_id
   AND f.input_record_id = s.input_record_id
   AND f.input_revision = s.input_revision
   AND f.release_id = p.release_id;
