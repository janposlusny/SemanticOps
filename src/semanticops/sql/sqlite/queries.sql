-- name: list_tables
SELECT name FROM sqlite_master WHERE type = 'table';

-- name: rename_legacy
ALTER TABLE {name} RENAME TO old_{name};

-- name: restore_events
INSERT INTO chunk_events SELECT * FROM old_chunk_events;

-- name: drop_old_events
DROP TABLE old_chunk_events;

-- name: drop_old_attempts
DROP TABLE old_execution_attempts;

-- name: drop_old_executions
DROP TABLE old_execution_intents;

-- name: copy_executions
INSERT INTO intents (kind, intent_id, transformation_id, execution_plan_id, release_id,
    authorisation_id, idempotency_token, status, worker_id, lease_expires_at,
    claim_generation, created_by, created_at)
SELECT 'execution', * FROM old_execution_intents;

-- name: copy_acceptance
INSERT INTO intents (kind, intent_id, transformation_id, release_id, execution_plan_id,
    acceptance_dataset_version, status, reserved_budget_micros, confirmed_spend_micros,
    uncertain_spend_micros, cost_bound_violated, evidence_id, worker_id, lease_expires_at,
    claim_generation, error_message, created_by, created_at, finished_at)
SELECT 'acceptance', * FROM old_acceptance_evaluation_intents;

-- name: copy_publications
INSERT INTO intents (kind, intent_id, transformation_id, release_id, authorisation_id,
    authorisation_kind, execution_plan_id, execution_attempt_id, expected_generation,
    status, created_by, created_at, finished_at)
SELECT 'publication', * FROM old_publication_intents;

-- name: copy_attempts
INSERT INTO execution_attempts SELECT *, 'execution' FROM old_execution_attempts;

-- name: drop_old_acceptance
DROP TABLE old_acceptance_evaluation_intents;

-- name: drop_old_publications
DROP TABLE old_publication_intents;

-- name: save_contract
INSERT INTO contracts (transformation_id, contract_version, contract_json, created_at)
VALUES (?, ?, ?, ?)
ON CONFLICT (transformation_id, contract_version) DO NOTHING;

-- name: get_latest_contract
SELECT contract_json FROM contracts
WHERE transformation_id = ?
ORDER BY created_at DESC LIMIT 1;

-- name: save_draft
INSERT INTO drafts (
    draft_id, transformation_id, prompt_text, inference_config_json,
    notes, created_by, created_at, updated_at
) VALUES (
    :draft_id, :transformation_id, :prompt_text, :inference_config_json, :notes,
    :created_by, :created_at, :updated_at
)
ON CONFLICT (draft_id) DO UPDATE SET
    prompt_text = excluded.prompt_text,
    inference_config_json = excluded.inference_config_json,
    notes = excluded.notes,
    updated_at = excluded.updated_at;

-- name: get_draft
SELECT * FROM drafts WHERE draft_id = ?;

-- name: list_drafts
SELECT * FROM drafts WHERE transformation_id = ? ORDER BY updated_at DESC;

-- name: save_evaluation_run
INSERT INTO evaluation_runs (
    eval_run_id, transformation_id, draft_id, dataset_kind, dataset_version,
    prompt_text, inference_config_json, metrics_json, mlflow_run_id,
    executed_by, created_at
) VALUES (
    :eval_run_id, :transformation_id, :draft_id, :dataset_kind, :dataset_version,
    :prompt_text, :inference_config_json, :metrics_json, :mlflow_run_id, :executed_by,
    :created_at
);

-- name: list_evaluation_runs
SELECT * FROM evaluation_runs WHERE draft_id = ? ORDER BY created_at DESC;

-- name: insert_manifest
INSERT INTO manifests (
    release_id, transformation_id, contract_version, prompt_version,
    prompt_text, model_endpoint, model_revision, inference_config_json,
    pre_processing_version, post_processing_version, manifest_json,
    base_release_id, submitted_by, submitted_at, state
) VALUES (
    :release_id, :transformation_id, :contract_version, :prompt_version, :prompt_text,
    :model_endpoint, :model_revision, :inference_config_json, :pre_processing_version,
    :post_processing_version, :manifest_json, :base_release_id, :submitted_by,
    :submitted_at, :state
);

-- name: get_manifest
SELECT manifest_json, state, base_release_id, submitted_by, submitted_at
FROM manifests WHERE release_id = ?;

-- name: list_manifests
SELECT manifest_json, state, base_release_id, submitted_by, submitted_at
FROM manifests
WHERE transformation_id = ?
ORDER BY submitted_at DESC;

-- name: update_manifest_state
UPDATE manifests SET state = ? WHERE release_id = ? AND state = ?;

-- name: resubmit_manifest_state
UPDATE manifests
SET state = ?, submitted_by = ?, submitted_at = ?, base_release_id = ?
WHERE release_id = ?;

-- name: count_recent_acceptance_runs
SELECT (
    SELECT COUNT(*) FROM acceptance_evaluation_intents
    WHERE transformation_id = :tid
      AND acceptance_dataset_version = :version
      AND created_at >= :cutoff
      AND (
          status IN ('PENDING', 'RUNNING', 'COMPLETED')
          OR (
              status = 'FAILED'
              AND (confirmed_spend_micros > 0 OR uncertain_spend_micros > 0)
          )
      )
) + (
    SELECT COUNT(*) FROM acceptance_evidence e
    WHERE e.transformation_id = :tid
      AND e.acceptance_dataset_version = :version
      AND e.created_at >= :cutoff
      AND NOT EXISTS (
          SELECT 1 FROM acceptance_evaluation_intents i
          WHERE i.evidence_id = e.evidence_id
      )
);

-- name: create_acceptance_evaluation_intent
INSERT INTO intents (
    kind, intent_id, transformation_id, release_id, execution_plan_id,
    acceptance_dataset_version, status,
    reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
    cost_bound_violated, evidence_id, worker_id, lease_expires_at, claim_generation,
    error_message, created_by, created_at, finished_at
) VALUES (
    'acceptance', :eval_intent_id, :transformation_id, :release_id, :execution_plan_id,
    :acceptance_dataset_version, :status, :reserved_budget_micros,
    :confirmed_spend_micros, :uncertain_spend_micros, :cost_bound_violated,
    :evidence_id, :worker_id, :lease_expires_at, :claim_generation, :error_message,
    :created_by, :created_at, :finished_at
);

-- name: get_acceptance_evaluation_intent
SELECT * FROM acceptance_evaluation_intents WHERE eval_intent_id = ?;

-- name: list_acceptance_evaluation_intents
SELECT * FROM acceptance_evaluation_intents WHERE release_id = ?
ORDER BY created_at DESC;

-- name: has_active_run_or_matching_evidence
SELECT EXISTS (
    SELECT 1 FROM acceptance_evaluation_intents
    WHERE release_id = :release AND acceptance_dataset_version = :version
      AND status IN ('PENDING', 'RUNNING')
) OR EXISTS (
    SELECT 1 FROM acceptance_evidence
    WHERE release_id = :release AND acceptance_dataset_version = :version
      AND acceptance_dataset_hash = :hash AND evaluation_impl_version = :impl
      AND (baseline_release_id = :baseline
           OR (baseline_release_id IS NULL AND :baseline IS NULL))
);

-- name: expired_acceptance
SELECT intent_id FROM intents
WHERE kind = 'acceptance' AND lease_expires_at <= :now
  AND (:tid IS NULL OR transformation_id = :tid)
  AND (:release IS NULL OR release_id = :release);

-- name: abandoned_attempts
SELECT attempt_id FROM execution_attempts WHERE execution_intent_id = :execution;

-- name: expire_work
UPDATE {table}
SET {state} = 'FAILED',
    uncertain_spend_micros = uncertain_spend_micros + reserved_budget_micros,
    reserved_budget_micros = 0, finished_at = :now,
    error_message = COALESCE(error_message, 'Lease expired (worker crash or stall)')
WHERE {state} IN ('PENDING', 'RUNNING') AND {pk} IN ({scope});

-- name: complete_acceptance_evaluation_intent
UPDATE intents
SET status = 'COMPLETED',
    reserved_budget_micros = 0,
    confirmed_spend_micros = :confirmed,
    uncertain_spend_micros = 0,
    evidence_id = :evidence,
    finished_at = :now
WHERE kind = 'acceptance' AND intent_id = :intent AND status = 'RUNNING'
  AND (:worker IS NULL OR worker_id = :worker)
  AND (:generation IS NULL OR claim_generation = :generation);

-- name: fail_acceptance_evaluation_intent
UPDATE intents
SET status = 'FAILED',
    reserved_budget_micros = 0,
    confirmed_spend_micros = :confirmed,
    uncertain_spend_micros = :uncertain,
    cost_bound_violated = :violated,
    error_message = :error,
    finished_at = :now
WHERE kind = 'acceptance' AND intent_id = :intent AND status = 'RUNNING'
  AND (:worker IS NULL OR worker_id = :worker)
  AND (:generation IS NULL OR claim_generation = :generation);

-- name: save_acceptance_evidence
INSERT INTO acceptance_evidence (
    evidence_id, transformation_id, release_id, acceptance_dataset_version,
    acceptance_dataset_hash, evaluation_policy_hash, evaluation_impl_version,
    baseline_release_id, baseline_evidence_id,
    metrics_json, gate_outcomes_json, gate_passed, mlflow_run_id, created_at
) VALUES (
    :evidence_id, :transformation_id, :release_id, :acceptance_dataset_version,
    :acceptance_dataset_hash, :evaluation_policy_hash, :evaluation_impl_version,
    :baseline_release_id, :baseline_evidence_id, :metrics_json, :gate_outcomes_json,
    :gate_passed, :mlflow_run_id, :created_at
);

-- name: save_evidence_details
INSERT INTO acceptance_evidence_details (
    evidence_id, record_id, slice_name, expected_sentiment,
    predicted_sentiment, error_code
) VALUES (
    :evidence_id, :record_id, :slice_name, :expected_sentiment,
    :predicted_sentiment, :error_code
);

-- name: get_latest_acceptance_evidence
SELECT * FROM acceptance_evidence
WHERE release_id = ?
ORDER BY created_at DESC LIMIT 1;

-- name: get_acceptance_evidence_by_id
SELECT * FROM acceptance_evidence WHERE evidence_id = ?;

-- name: get_comparable_acceptance_evidence
SELECT * FROM acceptance_evidence
WHERE release_id = ?
  AND acceptance_dataset_version = ?
  AND acceptance_dataset_hash = ?
  AND evaluation_impl_version = ?
ORDER BY created_at DESC LIMIT 1;

-- name: get_acceptance_details_raw
SELECT record_id, slice_name, expected_sentiment, predicted_sentiment, error_code
FROM acceptance_evidence_details
WHERE evidence_id = ?
ORDER BY record_id ASC;

-- name: save_execution_plan
INSERT INTO execution_plans (
    plan_id, transformation_id, release_id, scope, snapshot_policy,
    authorised_budget_usd, coverage_tolerance, expected_publication_generation,
    created_by, created_at
) VALUES (
    :plan_id, :transformation_id, :release_id, :scope, :snapshot_policy,
    :authorised_budget_usd, :coverage_tolerance, :expected_publication_generation,
    :created_by, :created_at
);

-- name: get_execution_plan
SELECT * FROM execution_plans WHERE plan_id = ?;

-- name: get_plan_for_release
SELECT * FROM execution_plans WHERE release_id = ?
ORDER BY created_at DESC LIMIT 1;

-- name: save_authorisation
INSERT INTO authorisations (
    authorisation_id, transformation_id, kind, actor_id, actor_email,
    reason, release_id, acceptance_evidence_id, execution_plan_id,
    expected_generation, budget_amount_usd, created_at
) VALUES (
    :authorisation_id, :transformation_id, :kind, :actor_id, :actor_email, :reason,
    :release_id, :acceptance_evidence_id, :execution_plan_id, :expected_generation,
    :budget_amount_usd, :created_at
);

-- name: get_authorisation_for_plan
SELECT * FROM authorisations
WHERE execution_plan_id = ? AND kind = ?
ORDER BY created_at DESC LIMIT 1;

-- name: create_execution_intent
INSERT INTO intents (
    kind, intent_id, transformation_id, execution_plan_id, release_id,
    authorisation_id, idempotency_token, status, worker_id,
    lease_expires_at, claim_generation, created_by, created_at
) VALUES (
    'execution', :intent_id, :transformation_id, :execution_plan_id, :release_id,
    :authorisation_id, :idempotency_token, :status, :claimed_by, :lease_expires_at,
    :claim_generation, :created_by, :created_at
);

-- name: get_execution_intent
SELECT * FROM execution_intents WHERE intent_id = ?;

-- name: get_execution_intent_by_token
SELECT * FROM execution_intents WHERE idempotency_token = ?;

-- name: list_execution_intents
SELECT * FROM execution_intents WHERE transformation_id = ?
ORDER BY created_at DESC;

-- name: assert_intent_ownership_in_tx
SELECT 1 FROM execution_intents
WHERE intent_id = :intent AND status = 'DISPATCHED'
  AND (:worker IS NULL OR worker_id = :worker)
  AND (:generation IS NULL OR claim_generation = :generation);

-- name: claim_intent
UPDATE intents SET worker_id = :worker, lease_expires_at = :expires,
    status = CASE WHEN kind = 'execution' THEN 'DISPATCHED' ELSE 'RUNNING' END,
    claim_generation = claim_generation + 1
WHERE intent_id = (
    SELECT intent_id FROM intents WHERE kind = :kind
      AND (status = 'PENDING' OR (status = 'DISPATCHED' AND lease_expires_at <= :now))
      AND (:tid IS NULL OR transformation_id = :tid)
      AND (:intent IS NULL OR intent_id = :intent)
    ORDER BY created_at LIMIT 1
)
RETURNING intent_id, claim_generation;

-- name: renew_lease
UPDATE intents SET lease_expires_at = ?
WHERE intent_id = ? AND kind = 'execution' AND status IN ('DISPATCHED', 'RUNNING')
  AND worker_id = ? AND claim_generation = ?;

-- name: update_execution_intent_status
UPDATE intents SET status = :status
WHERE kind = 'execution' AND intent_id = :intent
  AND (:worker IS NULL OR worker_id = :worker)
  AND (:generation IS NULL OR claim_generation = :generation);

-- name: plan_budget
SELECT authorised_budget_usd FROM execution_plans WHERE plan_id = ?;

-- name: plan_extensions
SELECT budget_amount_usd
FROM authorisations
WHERE execution_plan_id = ? AND kind = ? AND budget_amount_usd IS NOT NULL;

-- name: plan_spend
SELECT COALESCE(
    SUM(confirmed_spend_micros + uncertain_spend_micros + reserved_budget_micros),
    0
)
FROM execution_attempts
WHERE execution_plan_id = ?;

-- name: has_unresolved_plan_cost_bound_violation
SELECT MAX(cost_bound_violated_at), (
    SELECT MAX(created_at) FROM authorisations
    WHERE execution_plan_id = :plan AND kind = :kind
)
FROM execution_attempts
WHERE execution_plan_id = :plan AND cost_bound_violated = 1;

-- name: insert_attempt_row
INSERT INTO execution_attempts (
    attempt_id, execution_plan_id, execution_intent_id, transformation_id,
    release_id, state, source_snapshot_ref, estimated_cost_usd,
    reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
    cost_bound_violated, cost_bound_violated_at, worker_id, claim_generation,
    error_message, started_at, finished_at
) VALUES (
    :attempt_id, :execution_plan_id, :execution_intent_id, :transformation_id,
    :release_id, :state, :source_snapshot_ref, :estimated_cost_usd,
    :reserved_budget_micros, :confirmed_spend_micros, :uncertain_spend_micros,
    :cost_bound_violated, :cost_bound_violated_at, :worker_id, :claim_generation,
    :error_message, :started_at, :finished_at
);

-- name: attempt_budget_in_tx
SELECT execution_intent_id, state, reserved_budget_micros,
       confirmed_spend_micros, uncertain_spend_micros
FROM execution_attempts WHERE attempt_id = ?;

-- name: finalize_execution_attempt
UPDATE execution_attempts
SET state = ?,
    reserved_budget_micros = 0,
    confirmed_spend_micros = ?,
    uncertain_spend_micros = ?,
    error_message = ?,
    finished_at = ?
WHERE attempt_id = ? AND (? = 0 OR state = 'RUNNING');

-- name: reserve_additional_chunk_budget
UPDATE execution_attempts
SET reserved_budget_micros = ?
WHERE attempt_id = ?;

-- name: get_execution_attempt
SELECT * FROM execution_attempts WHERE attempt_id = ?;

-- name: get_latest_attempt_for_plan
SELECT * FROM execution_attempts WHERE execution_plan_id = ?
ORDER BY COALESCE(started_at, finished_at) DESC LIMIT 1;

-- name: create_publication_intent
INSERT INTO intents (
    kind, intent_id, transformation_id, release_id, authorisation_id,
    authorisation_kind, execution_plan_id, execution_attempt_id,
    expected_generation, status, created_by, created_at, finished_at
) VALUES (
    'publication', :publication_id, :transformation_id, :release_id, :authorisation_id,
    :authorisation_kind, :execution_plan_id, :execution_attempt_id,
    :expected_generation, :status, :created_by, :created_at, :reconciled_at
);

-- name: update_publication_intent_status
UPDATE intents SET status = ?, finished_at = ?
WHERE kind = 'publication' AND intent_id = ?;

-- name: get_publication_intent
SELECT * FROM publication_intents WHERE publication_id = ?;

-- name: list_pending_publication_intents
SELECT * FROM publication_intents
WHERE status = 'PENDING' AND (? IS NULL OR transformation_id = ?)
ORDER BY created_at ASC;

-- name: record_audit_event
INSERT INTO audit_events (
    event_id, transformation_id, event_type, actor_user_id, actor_email,
    acting_principal, object_id, details_json, created_at
) VALUES (
    :event_id, :transformation_id, :event_type, :actor_user_id, :actor_email,
    :acting_principal, :object_id, :details_json, :created_at
);

-- name: list_audit_events
SELECT * FROM audit_events
WHERE transformation_id = ?
ORDER BY created_at ASC;

-- name: invalid_approval
WITH pubs AS (
    SELECT value ->> '$.publication_id' AS pub_id, value ->> '$.release_id' AS release,
           value ->> '$.authorisation_id' AS auth,
           value ->> '$.authorisation_kind' AS kind,
           value ->> '$.execution_plan_id' AS plan,
           value ->> '$.execution_attempt_id' AS attempt,
           value ->> '$.previous_generation' AS prev
    FROM json_each(?)
)
SELECT p.pub_id FROM pubs p
LEFT JOIN manifests m ON m.release_id = p.release
LEFT JOIN authorisations a ON a.authorisation_id = p.auth
LEFT JOIN execution_attempts x ON x.attempt_id = p.attempt
WHERE m.release_id IS NULL OR a.authorisation_id IS NULL
   OR a.kind <> p.kind OR a.release_id <> p.release
   OR a.expected_generation IS NOT p.prev
   OR (p.kind = 'ROLLBACK' AND p.prev = 0)
   OR (p.kind = 'PUBLISH_NEW_RELEASE' AND (
        m.state <> 'APPROVED' OR x.state IS NOT 'SUCCEEDED'
        OR x.release_id <> p.release OR x.execution_plan_id IS NOT p.plan
        OR a.execution_plan_id IS NOT p.plan OR (? AND a.actor_id = m.submitted_by)
   ))
LIMIT 1;

-- name: attempt_ids
SELECT attempt_id FROM execution_attempts WHERE transformation_id = ?;

-- name: over_budget
WITH extensions AS (
    SELECT execution_plan_id, sum(usd_to_micros_floor(budget_amount_usd)) AS extra,
           max(created_at) AS granted
    FROM authorisations WHERE kind = 'CONTINUE_AFTER_BUDGET_EXHAUSTION'
      AND budget_amount_usd IS NOT NULL GROUP BY execution_plan_id
), spend AS (
    SELECT execution_plan_id, sum(reserved_budget_micros) AS reserved,
           sum(confirmed_spend_micros + uncertain_spend_micros
               + reserved_budget_micros) AS used,
           max(cost_bound_violated) AS violated, max(cost_bound_violated_at) AS violation,
           max(started_at) AS latest_start
    FROM execution_attempts GROUP BY execution_plan_id
)
SELECT plan_id FROM execution_plans p
JOIN spend s ON s.execution_plan_id = p.plan_id
LEFT JOIN extensions e ON e.execution_plan_id = p.plan_id
WHERE p.transformation_id = ?
  AND used > usd_to_micros_floor(authorised_budget_usd) + coalesce(extra, 0)
  AND (NOT violated OR (violation IS NOT NULL AND coalesce(granted, '') <= violation
       AND (reserved > 0 OR latest_start > violation)))
LIMIT 1;
