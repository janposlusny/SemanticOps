-- name: contracts
CREATE TABLE IF NOT EXISTS contracts (
    transformation_id TEXT NOT NULL,
    contract_version TEXT NOT NULL,
    contract_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (transformation_id, contract_version)
);

-- name: drafts
CREATE TABLE IF NOT EXISTS drafts (
    draft_id TEXT PRIMARY KEY,
    transformation_id TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    inference_config_json TEXT NOT NULL,
    notes TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- name: evaluation_runs
CREATE TABLE IF NOT EXISTS evaluation_runs (
    eval_run_id TEXT PRIMARY KEY,
    transformation_id TEXT NOT NULL,
    draft_id TEXT NOT NULL REFERENCES drafts (draft_id),
    dataset_kind TEXT NOT NULL CHECK (dataset_kind IN ('exploration', 'validation')),
    dataset_version TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    inference_config_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    mlflow_run_id TEXT,
    executed_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- name: manifests
CREATE TABLE IF NOT EXISTS manifests (
    release_id TEXT PRIMARY KEY,
    transformation_id TEXT NOT NULL,
    contract_version TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    model_endpoint TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    inference_config_json TEXT NOT NULL,
    pre_processing_version TEXT NOT NULL,
    post_processing_version TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    base_release_id TEXT,
    submitted_by TEXT NOT NULL,
    submitted_at TEXT NOT NULL,
    state TEXT NOT NULL CHECK (
        state IN ('SUBMITTED', 'APPROVED', 'REJECTED', 'SUPERSEDED', 'WITHDRAWN')
    )
);

-- name: acceptance_evidence
CREATE TABLE IF NOT EXISTS acceptance_evidence (
    evidence_id TEXT PRIMARY KEY,
    transformation_id TEXT NOT NULL,
    release_id TEXT NOT NULL REFERENCES manifests (release_id),
    acceptance_dataset_version TEXT NOT NULL,
    acceptance_dataset_hash TEXT NOT NULL,
    evaluation_policy_hash TEXT NOT NULL,
    evaluation_impl_version TEXT NOT NULL,
    baseline_release_id TEXT,
    baseline_evidence_id TEXT,
    metrics_json TEXT NOT NULL,
    gate_outcomes_json TEXT NOT NULL,
    gate_passed INTEGER NOT NULL CHECK (gate_passed IN (0, 1)),
    mlflow_run_id TEXT,
    created_at TEXT NOT NULL
);

-- name: acceptance_evidence_details
CREATE TABLE IF NOT EXISTS acceptance_evidence_details (
    evidence_id TEXT NOT NULL REFERENCES acceptance_evidence (evidence_id),
    record_id TEXT NOT NULL,
    slice_name TEXT NOT NULL,
    expected_sentiment TEXT NOT NULL,
    predicted_sentiment TEXT,
    error_code TEXT,
    PRIMARY KEY (evidence_id, record_id)
);

-- name: execution_plans
CREATE TABLE IF NOT EXISTS execution_plans (
    plan_id TEXT PRIMARY KEY,
    transformation_id TEXT NOT NULL,
    release_id TEXT NOT NULL REFERENCES manifests (release_id),
    scope TEXT NOT NULL,
    snapshot_policy TEXT NOT NULL,
    authorised_budget_usd REAL NOT NULL CHECK (authorised_budget_usd > 0),
    coverage_tolerance REAL NOT NULL CHECK (coverage_tolerance >= 0.0),
    expected_publication_generation INTEGER NOT NULL
        CHECK (expected_publication_generation >= 0),
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- name: authorisations
CREATE TABLE IF NOT EXISTS authorisations (
    authorisation_id TEXT PRIMARY KEY,
    transformation_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    actor_email TEXT NOT NULL,
    reason TEXT NOT NULL,
    release_id TEXT NOT NULL,
    acceptance_evidence_id TEXT,
    execution_plan_id TEXT,
    expected_generation INTEGER,
    budget_amount_usd REAL,
    created_at TEXT NOT NULL
);

-- name: uq_publish_auth_per_plan
CREATE UNIQUE INDEX IF NOT EXISTS uq_publish_auth_per_plan
    ON authorisations (execution_plan_id)
    WHERE kind = 'PUBLISH_NEW_RELEASE' AND execution_plan_id IS NOT NULL;

-- name: intents
CREATE TABLE IF NOT EXISTS intents (
    intent_id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL,
    transformation_id TEXT NOT NULL,
    release_id TEXT NOT NULL REFERENCES manifests (release_id),
    execution_plan_id TEXT REFERENCES execution_plans (plan_id),
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    worker_id TEXT,
    lease_expires_at TEXT,
    claim_generation INTEGER NOT NULL DEFAULT 0,
    finished_at TEXT,
    error_message TEXT,
    acceptance_dataset_version TEXT,
    evidence_id TEXT REFERENCES acceptance_evidence (evidence_id),
    reserved_budget_micros INTEGER NOT NULL DEFAULT 0 CHECK (reserved_budget_micros >= 0),
    confirmed_spend_micros INTEGER NOT NULL DEFAULT 0 CHECK (confirmed_spend_micros >= 0),
    uncertain_spend_micros INTEGER NOT NULL DEFAULT 0 CHECK (uncertain_spend_micros >= 0),
    cost_bound_violated INTEGER NOT NULL DEFAULT 0 CHECK (cost_bound_violated IN (0, 1)),
    idempotency_token TEXT UNIQUE CHECK (length(idempotency_token) <= 64),
    authorisation_id TEXT REFERENCES authorisations (authorisation_id),
    authorisation_kind TEXT,
    execution_attempt_id TEXT,
    expected_generation INTEGER CHECK (expected_generation >= 0),
    UNIQUE (intent_id, kind),
    CHECK (
        (kind = 'acceptance' AND acceptance_dataset_version IS NOT NULL
         AND status IN ('PENDING', 'RUNNING', 'COMPLETED', 'FAILED'))
        OR (kind = 'execution' AND execution_plan_id IS NOT NULL
            AND authorisation_id IS NOT NULL AND idempotency_token IS NOT NULL
            AND status IN ('PENDING', 'DISPATCHED', 'COMPLETED', 'FAILED'))
        OR (kind = 'publication' AND authorisation_id IS NOT NULL
            AND authorisation_kind IS NOT NULL AND expected_generation IS NOT NULL
            AND status IN ('PENDING', 'CONFIRMED', 'FAILED', 'SUPERSEDED_STALE'))
    )
);

-- name: uq_active_publication
CREATE UNIQUE INDEX IF NOT EXISTS uq_active_publication
    ON intents (transformation_id, expected_generation)
    WHERE kind = 'publication' AND status IN ('PENDING', 'CONFIRMED');

-- name: execution_intents
CREATE VIEW IF NOT EXISTS execution_intents AS
    SELECT *, worker_id AS claimed_by FROM intents WHERE kind = 'execution';

-- name: acceptance_evaluation_intents
CREATE VIEW IF NOT EXISTS acceptance_evaluation_intents AS
    SELECT *, intent_id AS eval_intent_id FROM intents WHERE kind = 'acceptance';

-- name: publication_intents
CREATE VIEW IF NOT EXISTS publication_intents AS
    SELECT *, intent_id AS publication_id, finished_at AS reconciled_at
    FROM intents WHERE kind = 'publication';

-- name: execution_attempts
CREATE TABLE IF NOT EXISTS execution_attempts (
    attempt_id TEXT PRIMARY KEY,
    execution_plan_id TEXT NOT NULL REFERENCES execution_plans (plan_id),
    execution_intent_id TEXT NOT NULL,
    transformation_id TEXT NOT NULL,
    release_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK (
        state IN (
            'PENDING', 'RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELLED', 'BUDGET_EXHAUSTED'
        )
    ),
    source_snapshot_ref TEXT,
    estimated_cost_usd REAL NOT NULL,
    reserved_budget_micros INTEGER NOT NULL DEFAULT 0 CHECK (reserved_budget_micros >= 0),
    confirmed_spend_micros INTEGER NOT NULL DEFAULT 0 CHECK (confirmed_spend_micros >= 0),
    uncertain_spend_micros INTEGER NOT NULL DEFAULT 0 CHECK (uncertain_spend_micros >= 0),
    cost_bound_violated INTEGER NOT NULL DEFAULT 0 CHECK (cost_bound_violated IN (0, 1)),
    cost_bound_violated_at TEXT,
    worker_id TEXT,
    claim_generation INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    started_at TEXT,
    finished_at TEXT,
    intent_kind TEXT NOT NULL DEFAULT 'execution' CHECK (intent_kind = 'execution'),
    FOREIGN KEY (execution_intent_id, intent_kind) REFERENCES intents (intent_id, kind)
);

-- name: audit_events
CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    transformation_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor_user_id TEXT NOT NULL,
    actor_email TEXT NOT NULL,
    acting_principal TEXT NOT NULL,
    object_id TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
