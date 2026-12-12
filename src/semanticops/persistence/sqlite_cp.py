"""Explicit SQLite control-plane persistence functions (ADR-0001, ADR-0003)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from semanticops.domain.models import (
    AcceptanceEvaluationIntent,
    AcceptanceEvidence,
    AcceptanceFailureDetail,
    AttemptState,
    AuditEvent,
    Authorisation,
    AuthorisationKind,
    CostBoundViolationError,
    Draft,
    EvaluationMetrics,
    EvaluationRun,
    ExecutionAttempt,
    ExecutionIntent,
    ExecutionPlan,
    InferenceConfig,
    ManifestState,
    PublicationIntent,
    StaleOwnershipError,
    StateTransitionError,
    TransformationContract,
    TransformationManifest,
    utc_now,
)
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil, usd_to_micros_floor


def connect_cp(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = False) -> Iterator[None]:
    """Run SQLite operations atomically, joining an active transaction if present."""
    if conn.in_transaction:
        yield
        return
    conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
    try:
        yield
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def init_cp_schema(conn: sqlite3.Connection) -> None:
    """Create all control-plane tables using portable SQL (no engine-specific locks)."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS contracts (
            transformation_id TEXT NOT NULL,
            contract_version TEXT NOT NULL,
            contract_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (transformation_id, contract_version)
        );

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

        CREATE TABLE IF NOT EXISTS evaluation_runs (
            eval_run_id TEXT PRIMARY KEY,
            transformation_id TEXT NOT NULL,
            draft_id TEXT NOT NULL REFERENCES drafts(draft_id),
            dataset_kind TEXT NOT NULL CHECK (dataset_kind IN ('exploration', 'validation')),
            dataset_version TEXT NOT NULL,
            prompt_text TEXT NOT NULL,
            inference_config_json TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            mlflow_run_id TEXT,
            executed_by TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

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

        CREATE TABLE IF NOT EXISTS acceptance_evidence (
            evidence_id TEXT PRIMARY KEY,
            transformation_id TEXT NOT NULL,
            release_id TEXT NOT NULL REFERENCES manifests(release_id),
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

        CREATE TABLE IF NOT EXISTS acceptance_evidence_details (
            evidence_id TEXT NOT NULL REFERENCES acceptance_evidence(evidence_id),
            record_id TEXT NOT NULL,
            slice_name TEXT NOT NULL,
            expected_sentiment TEXT NOT NULL,
            predicted_sentiment TEXT,
            error_code TEXT,
            PRIMARY KEY (evidence_id, record_id)
        );

        CREATE TABLE IF NOT EXISTS acceptance_evaluation_intents (
            eval_intent_id TEXT PRIMARY KEY,
            transformation_id TEXT NOT NULL,
            release_id TEXT NOT NULL REFERENCES manifests(release_id),
            execution_plan_id TEXT REFERENCES execution_plans(plan_id),
            acceptance_dataset_version TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('PENDING', 'RUNNING', 'COMPLETED', 'FAILED')),
            reserved_budget_micros INTEGER NOT NULL DEFAULT 0 CHECK (reserved_budget_micros >= 0),
            confirmed_spend_micros INTEGER NOT NULL DEFAULT 0 CHECK (confirmed_spend_micros >= 0),
            uncertain_spend_micros INTEGER NOT NULL DEFAULT 0 CHECK (uncertain_spend_micros >= 0),
            cost_bound_violated INTEGER NOT NULL DEFAULT 0 CHECK (cost_bound_violated IN (0, 1)),
            evidence_id TEXT REFERENCES acceptance_evidence(evidence_id),
            worker_id TEXT,
            lease_expires_at TEXT,
            claim_generation INTEGER NOT NULL DEFAULT 1,
            error_message TEXT,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL,
            finished_at TEXT
        );

        CREATE TABLE IF NOT EXISTS execution_plans (
            plan_id TEXT PRIMARY KEY,
            transformation_id TEXT NOT NULL,
            release_id TEXT NOT NULL REFERENCES manifests(release_id),
            scope TEXT NOT NULL,
            snapshot_policy TEXT NOT NULL,
            authorised_budget_usd REAL NOT NULL CHECK (authorised_budget_usd > 0),
            coverage_tolerance REAL NOT NULL CHECK (coverage_tolerance >= 0.0),
            expected_publication_generation INTEGER NOT NULL
                CHECK (expected_publication_generation >= 0),
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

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

        CREATE UNIQUE INDEX IF NOT EXISTS uq_publish_auth_per_plan
            ON authorisations(execution_plan_id)
            WHERE kind = 'PUBLISH_NEW_RELEASE' AND execution_plan_id IS NOT NULL;

        CREATE TABLE IF NOT EXISTS execution_intents (
            intent_id TEXT PRIMARY KEY,
            transformation_id TEXT NOT NULL,
            execution_plan_id TEXT NOT NULL REFERENCES execution_plans(plan_id),
            release_id TEXT NOT NULL,
            authorisation_id TEXT NOT NULL REFERENCES authorisations(authorisation_id),
            idempotency_token TEXT NOT NULL UNIQUE CHECK (length(idempotency_token) <= 64),
            status TEXT NOT NULL CHECK (status IN ('PENDING', 'DISPATCHED', 'COMPLETED', 'FAILED')),
            claimed_by TEXT,
            lease_expires_at TEXT,
            claim_generation INTEGER NOT NULL DEFAULT 0,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS execution_attempts (
            attempt_id TEXT PRIMARY KEY,
            execution_plan_id TEXT NOT NULL REFERENCES execution_plans(plan_id),
            execution_intent_id TEXT NOT NULL REFERENCES execution_intents(intent_id),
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
            finished_at TEXT
        );

        CREATE TABLE IF NOT EXISTS attempt_chunk_settlements (
            attempt_id TEXT NOT NULL REFERENCES execution_attempts(attempt_id),
            settlement_key TEXT NOT NULL,
            released_reserve_micros INTEGER NOT NULL CHECK (released_reserve_micros >= 0),
            confirmed_spend_micros INTEGER NOT NULL CHECK (confirmed_spend_micros >= 0),
            uncertain_spend_micros INTEGER NOT NULL CHECK (uncertain_spend_micros >= 0),
            cost_bound_violated INTEGER NOT NULL DEFAULT 0 CHECK (cost_bound_violated IN (0, 1)),
            reconciled INTEGER NOT NULL DEFAULT 0 CHECK (reconciled IN (0, 1)),
            settled_at TEXT NOT NULL,
            PRIMARY KEY (attempt_id, settlement_key)
        );

        CREATE TABLE IF NOT EXISTS publication_intents (
            publication_id TEXT PRIMARY KEY,
            transformation_id TEXT NOT NULL,
            release_id TEXT NOT NULL,
            authorisation_id TEXT NOT NULL REFERENCES authorisations(authorisation_id),
            authorisation_kind TEXT NOT NULL,
            execution_plan_id TEXT,
            execution_attempt_id TEXT,
            expected_generation INTEGER NOT NULL CHECK (expected_generation >= 0),
            status TEXT NOT NULL CHECK (
                status IN ('PENDING', 'CONFIRMED', 'FAILED', 'SUPERSEDED_STALE')
            ),
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL,
            reconciled_at TEXT
        );

        CREATE UNIQUE INDEX IF NOT EXISTS uq_active_pub_intent_gen
            ON publication_intents(transformation_id, expected_generation)
            WHERE status IN ('PENDING', 'CONFIRMED');

        CREATE TABLE IF NOT EXISTS production_spend_ledger (
            spend_id TEXT PRIMARY KEY,
            transformation_id TEXT NOT NULL,
            spend_date TEXT NOT NULL,
            amount_usd REAL NOT NULL CHECK (amount_usd >= 0.0),
            created_at TEXT NOT NULL
        );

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
        """
    )


def save_contract(conn: sqlite3.Connection, contract: TransformationContract) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO contracts(transformation_id, contract_version, contract_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(transformation_id, contract_version) DO NOTHING
            """,
            (
                contract.transformation_id,
                contract.contract_version,
                contract.model_dump_json(),
                utc_now().isoformat(),
            ),
        )


def get_latest_contract(conn: sqlite3.Connection, transformation_id: str) -> TransformationContract:
    row = conn.execute(
        """
        SELECT contract_json FROM contracts
        WHERE transformation_id = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        (transformation_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown transformation contract: {transformation_id}")
    return TransformationContract.model_validate_json(row[0])


def save_draft(conn: sqlite3.Connection, draft: Draft) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO drafts(
                draft_id, transformation_id, prompt_text, inference_config_json,
                notes, created_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(draft_id) DO UPDATE SET
                prompt_text = excluded.prompt_text,
                inference_config_json = excluded.inference_config_json,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            """,
            (
                draft.draft_id,
                draft.transformation_id,
                draft.prompt_text,
                draft.inference_config.model_dump_json(),
                draft.notes,
                draft.created_by,
                draft.created_at.isoformat(),
                draft.updated_at.isoformat(),
            ),
        )


def get_draft(conn: sqlite3.Connection, draft_id: str) -> Draft:
    row = conn.execute(
        """
        SELECT draft_id, transformation_id, prompt_text, inference_config_json,
               notes, created_by, created_at, updated_at
        FROM drafts WHERE draft_id = ?
        """,
        (draft_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Draft not found: {draft_id}")
    return Draft(
        draft_id=row[0],
        transformation_id=row[1],
        prompt_text=row[2],
        inference_config=InferenceConfig.model_validate_json(row[3]),
        notes=row[4],
        created_by=row[5],
        created_at=datetime.fromisoformat(row[6]),
        updated_at=datetime.fromisoformat(row[7]),
    )


def list_drafts(conn: sqlite3.Connection, transformation_id: str) -> list[Draft]:
    rows = conn.execute(
        """
        SELECT draft_id, transformation_id, prompt_text, inference_config_json,
               notes, created_by, created_at, updated_at
        FROM drafts WHERE transformation_id = ?
        ORDER BY updated_at DESC
        """,
        (transformation_id,),
    ).fetchall()
    return [
        Draft(
            draft_id=r[0],
            transformation_id=r[1],
            prompt_text=r[2],
            inference_config=InferenceConfig.model_validate_json(r[3]),
            notes=r[4],
            created_by=r[5],
            created_at=datetime.fromisoformat(r[6]),
            updated_at=datetime.fromisoformat(r[7]),
        )
        for r in rows
    ]


def save_evaluation_run(conn: sqlite3.Connection, run: EvaluationRun) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO evaluation_runs(
                eval_run_id, transformation_id, draft_id, dataset_kind, dataset_version,
                prompt_text, inference_config_json, metrics_json, mlflow_run_id,
                executed_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run.eval_run_id,
                run.transformation_id,
                run.draft_id,
                run.dataset_kind,
                run.dataset_version,
                run.prompt_text,
                run.inference_config.model_dump_json(),
                run.metrics.model_dump_json(),
                run.mlflow_run_id,
                run.executed_by,
                run.created_at.isoformat(),
            ),
        )


def list_evaluation_runs(conn: sqlite3.Connection, draft_id: str) -> list[EvaluationRun]:
    rows = conn.execute(
        """
        SELECT eval_run_id, transformation_id, draft_id, dataset_kind, dataset_version,
               prompt_text, inference_config_json, metrics_json, mlflow_run_id,
               executed_by, created_at
        FROM evaluation_runs WHERE draft_id = ?
        ORDER BY created_at DESC
        """,
        (draft_id,),
    ).fetchall()
    return [
        EvaluationRun(
            eval_run_id=r[0],
            transformation_id=r[1],
            draft_id=r[2],
            dataset_kind=r[3],
            dataset_version=r[4],
            prompt_text=r[5],
            inference_config=InferenceConfig.model_validate_json(r[6]),
            metrics=EvaluationMetrics.model_validate_json(r[7]),
            mlflow_run_id=r[8],
            executed_by=r[9],
            created_at=datetime.fromisoformat(r[10]),
        )
        for r in rows
    ]


def insert_manifest(conn: sqlite3.Connection, manifest: TransformationManifest) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO manifests(
                release_id, transformation_id, contract_version, prompt_version,
                prompt_text, model_endpoint, model_revision, inference_config_json,
                pre_processing_version, post_processing_version, manifest_json,
                base_release_id, submitted_by, submitted_at, state
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                manifest.release_id,
                manifest.transformation_id,
                manifest.contract_version,
                manifest.prompt_version,
                manifest.prompt_text,
                manifest.model_endpoint,
                manifest.model_revision,
                manifest.inference_config.model_dump_json(),
                manifest.pre_processing_version,
                manifest.post_processing_version,
                manifest.model_dump_json(),
                manifest.base_release_id,
                manifest.submitted_by,
                manifest.submitted_at.isoformat(),
                manifest.state.value,
            ),
        )


def _hydrate_manifest_row(row: tuple[Any, ...]) -> TransformationManifest:
    manifest = TransformationManifest.model_validate_json(row[0])
    return manifest.model_copy(
        update={
            "state": ManifestState(row[1]),
            "base_release_id": str(row[2]) if row[2] is not None else None,
            "submitted_by": str(row[3]),
            "submitted_at": datetime.fromisoformat(str(row[4])),
        }
    )


def get_manifest(conn: sqlite3.Connection, release_id: str) -> TransformationManifest:
    row = conn.execute(
        """
        SELECT manifest_json, state, base_release_id, submitted_by, submitted_at
        FROM manifests WHERE release_id = ?
        """,
        (release_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Manifest not found: {release_id}")
    return _hydrate_manifest_row(row)


def list_manifests(
    conn: sqlite3.Connection, transformation_id: str
) -> list[TransformationManifest]:
    rows = conn.execute(
        """
        SELECT manifest_json, state, base_release_id, submitted_by, submitted_at
        FROM manifests
        WHERE transformation_id = ?
        ORDER BY submitted_at DESC
        """,
        (transformation_id,),
    ).fetchall()
    return [_hydrate_manifest_row(r) for r in rows]


def update_manifest_state(
    conn: sqlite3.Connection,
    release_id: str,
    expected_state: ManifestState,
    new_state: ManifestState,
) -> None:
    with transaction(conn):
        cur = conn.execute(
            "UPDATE manifests SET state = ? WHERE release_id = ? AND state = ?",
            (new_state.value, release_id, expected_state.value),
        )
        if cur.rowcount != 1:
            raise StateTransitionError(
                f"Manifest {release_id} state transition {expected_state} -> {new_state} failed"
            )


def resubmit_manifest_state(
    conn: sqlite3.Connection,
    release_id: str,
    *,
    submitted_by: str,
    submitted_at: datetime,
    base_release_id: str | None,
) -> None:
    """Re-open an unpublished content-addressed manifest for a fresh submission plan."""
    with transaction(conn):
        cur = conn.execute(
            """
            UPDATE manifests
            SET state = ?, submitted_by = ?, submitted_at = ?, base_release_id = ?
            WHERE release_id = ?
            """,
            (
                ManifestState.SUBMITTED.value,
                submitted_by,
                submitted_at.isoformat(),
                base_release_id,
                release_id,
            ),
        )
        if cur.rowcount != 1:
            raise KeyError(f"Manifest not found: {release_id}")


def count_recent_acceptance_runs(
    conn: sqlite3.Connection,
    transformation_id: str,
    acceptance_dataset_version: str,
    window_hours: int,
) -> int:
    cutoff = (utc_now() - timedelta(hours=window_hours)).isoformat()
    row = conn.execute(
        """
        SELECT (
            SELECT COUNT(*) FROM acceptance_evaluation_intents
            WHERE transformation_id = ?
              AND acceptance_dataset_version = ?
              AND created_at >= ?
              AND (
                  status IN ('PENDING', 'RUNNING', 'COMPLETED')
                  OR (
                      status = 'FAILED'
                      AND (confirmed_spend_micros > 0 OR uncertain_spend_micros > 0)
                  )
              )
        ) + (
            SELECT COUNT(*) FROM acceptance_evidence e
            WHERE e.transformation_id = ?
              AND e.acceptance_dataset_version = ?
              AND e.created_at >= ?
              AND NOT EXISTS (
                  SELECT 1 FROM acceptance_evaluation_intents i
                  WHERE i.evidence_id = e.evidence_id
              )
        )
        """,
        (
            transformation_id,
            acceptance_dataset_version,
            cutoff,
            transformation_id,
            acceptance_dataset_version,
            cutoff,
        ),
    ).fetchone()
    return int(row[0]) if row is not None else 0


def create_acceptance_evaluation_intent(
    conn: sqlite3.Connection, intent: AcceptanceEvaluationIntent
) -> None:
    res_micros = usd_to_micros_ceil(intent.reserved_budget_usd)
    conf_micros = usd_to_micros_ceil(intent.confirmed_spend_usd)
    unc_micros = usd_to_micros_ceil(intent.uncertain_spend_usd)
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO acceptance_evaluation_intents(
                eval_intent_id, transformation_id, release_id, execution_plan_id,
                acceptance_dataset_version, status,
                reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
                cost_bound_violated, evidence_id, worker_id, lease_expires_at, claim_generation,
                error_message, created_by, created_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                intent.eval_intent_id,
                intent.transformation_id,
                intent.release_id,
                intent.execution_plan_id,
                intent.acceptance_dataset_version,
                intent.status,
                res_micros,
                conf_micros,
                unc_micros,
                1 if intent.cost_bound_violated else 0,
                intent.evidence_id,
                intent.worker_id,
                intent.lease_expires_at.isoformat() if intent.lease_expires_at else None,
                intent.claim_generation,
                intent.error_message,
                intent.created_by,
                intent.created_at.isoformat(),
                intent.finished_at.isoformat() if intent.finished_at else None,
            ),
        )


def _row_to_acceptance_intent(row: tuple[Any, ...]) -> AcceptanceEvaluationIntent:
    return AcceptanceEvaluationIntent(
        eval_intent_id=str(row[0]),
        transformation_id=str(row[1]),
        release_id=str(row[2]),
        execution_plan_id=str(row[3]) if row[3] is not None else None,
        acceptance_dataset_version=str(row[4]),
        status=row[5],
        reserved_budget_usd=micros_to_usd(int(row[6])),
        confirmed_spend_usd=micros_to_usd(int(row[7])),
        uncertain_spend_usd=micros_to_usd(int(row[8])),
        cost_bound_violated=bool(row[9]),
        evidence_id=str(row[10]) if row[10] is not None else None,
        worker_id=str(row[11]) if row[11] is not None else None,
        lease_expires_at=datetime.fromisoformat(str(row[12])) if row[12] is not None else None,
        claim_generation=int(row[13]),
        error_message=str(row[14]) if row[14] is not None else None,
        created_by=str(row[15]),
        created_at=datetime.fromisoformat(str(row[16])),
        finished_at=datetime.fromisoformat(str(row[17])) if row[17] is not None else None,
    )


_ACC_INTENT_COLS = """
    eval_intent_id, transformation_id, release_id, execution_plan_id,
    acceptance_dataset_version, status,
    reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
    cost_bound_violated, evidence_id, worker_id, lease_expires_at, claim_generation,
    error_message, created_by, created_at, finished_at
""".strip()


def get_acceptance_evaluation_intent(
    conn: sqlite3.Connection, eval_intent_id: str
) -> AcceptanceEvaluationIntent:
    row = conn.execute(
        f"SELECT {_ACC_INTENT_COLS} FROM acceptance_evaluation_intents WHERE eval_intent_id = ?",
        (eval_intent_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"AcceptanceEvaluationIntent not found: {eval_intent_id}")
    return _row_to_acceptance_intent(row)


def list_acceptance_evaluation_intents(
    conn: sqlite3.Connection, release_id: str
) -> list[AcceptanceEvaluationIntent]:
    rows = conn.execute(
        f"""
        SELECT {_ACC_INTENT_COLS}
        FROM acceptance_evaluation_intents WHERE release_id = ?
        ORDER BY created_at DESC
        """,
        (release_id,),
    ).fetchall()
    return [_row_to_acceptance_intent(r) for r in rows]


def has_active_acceptance_intent(
    conn: sqlite3.Connection, release_id: str, acceptance_dataset_version: str
) -> bool:
    row = conn.execute(
        """
        SELECT 1 FROM acceptance_evaluation_intents
        WHERE release_id = ? AND acceptance_dataset_version = ?
          AND status IN ('PENDING', 'RUNNING')
        LIMIT 1
        """,
        (release_id, acceptance_dataset_version),
    ).fetchone()
    return row is not None


def has_comparable_acceptance_evidence(
    conn: sqlite3.Connection,
    *,
    release_id: str,
    acceptance_dataset_version: str,
    acceptance_dataset_hash: str,
    evaluation_impl_version: str,
    baseline_release_id: str | None,
) -> bool:
    row = conn.execute(
        """
        SELECT 1 FROM acceptance_evidence
        WHERE release_id = ?
          AND acceptance_dataset_version = ?
          AND acceptance_dataset_hash = ?
          AND evaluation_impl_version = ?
          AND (
              (? IS NULL AND baseline_release_id IS NULL)
              OR baseline_release_id = ?
          )
        LIMIT 1
        """,
        (
            release_id,
            acceptance_dataset_version,
            acceptance_dataset_hash,
            evaluation_impl_version,
            baseline_release_id,
            baseline_release_id,
        ),
    ).fetchone()
    return row is not None


def reclaim_expired_acceptance_intents(
    conn: sqlite3.Connection,
    *,
    transformation_id: str | None = None,
    release_id: str | None = None,
    now: datetime | None = None,
) -> int:
    """Reclaim expired acceptance intents, charging unresolved reserves as uncertain spend."""
    now_iso = (now or utc_now()).isoformat()
    clauses = [
        "status IN ('PENDING', 'RUNNING')",
        "lease_expires_at IS NOT NULL",
        "lease_expires_at <= ?",
    ]
    params: list[Any] = [now_iso]
    if transformation_id is not None:
        clauses.append("transformation_id = ?")
        params.append(transformation_id)
    if release_id is not None:
        clauses.append("release_id = ?")
        params.append(release_id)
    where_sql = " AND ".join(clauses)
    with transaction(conn, immediate=True):
        cur = conn.execute(
            f"""
            UPDATE acceptance_evaluation_intents
            SET status = 'FAILED',
                uncertain_spend_micros = uncertain_spend_micros + reserved_budget_micros,
                reserved_budget_micros = 0,
                error_message = COALESCE(
                    error_message, 'Acceptance lease expired (process crash or worker stall)'
                ),
                finished_at = ?
            WHERE {where_sql}
            """,
            (now_iso, *params),
        )
        return int(cur.rowcount)


def renew_acceptance_intent_lease(
    conn: sqlite3.Connection,
    eval_intent_id: str,
    *,
    worker_id: str,
    claim_generation: int,
    lease_seconds: float,
    now: datetime | None = None,
) -> None:
    """Renew an active acceptance intent lease if caller still holds ownership."""
    new_exp = ((now or utc_now()) + timedelta(seconds=lease_seconds)).isoformat()
    with transaction(conn, immediate=True):
        cur = conn.execute(
            """
            UPDATE acceptance_evaluation_intents
            SET lease_expires_at = ?
            WHERE eval_intent_id = ?
              AND status = 'RUNNING'
              AND worker_id = ?
              AND claim_generation = ?
            """,
            (new_exp, eval_intent_id, worker_id, claim_generation),
        )
        if cur.rowcount != 1:
            raise StaleOwnershipError(
                f"Lost ownership of acceptance evaluation intent {eval_intent_id}"
            )


def complete_acceptance_evaluation_intent(
    conn: sqlite3.Connection,
    eval_intent_id: str,
    *,
    evidence_id: str,
    confirmed_spend_usd: float,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> None:
    conf_micros = usd_to_micros_ceil(confirmed_spend_usd)
    clauses = ["eval_intent_id = ?", "status = 'RUNNING'"]
    params: list[Any] = [conf_micros, evidence_id, utc_now().isoformat(), eval_intent_id]
    if expected_worker_id is not None:
        clauses.append("worker_id = ?")
        params.append(expected_worker_id)
    if expected_claim_generation is not None:
        clauses.append("claim_generation = ?")
        params.append(expected_claim_generation)
    where_sql = " AND ".join(clauses)
    with transaction(conn):
        cur = conn.execute(
            f"""
            UPDATE acceptance_evaluation_intents
            SET status = 'COMPLETED',
                reserved_budget_micros = 0,
                confirmed_spend_micros = ?,
                uncertain_spend_micros = 0,
                evidence_id = ?,
                finished_at = ?
            WHERE {where_sql}
            """,
            tuple(params),
        )
        if cur.rowcount != 1:
            raise StaleOwnershipError(
                f"Cannot complete acceptance evaluation intent {eval_intent_id}: stale ownership"
            )


def fail_acceptance_evaluation_intent(
    conn: sqlite3.Connection,
    eval_intent_id: str,
    *,
    confirmed_spend_usd: float,
    uncertain_spend_usd: float,
    error_message: str,
    cost_bound_violated: bool = False,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> None:
    conf_micros = usd_to_micros_ceil(confirmed_spend_usd)
    unc_micros = usd_to_micros_ceil(uncertain_spend_usd)
    clauses = ["eval_intent_id = ?", "status = 'RUNNING'"]
    params: list[Any] = [
        conf_micros,
        unc_micros,
        1 if cost_bound_violated else 0,
        error_message,
        utc_now().isoformat(),
        eval_intent_id,
    ]
    if expected_worker_id is not None:
        clauses.append("worker_id = ?")
        params.append(expected_worker_id)
    if expected_claim_generation is not None:
        clauses.append("claim_generation = ?")
        params.append(expected_claim_generation)
    where_sql = " AND ".join(clauses)
    with transaction(conn):
        cur = conn.execute(
            f"""
            UPDATE acceptance_evaluation_intents
            SET status = 'FAILED',
                reserved_budget_micros = 0,
                confirmed_spend_micros = ?,
                uncertain_spend_micros = ?,
                cost_bound_violated = ?,
                error_message = ?,
                finished_at = ?
            WHERE {where_sql}
            """,
            tuple(params),
        )
        if cur.rowcount != 1:
            raise StaleOwnershipError(
                f"Cannot fail acceptance evaluation intent {eval_intent_id}: stale ownership"
            )


_ACC_EVIDENCE_COLS = """
    evidence_id, transformation_id, release_id, acceptance_dataset_version,
    acceptance_dataset_hash, evaluation_policy_hash, evaluation_impl_version,
    baseline_release_id, baseline_evidence_id,
    metrics_json, gate_outcomes_json, gate_passed, mlflow_run_id, created_at
""".strip()


def _row_to_acceptance_evidence(row: tuple[Any, ...]) -> AcceptanceEvidence:
    return AcceptanceEvidence(
        evidence_id=str(row[0]),
        transformation_id=str(row[1]),
        release_id=str(row[2]),
        acceptance_dataset_version=str(row[3]),
        acceptance_dataset_hash=str(row[4]),
        evaluation_policy_hash=str(row[5]),
        evaluation_impl_version=str(row[6]),
        baseline_release_id=str(row[7]) if row[7] is not None else None,
        baseline_evidence_id=str(row[8]) if row[8] is not None else None,
        metrics=EvaluationMetrics.model_validate_json(row[9]),
        gate_outcomes=json.loads(row[10]),
        gate_passed=bool(row[11]),
        mlflow_run_id=str(row[12]) if row[12] is not None else None,
        created_at=datetime.fromisoformat(str(row[13])),
    )


def save_acceptance_evidence(
    conn: sqlite3.Connection,
    evidence: AcceptanceEvidence,
    details: list[AcceptanceFailureDetail],
) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO acceptance_evidence(
                evidence_id, transformation_id, release_id, acceptance_dataset_version,
                acceptance_dataset_hash, evaluation_policy_hash, evaluation_impl_version,
                baseline_release_id, baseline_evidence_id,
                metrics_json, gate_outcomes_json, gate_passed, mlflow_run_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evidence.evidence_id,
                evidence.transformation_id,
                evidence.release_id,
                evidence.acceptance_dataset_version,
                evidence.acceptance_dataset_hash,
                evidence.evaluation_policy_hash,
                evidence.evaluation_impl_version,
                evidence.baseline_release_id,
                evidence.baseline_evidence_id,
                evidence.metrics.model_dump_json(),
                json.dumps(evidence.gate_outcomes, sort_keys=True),
                1 if evidence.gate_passed else 0,
                evidence.mlflow_run_id,
                evidence.created_at.isoformat(),
            ),
        )
        for detail in details:
            conn.execute(
                """
                INSERT INTO acceptance_evidence_details(
                    evidence_id, record_id, slice_name, expected_sentiment,
                    predicted_sentiment, error_code
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    evidence.evidence_id,
                    detail.record_id,
                    detail.slice_name,
                    detail.expected_sentiment,
                    detail.predicted_sentiment,
                    detail.error_code,
                ),
            )


def get_latest_acceptance_evidence(
    conn: sqlite3.Connection, release_id: str
) -> AcceptanceEvidence | None:
    row = conn.execute(
        f"""
        SELECT {_ACC_EVIDENCE_COLS}
        FROM acceptance_evidence
        WHERE release_id = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        (release_id,),
    ).fetchone()
    return _row_to_acceptance_evidence(row) if row is not None else None


def get_acceptance_evidence_by_id(
    conn: sqlite3.Connection, evidence_id: str
) -> AcceptanceEvidence | None:
    row = conn.execute(
        f"SELECT {_ACC_EVIDENCE_COLS} FROM acceptance_evidence WHERE evidence_id = ?",
        (evidence_id,),
    ).fetchone()
    return _row_to_acceptance_evidence(row) if row is not None else None


def get_comparable_acceptance_evidence(
    conn: sqlite3.Connection,
    *,
    release_id: str,
    acceptance_dataset_version: str,
    acceptance_dataset_hash: str,
    evaluation_impl_version: str,
) -> AcceptanceEvidence | None:
    """Return latest acceptance evidence matching dataset version, content hash, and impl."""
    row = conn.execute(
        f"""
        SELECT {_ACC_EVIDENCE_COLS}
        FROM acceptance_evidence
        WHERE release_id = ?
          AND acceptance_dataset_version = ?
          AND acceptance_dataset_hash = ?
          AND evaluation_impl_version = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        (
            release_id,
            acceptance_dataset_version,
            acceptance_dataset_hash,
            evaluation_impl_version,
        ),
    ).fetchone()
    return _row_to_acceptance_evidence(row) if row is not None else None


def get_acceptance_details_raw(
    conn: sqlite3.Connection, evidence_id: str
) -> list[AcceptanceFailureDetail]:
    rows = conn.execute(
        """
        SELECT record_id, slice_name, expected_sentiment, predicted_sentiment, error_code
        FROM acceptance_evidence_details
        WHERE evidence_id = ?
        ORDER BY record_id ASC
        """,
        (evidence_id,),
    ).fetchall()
    return [
        AcceptanceFailureDetail(
            record_id=r[0],
            slice_name=r[1],
            expected_sentiment=r[2],
            predicted_sentiment=r[3],
            error_code=r[4],
        )
        for r in rows
    ]


def save_execution_plan(conn: sqlite3.Connection, plan: ExecutionPlan) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO execution_plans(
                plan_id, transformation_id, release_id, scope, snapshot_policy,
                authorised_budget_usd, coverage_tolerance, expected_publication_generation,
                created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                plan.plan_id,
                plan.transformation_id,
                plan.release_id,
                plan.scope,
                plan.snapshot_policy,
                plan.authorised_budget_usd,
                plan.coverage_tolerance,
                plan.expected_publication_generation,
                plan.created_by,
                plan.created_at.isoformat(),
            ),
        )


def get_execution_plan(conn: sqlite3.Connection, plan_id: str) -> ExecutionPlan:
    row = conn.execute(
        """
        SELECT plan_id, transformation_id, release_id, scope, snapshot_policy,
               authorised_budget_usd, coverage_tolerance, expected_publication_generation,
               created_by, created_at
        FROM execution_plans WHERE plan_id = ?
        """,
        (plan_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"ExecutionPlan not found: {plan_id}")
    return ExecutionPlan(
        plan_id=row[0],
        transformation_id=row[1],
        release_id=row[2],
        scope=row[3],
        snapshot_policy=row[4],
        authorised_budget_usd=float(row[5]),
        coverage_tolerance=float(row[6]),
        expected_publication_generation=int(row[7]),
        created_by=row[8],
        created_at=datetime.fromisoformat(row[9]),
    )


def get_plan_for_release(conn: sqlite3.Connection, release_id: str) -> ExecutionPlan | None:
    row = conn.execute(
        """
        SELECT plan_id, transformation_id, release_id, scope, snapshot_policy,
               authorised_budget_usd, coverage_tolerance, expected_publication_generation,
               created_by, created_at
        FROM execution_plans WHERE release_id = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        (release_id,),
    ).fetchone()
    if row is None:
        return None
    return ExecutionPlan(
        plan_id=row[0],
        transformation_id=row[1],
        release_id=row[2],
        scope=row[3],
        snapshot_policy=row[4],
        authorised_budget_usd=float(row[5]),
        coverage_tolerance=float(row[6]),
        expected_publication_generation=int(row[7]),
        created_by=row[8],
        created_at=datetime.fromisoformat(row[9]),
    )


def save_authorisation(conn: sqlite3.Connection, auth: Authorisation) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO authorisations(
                authorisation_id, transformation_id, kind, actor_id, actor_email,
                reason, release_id, acceptance_evidence_id, execution_plan_id,
                expected_generation, budget_amount_usd, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                auth.authorisation_id,
                auth.transformation_id,
                auth.kind.value,
                auth.actor_id,
                auth.actor_email,
                auth.reason,
                auth.release_id,
                auth.acceptance_evidence_id,
                auth.execution_plan_id,
                auth.expected_generation,
                auth.budget_amount_usd,
                auth.created_at.isoformat(),
            ),
        )


def get_authorisation_for_plan(
    conn: sqlite3.Connection, execution_plan_id: str
) -> Authorisation | None:
    row = conn.execute(
        """
        SELECT authorisation_id, transformation_id, kind, actor_id, actor_email,
               reason, release_id, acceptance_evidence_id, execution_plan_id,
               expected_generation, budget_amount_usd, created_at
        FROM authorisations
        WHERE execution_plan_id = ? AND kind = ?
        ORDER BY created_at DESC LIMIT 1
        """,
        (execution_plan_id, AuthorisationKind.PUBLISH_NEW_RELEASE.value),
    ).fetchone()
    if row is None:
        return None
    return Authorisation(
        authorisation_id=row[0],
        transformation_id=row[1],
        kind=AuthorisationKind(row[2]),
        actor_id=row[3],
        actor_email=row[4],
        reason=row[5],
        release_id=row[6],
        acceptance_evidence_id=row[7],
        execution_plan_id=row[8],
        expected_generation=row[9],
        budget_amount_usd=row[10],
        created_at=datetime.fromisoformat(row[11]),
    )


_EXEC_INTENT_COLS = """
    intent_id, transformation_id, execution_plan_id, release_id,
    authorisation_id, idempotency_token, status, claimed_by,
    lease_expires_at, claim_generation, created_by, created_at
""".strip()


def _row_to_execution_intent(row: tuple[Any, ...]) -> ExecutionIntent:
    return ExecutionIntent(
        intent_id=str(row[0]),
        transformation_id=str(row[1]),
        execution_plan_id=str(row[2]),
        release_id=str(row[3]),
        authorisation_id=str(row[4]),
        idempotency_token=str(row[5]),
        status=row[6],
        claimed_by=str(row[7]) if row[7] is not None else None,
        lease_expires_at=datetime.fromisoformat(str(row[8])) if row[8] is not None else None,
        claim_generation=int(row[9]),
        created_by=str(row[10]),
        created_at=datetime.fromisoformat(str(row[11])),
    )


def create_execution_intent(conn: sqlite3.Connection, intent: ExecutionIntent) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO execution_intents(
                intent_id, transformation_id, execution_plan_id, release_id,
                authorisation_id, idempotency_token, status, claimed_by,
                lease_expires_at, claim_generation, created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                intent.intent_id,
                intent.transformation_id,
                intent.execution_plan_id,
                intent.release_id,
                intent.authorisation_id,
                intent.idempotency_token,
                intent.status,
                intent.claimed_by,
                intent.lease_expires_at.isoformat() if intent.lease_expires_at else None,
                intent.claim_generation,
                intent.created_by,
                intent.created_at.isoformat(),
            ),
        )


def get_execution_intent(conn: sqlite3.Connection, intent_id: str) -> ExecutionIntent:
    row = conn.execute(
        f"SELECT {_EXEC_INTENT_COLS} FROM execution_intents WHERE intent_id = ?",
        (intent_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"ExecutionIntent not found: {intent_id}")
    return _row_to_execution_intent(row)


def get_execution_intent_by_token(
    conn: sqlite3.Connection, idempotency_token: str
) -> ExecutionIntent | None:
    row = conn.execute(
        f"SELECT {_EXEC_INTENT_COLS} FROM execution_intents WHERE idempotency_token = ?",
        (idempotency_token,),
    ).fetchone()
    if row is None:
        return None
    return _row_to_execution_intent(row)


def list_execution_intents(
    conn: sqlite3.Connection, transformation_id: str
) -> list[ExecutionIntent]:
    rows = conn.execute(
        f"""
        SELECT {_EXEC_INTENT_COLS}
        FROM execution_intents WHERE transformation_id = ?
        ORDER BY created_at DESC
        """,
        (transformation_id,),
    ).fetchall()
    return [_row_to_execution_intent(r) for r in rows]


def _assert_intent_ownership_in_tx(
    conn: sqlite3.Connection,
    intent_id: str,
    expected_worker_id: str | None,
    expected_claim_generation: int | None,
) -> None:
    if expected_worker_id is None and expected_claim_generation is None:
        return
    clauses = ["intent_id = ?", "status = 'DISPATCHED'"]
    params: list[Any] = [intent_id]
    if expected_worker_id is not None:
        clauses.append("claimed_by = ?")
        params.append(expected_worker_id)
    if expected_claim_generation is not None:
        clauses.append("claim_generation = ?")
        params.append(expected_claim_generation)
    row = conn.execute(
        f"SELECT 1 FROM execution_intents WHERE {' AND '.join(clauses)}",
        tuple(params),
    ).fetchone()
    if row is None:
        raise StaleOwnershipError(
            f"Worker lost ownership of execution intent {intent_id} "
            f"(worker_id={expected_worker_id}, claim_generation={expected_claim_generation})"
        )


def assert_execution_intent_ownership(
    conn: sqlite3.Connection,
    intent_id: str,
    *,
    worker_id: str,
    claim_generation: int,
) -> None:
    """Verify caller holds active DISPATCHED ownership at claim_generation."""
    _assert_intent_ownership_in_tx(conn, intent_id, worker_id, claim_generation)


def claim_next_execution_intent(
    conn: sqlite3.Connection,
    *,
    worker_id: str,
    lease_seconds: float = 60.0,
    transformation_id: str | None = None,
    intent_id: str | None = None,
    now: datetime | None = None,
) -> ExecutionIntent | None:
    """Atomically claim oldest PENDING or lease-expired DISPATCHED execution intent."""
    now_dt = now or utc_now()
    now_iso = now_dt.isoformat()
    exp_iso = (now_dt + timedelta(seconds=lease_seconds)).isoformat()
    clauses = [
        "(status = 'PENDING' OR (status = 'DISPATCHED' AND lease_expires_at IS NOT NULL "
        "AND lease_expires_at <= ?))"
    ]
    params: list[Any] = [now_iso]
    if transformation_id is not None:
        clauses.append("transformation_id = ?")
        params.append(transformation_id)
    if intent_id is not None:
        clauses.append("intent_id = ?")
        params.append(intent_id)
    where_sql = " AND ".join(clauses)

    with transaction(conn, immediate=True):
        row = conn.execute(
            f"""
            SELECT intent_id, status, claim_generation
            FROM execution_intents
            WHERE {where_sql}
            ORDER BY created_at ASC LIMIT 1
            """,
            tuple(params),
        ).fetchone()
        if row is None:
            return None
        cand_id, cand_status, cand_gen = str(row[0]), str(row[1]), int(row[2])

        if cand_status == "DISPATCHED":
            # Reclaim abandoned RUNNING/PENDING attempt(s): settle remaining reserve as uncertain.
            conn.execute(
                """
                UPDATE execution_attempts
                SET state = 'FAILED',
                    uncertain_spend_micros = uncertain_spend_micros + reserved_budget_micros,
                    reserved_budget_micros = 0,
                    error_message = COALESCE(
                        error_message, 'Execution lease expired (worker crash or stall)'
                    ),
                    finished_at = ?
                WHERE execution_intent_id = ? AND state IN ('PENDING', 'RUNNING')
                """,
                (now_iso, cand_id),
            )

        cur = conn.execute(
            """
            UPDATE execution_intents
            SET status = 'DISPATCHED',
                claimed_by = ?,
                lease_expires_at = ?,
                claim_generation = claim_generation + 1
            WHERE intent_id = ?
              AND claim_generation = ?
              AND (
                  status = 'PENDING'
                  OR (
                      status = 'DISPATCHED' AND lease_expires_at IS NOT NULL
                      AND lease_expires_at <= ?
                  )
              )
            """,
            (worker_id, exp_iso, cand_id, cand_gen, now_iso),
        )
        if cur.rowcount != 1:
            return None
        return get_execution_intent(conn, cand_id)


def renew_execution_intent_lease(
    conn: sqlite3.Connection,
    intent_id: str,
    *,
    worker_id: str,
    claim_generation: int,
    lease_seconds: float = 60.0,
    now: datetime | None = None,
) -> None:
    """Extend active worker lease iff caller holds current claim_generation."""
    exp_iso = ((now or utc_now()) + timedelta(seconds=lease_seconds)).isoformat()
    with transaction(conn, immediate=True):
        cur = conn.execute(
            """
            UPDATE execution_intents
            SET lease_expires_at = ?
            WHERE intent_id = ?
              AND status = 'DISPATCHED'
              AND claimed_by = ?
              AND claim_generation = ?
            """,
            (exp_iso, intent_id, worker_id, claim_generation),
        )
        if cur.rowcount != 1:
            raise StaleOwnershipError(
                f"Cannot renew lease for {intent_id}: lost ownership "
                f"(worker_id={worker_id}, claim_generation={claim_generation})"
            )


def update_execution_intent_status(
    conn: sqlite3.Connection,
    intent_id: str,
    status: str,
    *,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> None:
    clauses = ["intent_id = ?"]
    params: list[Any] = [status, intent_id]
    if expected_worker_id is not None:
        clauses.append("claimed_by = ?")
        params.append(expected_worker_id)
    if expected_claim_generation is not None:
        clauses.append("claim_generation = ?")
        params.append(expected_claim_generation)
    with transaction(conn):
        cur = conn.execute(
            f"UPDATE execution_intents SET status = ? WHERE {' AND '.join(clauses)}",
            tuple(params),
        )
        if cur.rowcount != 1 and (
            expected_worker_id is not None or expected_claim_generation is not None
        ):
            raise StaleOwnershipError(
                f"Cannot update execution intent {intent_id} -> {status}: stale ownership"
            )


def _plan_budget_micros(conn: sqlite3.Connection, execution_plan_id: str) -> tuple[int, int, int]:
    """Return (total_authorised_micros, used_or_reserved_micros, remaining_micros)."""
    plan_row = conn.execute(
        "SELECT authorised_budget_usd FROM execution_plans WHERE plan_id = ?",
        (execution_plan_id,),
    ).fetchone()
    if plan_row is None:
        raise KeyError(f"ExecutionPlan not found: {execution_plan_id}")
    extra_rows = conn.execute(
        """
        SELECT budget_amount_usd
        FROM authorisations
        WHERE execution_plan_id = ? AND kind = ? AND budget_amount_usd IS NOT NULL
        """,
        (
            execution_plan_id,
            AuthorisationKind.CONTINUE_AFTER_BUDGET_EXHAUSTION.value,
        ),
    ).fetchall()
    total_micros = usd_to_micros_floor(float(plan_row[0])) + sum(
        usd_to_micros_floor(float(r[0])) for r in extra_rows
    )
    used_row = conn.execute(
        """
        SELECT COALESCE(
            SUM(confirmed_spend_micros + uncertain_spend_micros + reserved_budget_micros),
            0
        )
        FROM execution_attempts
        WHERE execution_plan_id = ?
        """,
        (execution_plan_id,),
    ).fetchone()
    used_micros = int(used_row[0]) if used_row is not None else 0
    return total_micros, used_micros, total_micros - used_micros


def has_unresolved_plan_cost_bound_violation(
    conn: sqlite3.Connection, execution_plan_id: str
) -> bool:
    """Return True if a recorded cost-bound violation has no later budget authorisation."""
    viol_row = conn.execute(
        """
        SELECT MAX(cost_bound_violated_at)
        FROM execution_attempts
        WHERE execution_plan_id = ? AND cost_bound_violated = 1
        """,
        (execution_plan_id,),
    ).fetchone()
    viol_at = viol_row[0] if viol_row is not None else None
    if viol_at is None:
        return False
    auth_row = conn.execute(
        """
        SELECT MAX(created_at)
        FROM authorisations
        WHERE execution_plan_id = ? AND kind = ?
        """,
        (execution_plan_id, AuthorisationKind.CONTINUE_AFTER_BUDGET_EXHAUSTION.value),
    ).fetchone()
    auth_at = auth_row[0] if auth_row is not None else None
    return auth_at is None or str(auth_at) <= str(viol_at)


def create_attempt_and_reserve_budget(
    conn: sqlite3.Connection,
    attempt: ExecutionAttempt,
    reserve_usd: float,
    *,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> tuple[bool, float]:
    """Atomically verify remaining cumulative plan budget and reserve for attempt."""
    reserve_micros = usd_to_micros_ceil(reserve_usd)
    with transaction(conn, immediate=True):
        _assert_intent_ownership_in_tx(
            conn, attempt.execution_intent_id, expected_worker_id, expected_claim_generation
        )
        if has_unresolved_plan_cost_bound_violation(conn, attempt.execution_plan_id):
            raise CostBoundViolationError(
                f"ExecutionPlan {attempt.execution_plan_id} has an unresolved cost-bound "
                "violation; further inference is blocked until re-authorised"
            )
        _, _, remaining_micros = _plan_budget_micros(conn, attempt.execution_plan_id)

        fenced_updates: dict[str, Any] = {}
        if expected_worker_id is not None:
            fenced_updates["worker_id"] = expected_worker_id
        if expected_claim_generation is not None:
            fenced_updates["claim_generation"] = expected_claim_generation

        if reserve_micros > remaining_micros:
            rem_usd = micros_to_usd(remaining_micros)
            exhausted = attempt.model_copy(
                update={
                    **fenced_updates,
                    "state": AttemptState.BUDGET_EXHAUSTED,
                    "reserved_budget_usd": 0.0,
                    "error_message": (
                        f"Requested reservation ${micros_to_usd(reserve_micros):.6f} "
                        f"exceeds remaining plan budget ${rem_usd:.6f}"
                    ),
                    "finished_at": utc_now(),
                }
            )
            _insert_attempt_row(conn, exhausted)
            return False, rem_usd

        reserved_usd_exact = micros_to_usd(reserve_micros)
        running = attempt.model_copy(
            update={
                **fenced_updates,
                "state": AttemptState.RUNNING,
                "reserved_budget_usd": reserved_usd_exact,
                "started_at": attempt.started_at or utc_now(),
            }
        )
        _insert_attempt_row(conn, running)
        return True, micros_to_usd(remaining_micros - reserve_micros)


def _insert_attempt_row(conn: sqlite3.Connection, attempt: ExecutionAttempt) -> None:
    res_micros = usd_to_micros_ceil(attempt.reserved_budget_usd)
    conf_micros = usd_to_micros_ceil(attempt.recorded_spend_usd)
    unc_micros = usd_to_micros_ceil(attempt.uncertain_spend_usd)
    conn.execute(
        """
        INSERT INTO execution_attempts(
            attempt_id, execution_plan_id, execution_intent_id, transformation_id,
            release_id, state, source_snapshot_ref, estimated_cost_usd,
            reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
            cost_bound_violated, cost_bound_violated_at, worker_id, claim_generation,
            error_message, started_at, finished_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            attempt.attempt_id,
            attempt.execution_plan_id,
            attempt.execution_intent_id,
            attempt.transformation_id,
            attempt.release_id,
            attempt.state.value,
            attempt.source_snapshot_ref,
            attempt.estimated_cost_usd,
            res_micros,
            conf_micros,
            unc_micros,
            1 if attempt.cost_bound_violated else 0,
            utc_now().isoformat() if attempt.cost_bound_violated else None,
            attempt.worker_id,
            attempt.claim_generation,
            attempt.error_message,
            attempt.started_at.isoformat() if attempt.started_at else None,
            attempt.finished_at.isoformat() if attempt.finished_at else None,
        ),
    )


def finalize_execution_attempt(
    conn: sqlite3.Connection,
    attempt_id: str,
    *,
    state: AttemptState,
    recorded_spend_usd: float | None = None,
    error_message: str | None = None,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> None:
    """Finalize attempt state; convert unsettled reservations to uncertain spend on failure."""
    fenced = expected_worker_id is not None or expected_claim_generation is not None
    with transaction(conn, immediate=True):
        row = conn.execute(
            """
            SELECT execution_intent_id, state,
                   reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros
            FROM execution_attempts
            WHERE attempt_id = ?
            """,
            (attempt_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"ExecutionAttempt not found: {attempt_id}")
        intent_id = str(row[0])
        curr_state = str(row[1])
        if fenced:
            _assert_intent_ownership_in_tx(
                conn, intent_id, expected_worker_id, expected_claim_generation
            )
            if curr_state != AttemptState.RUNNING.value:
                raise StaleOwnershipError(
                    f"Cannot finalize attempt {attempt_id}: state is already {curr_state}"
                )
        curr_res = int(row[2])
        curr_conf = int(row[3])
        curr_unc = int(row[4])

        is_failure = state in (AttemptState.FAILED, AttemptState.CANCELLED)
        if recorded_spend_usd is not None:
            target_conf = usd_to_micros_ceil(recorded_spend_usd)
            delta_conf = max(0, target_conf - curr_conf)
            unsettled = max(0, curr_res - delta_conf) if is_failure else 0
            new_conf = target_conf
        else:
            unsettled = curr_res if is_failure else 0
            new_conf = curr_conf
        new_unc = curr_unc + unsettled

        where_extra = " AND state = 'RUNNING'" if fenced else ""
        cur = conn.execute(
            f"""
            UPDATE execution_attempts
            SET state = ?,
                reserved_budget_micros = 0,
                confirmed_spend_micros = ?,
                uncertain_spend_micros = ?,
                error_message = ?,
                finished_at = ?
            WHERE attempt_id = ?{where_extra}
            """,
            (
                state.value,
                new_conf,
                new_unc,
                error_message,
                utc_now().isoformat(),
                attempt_id,
            ),
        )
        if fenced and cur.rowcount != 1:
            raise StaleOwnershipError(f"Failed fenced finalization for {attempt_id}")


def reserve_additional_chunk_budget(
    conn: sqlite3.Connection,
    *,
    attempt_id: str,
    execution_plan_id: str,
    chunk_reserve_usd: float,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> tuple[bool, float]:
    """Atomically reserve budget for the next chunk against cumulative plan budget."""
    chunk_micros = usd_to_micros_ceil(chunk_reserve_usd)
    fenced = expected_worker_id is not None or expected_claim_generation is not None
    with transaction(conn, immediate=True):
        row = conn.execute(
            """
            SELECT execution_intent_id, state, reserved_budget_micros
            FROM execution_attempts WHERE attempt_id = ?
            """,
            (attempt_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"ExecutionAttempt not found: {attempt_id}")
        if fenced:
            _assert_intent_ownership_in_tx(
                conn, str(row[0]), expected_worker_id, expected_claim_generation
            )
            if str(row[1]) != AttemptState.RUNNING.value:
                raise StaleOwnershipError(
                    f"Cannot reserve chunk budget: attempt {attempt_id} is {row[1]}"
                )
        if has_unresolved_plan_cost_bound_violation(conn, execution_plan_id):
            raise CostBoundViolationError(
                f"ExecutionPlan {execution_plan_id} has an unresolved cost-bound "
                "violation; further inference is blocked until re-authorised"
            )
        _, _, remaining_micros = _plan_budget_micros(conn, execution_plan_id)
        if chunk_micros > remaining_micros:
            return False, micros_to_usd(remaining_micros)

        new_res = int(row[2]) + chunk_micros
        conn.execute(
            """
            UPDATE execution_attempts
            SET reserved_budget_micros = ?
            WHERE attempt_id = ?
            """,
            (new_res, attempt_id),
        )
        return True, micros_to_usd(remaining_micros - chunk_micros)


def settle_chunk_budget(
    conn: sqlite3.Connection,
    *,
    attempt_id: str,
    released_reserve_usd: float,
    actual_chunk_spend_usd: float,
    uncertain_spend_usd: float = 0.0,
    settlement_key: str | None = None,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> None:
    """Release chunk reservation and add confirmed/uncertain spend idempotently.

    Always commits confirmed + uncertain expenditure and updates reservation first,
    then raises CostBoundViolationError if total chunk spend exceeds the reservation.
    """
    rel_micros = usd_to_micros_ceil(released_reserve_usd)
    conf_micros = usd_to_micros_ceil(actual_chunk_spend_usd)
    unc_micros = usd_to_micros_ceil(uncertain_spend_usd)
    overrun = (conf_micros + unc_micros) > rel_micros
    prior_overrun = False
    now_iso = utc_now().isoformat()
    fenced = expected_worker_id is not None or expected_claim_generation is not None

    with transaction(conn, immediate=True):
        row = conn.execute(
            """
            SELECT execution_intent_id, state,
                   reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros
            FROM execution_attempts
            WHERE attempt_id = ?
            """,
            (attempt_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"ExecutionAttempt not found: {attempt_id}")
        if fenced:
            _assert_intent_ownership_in_tx(
                conn, str(row[0]), expected_worker_id, expected_claim_generation
            )
            if str(row[1]) != AttemptState.RUNNING.value:
                raise StaleOwnershipError(
                    f"Cannot settle chunk budget: attempt {attempt_id} is {row[1]}"
                )

        if settlement_key is not None:
            existing = conn.execute(
                """
                SELECT cost_bound_violated, confirmed_spend_micros,
                       uncertain_spend_micros, released_reserve_micros
                FROM attempt_chunk_settlements
                WHERE attempt_id = ? AND settlement_key = ?
                """,
                (attempt_id, settlement_key),
            ).fetchone()
            if existing is not None:
                prior_overrun = bool(existing[0])
                if prior_overrun:
                    raise CostBoundViolationError(
                        f"Actual chunk spend "
                        f"${micros_to_usd(int(existing[1]) + int(existing[2])):.6f} "
                        f"exceeded worst-case reservation ${micros_to_usd(int(existing[3])):.6f}"
                    )
                return

        new_res = max(0, int(row[2]) - rel_micros)
        new_conf = int(row[3]) + conf_micros
        new_unc = int(row[4]) + unc_micros

        if settlement_key is not None:
            conn.execute(
                """
                INSERT INTO attempt_chunk_settlements(
                    attempt_id, settlement_key, released_reserve_micros,
                    confirmed_spend_micros, uncertain_spend_micros,
                    cost_bound_violated, reconciled, settled_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    attempt_id,
                    settlement_key,
                    rel_micros,
                    conf_micros,
                    unc_micros,
                    1 if overrun else 0,
                    now_iso,
                ),
            )

        conn.execute(
            """
            UPDATE execution_attempts
            SET reserved_budget_micros = ?,
                confirmed_spend_micros = ?,
                uncertain_spend_micros = ?,
                cost_bound_violated = CASE WHEN ? = 1 THEN 1 ELSE cost_bound_violated END,
                cost_bound_violated_at = CASE
                    WHEN ? = 1 THEN ? ELSE cost_bound_violated_at
                END
            WHERE attempt_id = ?
            """,
            (
                new_res,
                new_conf,
                new_unc,
                1 if overrun else 0,
                1 if overrun else 0,
                now_iso,
                attempt_id,
            ),
        )

    if overrun:
        raise CostBoundViolationError(
            f"Actual chunk spend ${micros_to_usd(conf_micros + unc_micros):.6f} exceeded "
            f"worst-case reservation ${micros_to_usd(rel_micros):.6f}"
        )


def reconcile_attempt_uncertain_spend(
    conn: sqlite3.Connection,
    *,
    attempt_id: str,
    settlement_key: str,
    verified_total_chunk_spend_usd: float,
) -> None:
    """Idempotently replace uncertain spend for a settled chunk with verified provider usage."""
    verified_micros = usd_to_micros_ceil(verified_total_chunk_spend_usd)
    now_iso = utc_now().isoformat()
    overrun = False
    rel_micros = 0

    with transaction(conn, immediate=True):
        srow = conn.execute(
            """
            SELECT released_reserve_micros, confirmed_spend_micros,
                   uncertain_spend_micros, reconciled
            FROM attempt_chunk_settlements
            WHERE attempt_id = ? AND settlement_key = ?
            """,
            (attempt_id, settlement_key),
        ).fetchone()
        if srow is None:
            raise KeyError(f"Settlement record not found: {attempt_id}/{settlement_key}")
        if int(srow[3]) == 1:
            return
        rel_micros = int(srow[0])
        old_conf = int(srow[1])
        old_unc = int(srow[2])
        delta_conf = verified_micros - old_conf
        overrun = verified_micros > rel_micros

        arow = conn.execute(
            """
            SELECT confirmed_spend_micros, uncertain_spend_micros
            FROM execution_attempts
            WHERE attempt_id = ?
            """,
            (attempt_id,),
        ).fetchone()
        if arow is None:
            raise KeyError(f"ExecutionAttempt not found: {attempt_id}")
        new_conf = max(0, int(arow[0]) + delta_conf)
        new_unc = max(0, int(arow[1]) - old_unc)

        conn.execute(
            """
            UPDATE attempt_chunk_settlements
            SET confirmed_spend_micros = ?,
                uncertain_spend_micros = 0,
                cost_bound_violated = CASE WHEN ? = 1 THEN 1 ELSE cost_bound_violated END,
                reconciled = 1,
                settled_at = ?
            WHERE attempt_id = ? AND settlement_key = ?
            """,
            (verified_micros, 1 if overrun else 0, now_iso, attempt_id, settlement_key),
        )
        conn.execute(
            """
            UPDATE execution_attempts
            SET confirmed_spend_micros = ?,
                uncertain_spend_micros = ?,
                cost_bound_violated = CASE WHEN ? = 1 THEN 1 ELSE cost_bound_violated END,
                cost_bound_violated_at = CASE
                    WHEN ? = 1 THEN ? ELSE cost_bound_violated_at
                END
            WHERE attempt_id = ?
            """,
            (
                new_conf,
                new_unc,
                1 if overrun else 0,
                1 if overrun else 0,
                now_iso,
                attempt_id,
            ),
        )

    if overrun:
        raise CostBoundViolationError(
            f"Verified chunk spend ${micros_to_usd(verified_micros):.6f} exceeded "
            f"worst-case reservation ${micros_to_usd(rel_micros):.6f}"
        )


def get_plan_budget_summary(
    conn: sqlite3.Connection, execution_plan_id: str
) -> tuple[float, float, float]:
    """Return (total_authorised_usd, used_or_reserved_usd, remaining_usd)."""
    total_micros, used_micros, rem_micros = _plan_budget_micros(conn, execution_plan_id)
    return (
        micros_to_usd(total_micros),
        micros_to_usd(used_micros),
        micros_to_usd(rem_micros),
    )


def get_execution_attempt(conn: sqlite3.Connection, attempt_id: str) -> ExecutionAttempt:
    row = conn.execute(
        """
        SELECT attempt_id, execution_plan_id, execution_intent_id, transformation_id,
               release_id, state, source_snapshot_ref, estimated_cost_usd,
               reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
               cost_bound_violated, worker_id, claim_generation,
               error_message, started_at, finished_at
        FROM execution_attempts WHERE attempt_id = ?
        """,
        (attempt_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"ExecutionAttempt not found: {attempt_id}")
    return ExecutionAttempt(
        attempt_id=row[0],
        execution_plan_id=row[1],
        execution_intent_id=row[2],
        transformation_id=row[3],
        release_id=row[4],
        state=AttemptState(row[5]),
        source_snapshot_ref=row[6],
        estimated_cost_usd=float(row[7]),
        reserved_budget_usd=micros_to_usd(int(row[8])),
        recorded_spend_usd=micros_to_usd(int(row[9])),
        uncertain_spend_usd=micros_to_usd(int(row[10])),
        cost_bound_violated=bool(row[11]),
        worker_id=row[12],
        claim_generation=int(row[13]),
        error_message=row[14],
        started_at=datetime.fromisoformat(row[15]) if row[15] else None,
        finished_at=datetime.fromisoformat(row[16]) if row[16] else None,
    )


def get_latest_attempt_for_plan(
    conn: sqlite3.Connection, execution_plan_id: str
) -> ExecutionAttempt | None:
    row = conn.execute(
        """
        SELECT attempt_id FROM execution_attempts
        WHERE execution_plan_id = ?
        ORDER BY COALESCE(started_at, finished_at) DESC LIMIT 1
        """,
        (execution_plan_id,),
    ).fetchone()
    if row is None:
        return None
    return get_execution_attempt(conn, row[0])


def create_publication_intent(conn: sqlite3.Connection, intent: PublicationIntent) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO publication_intents(
                publication_id, transformation_id, release_id, authorisation_id,
                authorisation_kind, execution_plan_id, execution_attempt_id,
                expected_generation, status, created_by, created_at, reconciled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                intent.publication_id,
                intent.transformation_id,
                intent.release_id,
                intent.authorisation_id,
                intent.authorisation_kind.value,
                intent.execution_plan_id,
                intent.execution_attempt_id,
                intent.expected_generation,
                intent.status,
                intent.created_by,
                intent.created_at.isoformat(),
                intent.reconciled_at.isoformat() if intent.reconciled_at else None,
            ),
        )


def update_publication_intent_status(
    conn: sqlite3.Connection, publication_id: str, status: str
) -> None:
    with transaction(conn):
        conn.execute(
            """
            UPDATE publication_intents
            SET status = ?, reconciled_at = ?
            WHERE publication_id = ?
            """,
            (status, utc_now().isoformat(), publication_id),
        )


def get_publication_intent(conn: sqlite3.Connection, publication_id: str) -> PublicationIntent:
    row = conn.execute(
        """
        SELECT publication_id, transformation_id, release_id, authorisation_id,
               authorisation_kind, execution_plan_id, execution_attempt_id,
               expected_generation, status, created_by, created_at, reconciled_at
        FROM publication_intents WHERE publication_id = ?
        """,
        (publication_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"PublicationIntent not found: {publication_id}")
    return _row_to_publication_intent(row)


def _row_to_publication_intent(row: tuple[Any, ...]) -> PublicationIntent:
    return PublicationIntent(
        publication_id=row[0],
        transformation_id=row[1],
        release_id=row[2],
        authorisation_id=row[3],
        authorisation_kind=AuthorisationKind(row[4]),
        execution_plan_id=row[5],
        execution_attempt_id=row[6],
        expected_generation=int(row[7]),
        status=row[8],
        created_by=row[9],
        created_at=datetime.fromisoformat(row[10]),
        reconciled_at=datetime.fromisoformat(row[11]) if row[11] else None,
    )


def list_pending_publication_intents(
    conn: sqlite3.Connection, transformation_id: str | None = None
) -> list[PublicationIntent]:
    """List PENDING publication intents for reconciliation after worker crash."""
    if transformation_id is not None:
        rows = conn.execute(
            """
            SELECT publication_id, transformation_id, release_id, authorisation_id,
                   authorisation_kind, execution_plan_id, execution_attempt_id,
                   expected_generation, status, created_by, created_at, reconciled_at
            FROM publication_intents
            WHERE status = 'PENDING' AND transformation_id = ?
            ORDER BY created_at ASC
            """,
            (transformation_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT publication_id, transformation_id, release_id, authorisation_id,
                   authorisation_kind, execution_plan_id, execution_attempt_id,
                   expected_generation, status, created_by, created_at, reconciled_at
            FROM publication_intents
            WHERE status = 'PENDING'
            ORDER BY created_at ASC
            """
        ).fetchall()
    return [_row_to_publication_intent(r) for r in rows]


def get_daily_production_spend(
    conn: sqlite3.Connection, transformation_id: str, spend_date: str
) -> float:
    row = conn.execute(
        """
        SELECT COALESCE(SUM(amount_usd), 0.0) FROM production_spend_ledger
        WHERE transformation_id = ? AND spend_date = ?
        """,
        (transformation_id, spend_date),
    ).fetchone()
    return float(row[0]) if row is not None else 0.0


def record_production_spend(
    conn: sqlite3.Connection,
    spend_id: str,
    transformation_id: str,
    spend_date: str,
    amount_usd: float,
) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO production_spend_ledger(
                spend_id, transformation_id, spend_date, amount_usd, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (spend_id, transformation_id, spend_date, amount_usd, utc_now().isoformat()),
        )


def record_audit_event(conn: sqlite3.Connection, event: AuditEvent) -> None:
    with transaction(conn):
        conn.execute(
            """
            INSERT INTO audit_events(
                event_id, transformation_id, event_type, actor_user_id, actor_email,
                acting_principal, object_id, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.transformation_id,
                event.event_type,
                event.actor_user_id,
                event.actor_email,
                event.acting_principal,
                event.object_id,
                event.details_json,
                event.created_at.isoformat(),
            ),
        )


def list_audit_events(conn: sqlite3.Connection, transformation_id: str) -> list[AuditEvent]:
    rows = conn.execute(
        """
        SELECT event_id, transformation_id, event_type, actor_user_id, actor_email,
               acting_principal, object_id, details_json, created_at
        FROM audit_events
        WHERE transformation_id = ?
        ORDER BY created_at ASC
        """,
        (transformation_id,),
    ).fetchall()
    return [
        AuditEvent(
            event_id=r[0],
            transformation_id=r[1],
            event_type=r[2],
            actor_user_id=r[3],
            actor_email=r[4],
            acting_principal=r[5],
            object_id=r[6],
            details_json=r[7],
            created_at=datetime.fromisoformat(r[8]),
        )
        for r in rows
    ]
