"""Explicit SQLite control-plane persistence functions (ADR-0001, ADR-0003)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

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
from semanticops.persistence.ledger import init_ledger, record_chunk
from semanticops.sql import schema
from semanticops.sql import sqlite as sql


def connect_cp(db_path: Path) -> sqlite3.Connection:
    """Autocommit single statements. Multi-step writes use transaction()."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def _isoformat(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _named_rows(
    conn: sqlite3.Connection, sql: str, params: tuple[str | None, ...]
) -> sqlite3.Cursor:
    """Read model fields by name without changing other cursors on the connection."""
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return cursor.execute(sql, params)


@contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = False) -> Iterator[None]:
    """Run SQLite operations atomically, joining an active transaction if present."""
    if conn.in_transaction:
        yield
        return
    with conn:
        conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        yield


def init_cp_schema(conn: sqlite3.Connection) -> None:
    """Create the control plane and upgrade legacy intents atomically."""
    with transaction(conn, immediate=True):
        tables = {r[0] for r in conn.execute(sql["list_tables"])}
        upgrade = "execution_intents" in tables
        if upgrade:
            for name in (
                "execution_intents",
                "acceptance_evaluation_intents",
                "publication_intents",
                "execution_attempts",
                "chunk_events",
            ):
                if name in tables:
                    conn.execute(sql["rename_legacy"].format(name=name))
        # executescript would commit halfway through the migration.
        for statement in schema.values():
            conn.execute(statement)
        if upgrade:
            _migrate_intents(conn)
        init_ledger(conn)
        if upgrade:
            if "chunk_events" in tables:
                conn.execute(sql["restore_events"])
                conn.execute(sql["drop_old_events"])
            conn.execute(sql["drop_old_attempts"])
            conn.execute(sql["drop_old_executions"])


def _migrate_intents(conn: sqlite3.Connection) -> None:
    """Copy the three previous intent layouts and rebind the attempt foreign key."""
    conn.execute(sql["copy_executions"])
    conn.execute(sql["copy_acceptance"])
    conn.execute(sql["copy_publications"])
    conn.execute(sql["copy_attempts"])
    conn.execute(sql["drop_old_acceptance"])
    conn.execute(sql["drop_old_publications"])


def save_contract(conn: sqlite3.Connection, contract: TransformationContract) -> None:
    conn.execute(
        sql["save_contract"],
        (
            contract.transformation_id,
            contract.contract_version,
            contract.model_dump_json(),
            utc_now().isoformat(),
        ),
    )


def get_latest_contract(conn: sqlite3.Connection, transformation_id: str) -> TransformationContract:
    row = conn.execute(sql["get_latest_contract"], (transformation_id,)).fetchone()
    if row is None:
        raise KeyError(f"Unknown transformation contract: {transformation_id}")
    return TransformationContract.model_validate_json(row[0])


def save_draft(conn: sqlite3.Connection, draft: Draft) -> None:
    conn.execute(
        sql["save_draft"],
        dict(
            draft,
            inference_config_json=draft.inference_config.model_dump_json(),
            created_at=draft.created_at.isoformat(),
            updated_at=draft.updated_at.isoformat(),
        ),
    )


def _row_to_draft(row: sqlite3.Row) -> Draft:
    fields = dict(row)
    fields["inference_config"] = InferenceConfig.model_validate_json(
        fields.pop("inference_config_json")
    )
    return Draft.model_validate(fields)


def get_draft(conn: sqlite3.Connection, draft_id: str) -> Draft:
    row = _named_rows(conn, sql["get_draft"], (draft_id,)).fetchone()
    if row is None:
        raise KeyError(f"Draft not found: {draft_id}")
    return _row_to_draft(row)


def list_drafts(conn: sqlite3.Connection, transformation_id: str) -> list[Draft]:
    rows = _named_rows(conn, sql["list_drafts"], (transformation_id,))
    return [_row_to_draft(row) for row in rows]


def save_evaluation_run(conn: sqlite3.Connection, run: EvaluationRun) -> None:
    conn.execute(
        sql["save_evaluation_run"],
        dict(
            run,
            inference_config_json=run.inference_config.model_dump_json(),
            metrics_json=run.metrics.model_dump_json(),
            created_at=run.created_at.isoformat(),
        ),
    )


def list_evaluation_runs(conn: sqlite3.Connection, draft_id: str) -> list[EvaluationRun]:
    rows = _named_rows(conn, sql["list_evaluation_runs"], (draft_id,))
    runs = []
    for row in rows:
        fields = dict(row)
        fields["inference_config"] = InferenceConfig.model_validate_json(
            fields.pop("inference_config_json")
        )
        fields["metrics"] = EvaluationMetrics.model_validate_json(fields.pop("metrics_json"))
        runs.append(EvaluationRun.model_validate(fields))
    return runs


def insert_manifest(conn: sqlite3.Connection, manifest: TransformationManifest) -> None:
    conn.execute(
        sql["insert_manifest"],
        dict(
            manifest,
            inference_config_json=manifest.inference_config.model_dump_json(),
            manifest_json=manifest.model_dump_json(),
            submitted_at=manifest.submitted_at.isoformat(),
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
    row = conn.execute(sql["get_manifest"], (release_id,)).fetchone()
    if row is None:
        raise KeyError(f"Manifest not found: {release_id}")
    return _hydrate_manifest_row(row)


def list_manifests(
    conn: sqlite3.Connection, transformation_id: str
) -> list[TransformationManifest]:
    rows = conn.execute(sql["list_manifests"], (transformation_id,)).fetchall()
    return [_hydrate_manifest_row(r) for r in rows]


def update_manifest_state(
    conn: sqlite3.Connection,
    release_id: str,
    expected_state: ManifestState,
    new_state: ManifestState,
) -> None:
    cur = conn.execute(
        sql["update_manifest_state"], (new_state.value, release_id, expected_state.value)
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
    cur = conn.execute(
        sql["resubmit_manifest_state"],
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
        sql["count_recent_acceptance_runs"],
        {"tid": transformation_id, "version": acceptance_dataset_version, "cutoff": cutoff},
    ).fetchone()
    return int(row[0])


def create_acceptance_evaluation_intent(
    conn: sqlite3.Connection, intent: AcceptanceEvaluationIntent
) -> None:
    conn.execute(
        sql["create_acceptance_evaluation_intent"],
        dict(
            intent,
            reserved_budget_micros=usd_to_micros_ceil(intent.reserved_budget_usd),
            confirmed_spend_micros=usd_to_micros_ceil(intent.confirmed_spend_usd),
            uncertain_spend_micros=usd_to_micros_ceil(intent.uncertain_spend_usd),
            lease_expires_at=_isoformat(intent.lease_expires_at),
            created_at=intent.created_at.isoformat(),
            finished_at=_isoformat(intent.finished_at),
        ),
    )


def _row_to_acceptance_intent(row: sqlite3.Row) -> AcceptanceEvaluationIntent:
    fields = dict(row)
    fields["reserved_budget_usd"] = micros_to_usd(fields.pop("reserved_budget_micros"))
    fields["confirmed_spend_usd"] = micros_to_usd(fields.pop("confirmed_spend_micros"))
    fields["uncertain_spend_usd"] = micros_to_usd(fields.pop("uncertain_spend_micros"))
    return AcceptanceEvaluationIntent.model_validate(fields)


def get_acceptance_evaluation_intent(
    conn: sqlite3.Connection, eval_intent_id: str
) -> AcceptanceEvaluationIntent:
    row = _named_rows(conn, sql["get_acceptance_evaluation_intent"], (eval_intent_id,)).fetchone()
    if row is None:
        raise KeyError(f"AcceptanceEvaluationIntent not found: {eval_intent_id}")
    return _row_to_acceptance_intent(row)


def list_acceptance_evaluation_intents(
    conn: sqlite3.Connection, release_id: str
) -> list[AcceptanceEvaluationIntent]:
    rows = _named_rows(conn, sql["list_acceptance_evaluation_intents"], (release_id,))
    return [_row_to_acceptance_intent(r) for r in rows]


def has_active_run_or_matching_evidence(
    conn: sqlite3.Connection,
    *,
    release_id: str,
    acceptance_dataset_version: str,
    acceptance_dataset_hash: str,
    evaluation_impl_version: str,
    baseline_release_id: str | None,
) -> bool:
    """Active runs block the whole version. Finished evidence must also match the baseline."""
    row = conn.execute(
        sql["has_active_run_or_matching_evidence"],
        {
            "release": release_id,
            "version": acceptance_dataset_version,
            "hash": acceptance_dataset_hash,
            "impl": evaluation_impl_version,
            "baseline": baseline_release_id,
        },
    ).fetchone()
    return bool(row[0])


def reclaim_expired_acceptance_intents(
    conn: sqlite3.Connection,
    *,
    transformation_id: str | None = None,
    release_id: str | None = None,
    now: datetime | None = None,
) -> int:
    """Reclaim expired acceptance intents, charging unresolved reserves as uncertain spend."""
    return _expire_work(
        conn,
        (now or utc_now()).isoformat(),
        transformation_id=transformation_id,
        release_id=release_id,
    )


def _expire_work(
    conn: sqlite3.Connection,
    now: str,
    *,
    execution_id: str | None = None,
    transformation_id: str | None = None,
    release_id: str | None = None,
) -> int:
    """Charge unfinished work once before a claim is replaced or abandoned."""
    if execution_id is None:
        table, state, pk, scope = "intents", "status", "intent_id", sql["expired_acceptance"]
    else:
        table, state, pk, scope = (
            "execution_attempts",
            "state",
            "attempt_id",
            sql["abandoned_attempts"],
        )
    return conn.execute(
        sql["expire_work"].format(table=table, state=state, pk=pk, scope=scope),
        {"now": now, "tid": transformation_id, "release": release_id, "execution": execution_id},
    ).rowcount


def complete_acceptance_evaluation_intent(
    conn: sqlite3.Connection,
    eval_intent_id: str,
    *,
    evidence_id: str,
    confirmed_spend_usd: float,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> None:
    cur = conn.execute(
        sql["complete_acceptance_evaluation_intent"],
        {
            "confirmed": usd_to_micros_ceil(confirmed_spend_usd),
            "evidence": evidence_id,
            "now": utc_now().isoformat(),
            "intent": eval_intent_id,
            "worker": expected_worker_id,
            "generation": expected_claim_generation,
        },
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
    cur = conn.execute(
        sql["fail_acceptance_evaluation_intent"],
        {
            "confirmed": usd_to_micros_ceil(confirmed_spend_usd),
            "uncertain": usd_to_micros_ceil(uncertain_spend_usd),
            "violated": cost_bound_violated,
            "error": error_message,
            "now": utc_now().isoformat(),
            "intent": eval_intent_id,
            "worker": expected_worker_id,
            "generation": expected_claim_generation,
        },
    )
    if cur.rowcount != 1:
        raise StaleOwnershipError(
            f"Cannot fail acceptance evaluation intent {eval_intent_id}: stale ownership"
        )


def _row_to_acceptance_evidence(row: sqlite3.Row) -> AcceptanceEvidence:
    fields = dict(row)
    fields["metrics"] = EvaluationMetrics.model_validate_json(fields.pop("metrics_json"))
    fields["gate_outcomes"] = json.loads(fields.pop("gate_outcomes_json"))
    return AcceptanceEvidence.model_validate(fields)


def save_acceptance_evidence(
    conn: sqlite3.Connection,
    evidence: AcceptanceEvidence,
    details: list[AcceptanceFailureDetail],
) -> None:
    with transaction(conn):
        conn.execute(
            sql["save_acceptance_evidence"],
            dict(
                evidence,
                metrics_json=evidence.metrics.model_dump_json(),
                gate_outcomes_json=json.dumps(evidence.gate_outcomes, sort_keys=True),
                created_at=evidence.created_at.isoformat(),
            ),
        )
        conn.executemany(
            sql["save_evidence_details"],
            (dict(detail, evidence_id=evidence.evidence_id) for detail in details),
        )


def get_latest_acceptance_evidence(
    conn: sqlite3.Connection, release_id: str
) -> AcceptanceEvidence | None:
    row = _named_rows(conn, sql["get_latest_acceptance_evidence"], (release_id,)).fetchone()
    return _row_to_acceptance_evidence(row) if row is not None else None


def get_acceptance_evidence_by_id(
    conn: sqlite3.Connection, evidence_id: str
) -> AcceptanceEvidence | None:
    row = _named_rows(conn, sql["get_acceptance_evidence_by_id"], (evidence_id,)).fetchone()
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
    row = _named_rows(
        conn,
        sql["get_comparable_acceptance_evidence"],
        (release_id, acceptance_dataset_version, acceptance_dataset_hash, evaluation_impl_version),
    ).fetchone()
    return _row_to_acceptance_evidence(row) if row is not None else None


def get_acceptance_details_raw(
    conn: sqlite3.Connection, evidence_id: str
) -> list[AcceptanceFailureDetail]:
    rows = _named_rows(conn, sql["get_acceptance_details_raw"], (evidence_id,))
    return [AcceptanceFailureDetail.model_validate(dict(row)) for row in rows]


def save_execution_plan(conn: sqlite3.Connection, plan: ExecutionPlan) -> None:
    conn.execute(sql["save_execution_plan"], dict(plan, created_at=plan.created_at.isoformat()))


def get_execution_plan(conn: sqlite3.Connection, plan_id: str) -> ExecutionPlan:
    row = _named_rows(conn, sql["get_execution_plan"], (plan_id,)).fetchone()
    if row is None:
        raise KeyError(f"ExecutionPlan not found: {plan_id}")
    return ExecutionPlan.model_validate(dict(row))


def get_plan_for_release(conn: sqlite3.Connection, release_id: str) -> ExecutionPlan | None:
    row = _named_rows(conn, sql["get_plan_for_release"], (release_id,)).fetchone()
    return ExecutionPlan.model_validate(dict(row)) if row is not None else None


def save_authorisation(conn: sqlite3.Connection, auth: Authorisation) -> None:
    conn.execute(sql["save_authorisation"], dict(auth, created_at=auth.created_at.isoformat()))


def get_authorisation_for_plan(
    conn: sqlite3.Connection, execution_plan_id: str
) -> Authorisation | None:
    row = _named_rows(
        conn,
        sql["get_authorisation_for_plan"],
        (execution_plan_id, AuthorisationKind.PUBLISH_NEW_RELEASE.value),
    ).fetchone()
    return Authorisation.model_validate(dict(row)) if row is not None else None


def create_execution_intent(conn: sqlite3.Connection, intent: ExecutionIntent) -> None:
    conn.execute(
        sql["create_execution_intent"],
        dict(
            intent,
            lease_expires_at=_isoformat(intent.lease_expires_at),
            created_at=intent.created_at.isoformat(),
        ),
    )


def get_execution_intent(conn: sqlite3.Connection, intent_id: str) -> ExecutionIntent:
    row = _named_rows(conn, sql["get_execution_intent"], (intent_id,)).fetchone()
    if row is None:
        raise KeyError(f"ExecutionIntent not found: {intent_id}")
    return ExecutionIntent.model_validate(dict(row))


def get_execution_intent_by_token(
    conn: sqlite3.Connection, idempotency_token: str
) -> ExecutionIntent | None:
    row = _named_rows(conn, sql["get_execution_intent_by_token"], (idempotency_token,)).fetchone()
    return ExecutionIntent.model_validate(dict(row)) if row is not None else None


def list_execution_intents(
    conn: sqlite3.Connection, transformation_id: str
) -> list[ExecutionIntent]:
    rows = _named_rows(conn, sql["list_execution_intents"], (transformation_id,))
    return [ExecutionIntent.model_validate(dict(row)) for row in rows]


def _assert_intent_ownership_in_tx(
    conn: sqlite3.Connection,
    intent_id: str,
    expected_worker_id: str | None,
    expected_claim_generation: int | None,
) -> None:
    if expected_worker_id is None and expected_claim_generation is None:
        return
    row = conn.execute(
        sql["assert_intent_ownership_in_tx"],
        {
            "intent": intent_id,
            "worker": expected_worker_id,
            "generation": expected_claim_generation,
        },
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
    with transaction(conn, immediate=True):
        claimed = claim_intent(
            conn,
            "execution",
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            transformation_id=transformation_id,
            intent_id=intent_id,
            now=now or utc_now(),
        )
        return get_execution_intent(conn, claimed) if claimed is not None else None


def claim_intent(
    conn: sqlite3.Connection,
    kind: Literal["acceptance", "execution"],
    *,
    worker_id: str,
    lease_seconds: float,
    now: datetime,
    transformation_id: str | None = None,
    intent_id: str | None = None,
) -> str | None:
    """Claim pending work in the caller's write transaction. Only execution can be reassigned."""
    with transaction(conn, immediate=True):
        row = conn.execute(
            sql["claim_intent"],
            {
                "worker": worker_id,
                "expires": (now + timedelta(seconds=lease_seconds)).isoformat(),
                "kind": kind,
                "now": now.isoformat(),
                "tid": transformation_id,
                "intent": intent_id,
            },
        ).fetchone()
        if row is None:
            return None
        selected, generation = row
        if kind == "execution" and generation > 1:
            _expire_work(conn, now.isoformat(), execution_id=selected)
        return str(selected)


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
    _renew_lease(conn, intent_id, "execution", worker_id, claim_generation, lease_seconds, now)


def renew_acceptance_intent_lease(
    conn: sqlite3.Connection,
    eval_intent_id: str,
    *,
    worker_id: str,
    claim_generation: int,
    lease_seconds: float,
    now: datetime | None = None,
) -> None:
    _renew_lease(
        conn, eval_intent_id, "acceptance", worker_id, claim_generation, lease_seconds, now
    )


def _renew_lease(
    conn: sqlite3.Connection,
    intent_id: str,
    kind: str,
    worker_id: str,
    generation: int,
    seconds: float,
    now: datetime | None,
) -> None:
    expires = (now or utc_now()) + timedelta(seconds=seconds)
    cur = conn.execute(
        sql["renew_lease"], (expires.isoformat(), intent_id, kind, worker_id, generation)
    )
    if cur.rowcount != 1:
        raise StaleOwnershipError(f"Cannot renew lease for {intent_id}: lost ownership")


def update_execution_intent_status(
    conn: sqlite3.Connection,
    intent_id: str,
    status: str,
    *,
    expected_worker_id: str | None = None,
    expected_claim_generation: int | None = None,
) -> None:
    cur = conn.execute(
        sql["update_execution_intent_status"],
        {
            "status": status,
            "intent": intent_id,
            "worker": expected_worker_id,
            "generation": expected_claim_generation,
        },
    )
    if cur.rowcount != 1 and (
        expected_worker_id is not None or expected_claim_generation is not None
    ):
        raise StaleOwnershipError(
            f"Cannot update execution intent {intent_id} -> {status}: stale ownership"
        )


def _plan_budget_micros(conn: sqlite3.Connection, execution_plan_id: str) -> tuple[int, int, int]:
    """Return (total_authorised_micros, used_or_reserved_micros, remaining_micros)."""
    plan_row = conn.execute(sql["plan_budget"], (execution_plan_id,)).fetchone()
    if plan_row is None:
        raise KeyError(f"ExecutionPlan not found: {execution_plan_id}")
    extra_rows = conn.execute(
        sql["plan_extensions"],
        (execution_plan_id, AuthorisationKind.CONTINUE_AFTER_BUDGET_EXHAUSTION),
    )
    total_micros = usd_to_micros_floor(float(plan_row[0])) + sum(
        usd_to_micros_floor(float(r[0])) for r in extra_rows
    )
    used_row = conn.execute(sql["plan_spend"], (execution_plan_id,)).fetchone()
    used_micros = int(used_row[0])
    return total_micros, used_micros, total_micros - used_micros


def has_unresolved_plan_cost_bound_violation(
    conn: sqlite3.Connection, execution_plan_id: str
) -> bool:
    """Return True if a recorded cost-bound violation has no later budget authorisation."""
    violation, extension = conn.execute(
        sql["has_unresolved_plan_cost_bound_violation"],
        {"plan": execution_plan_id, "kind": AuthorisationKind.CONTINUE_AFTER_BUDGET_EXHAUSTION},
    ).fetchone()
    return violation is not None and (extension is None or extension <= violation)


def _available_plan_budget_micros(conn: sqlite3.Connection, plan_id: str) -> int:
    if has_unresolved_plan_cost_bound_violation(conn, plan_id):
        raise CostBoundViolationError(
            f"ExecutionPlan {plan_id} has an unresolved cost-bound "
            "violation; further inference is blocked until re-authorised"
        )
    _, _, remaining = _plan_budget_micros(conn, plan_id)
    return remaining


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
        remaining = _available_plan_budget_micros(conn, attempt.execution_plan_id)
        updates: dict[str, Any] = {}
        if expected_worker_id is not None:
            updates["worker_id"] = expected_worker_id
        if expected_claim_generation is not None:
            updates["claim_generation"] = expected_claim_generation

        accepted = reserve_micros <= remaining
        if accepted:
            updates.update(
                state=AttemptState.RUNNING,
                reserved_budget_usd=micros_to_usd(reserve_micros),
                started_at=attempt.started_at or utc_now(),
            )
            remaining -= reserve_micros
        else:
            updates.update(
                state=AttemptState.BUDGET_EXHAUSTED,
                reserved_budget_usd=0.0,
                error_message=(
                    f"Requested reservation ${micros_to_usd(reserve_micros):.6f} "
                    f"exceeds remaining plan budget ${micros_to_usd(remaining):.6f}"
                ),
                finished_at=utc_now(),
            )
        _insert_attempt_row(conn, attempt.model_copy(update=updates))
        return accepted, micros_to_usd(remaining)


def _insert_attempt_row(conn: sqlite3.Connection, attempt: ExecutionAttempt) -> None:
    conn.execute(
        sql["insert_attempt_row"],
        dict(
            attempt,
            reserved_budget_micros=usd_to_micros_ceil(attempt.reserved_budget_usd),
            confirmed_spend_micros=usd_to_micros_ceil(attempt.recorded_spend_usd),
            uncertain_spend_micros=usd_to_micros_ceil(attempt.uncertain_spend_usd),
            cost_bound_violated_at=utc_now().isoformat() if attempt.cost_bound_violated else None,
            started_at=_isoformat(attempt.started_at),
            finished_at=_isoformat(attempt.finished_at),
        ),
    )


def _attempt_budget_in_tx(
    conn: sqlite3.Connection,
    attempt_id: str,
    expected_worker_id: str | None,
    expected_claim_generation: int | None,
) -> tuple[int, int, int]:
    """Read reserved, confirmed and uncertain micros, checking ownership before mutation."""
    row = conn.execute(sql["attempt_budget_in_tx"], (attempt_id,)).fetchone()
    if row is None:
        raise KeyError(f"ExecutionAttempt not found: {attempt_id}")
    intent_id, state, reserved, confirmed, uncertain = row
    if expected_worker_id is not None or expected_claim_generation is not None:
        _assert_intent_ownership_in_tx(
            conn, intent_id, expected_worker_id, expected_claim_generation
        )
        if state != AttemptState.RUNNING:
            raise StaleOwnershipError(f"Cannot update attempt {attempt_id}: state is {state}")
    return int(reserved), int(confirmed), int(uncertain)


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
        reserved, confirmed, uncertain = _attempt_budget_in_tx(
            conn, attempt_id, expected_worker_id, expected_claim_generation
        )
        if recorded_spend_usd is not None:
            target = usd_to_micros_ceil(recorded_spend_usd)
            newly_confirmed = max(0, target - confirmed)
            reserved = max(0, reserved - newly_confirmed)
            confirmed = target
        if state in (AttemptState.FAILED, AttemptState.CANCELLED):
            uncertain += reserved

        cur = conn.execute(
            sql["finalize_execution_attempt"],
            (
                state.value,
                confirmed,
                uncertain,
                error_message,
                utc_now().isoformat(),
                attempt_id,
                fenced,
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
    with transaction(conn, immediate=True):
        reserved, _, _ = _attempt_budget_in_tx(
            conn, attempt_id, expected_worker_id, expected_claim_generation
        )
        remaining_micros = _available_plan_budget_micros(conn, execution_plan_id)
        if chunk_micros > remaining_micros:
            return False, micros_to_usd(remaining_micros)

        conn.execute(sql["reserve_additional_chunk_budget"], (reserved + chunk_micros, attempt_id))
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
    with transaction(conn, immediate=True):
        _attempt_budget_in_tx(conn, attempt_id, expected_worker_id, expected_claim_generation)
        error = record_chunk(
            conn,
            attempt_id,
            settlement_key,
            reserve_usd=released_reserve_usd,
            confirmed_usd=actual_chunk_spend_usd,
            uncertain_usd=uncertain_spend_usd,
        )
    if error:
        raise error


def reconcile_attempt_uncertain_spend(
    conn: sqlite3.Connection,
    *,
    attempt_id: str,
    settlement_key: str,
    verified_total_chunk_spend_usd: float,
) -> None:
    with transaction(conn, immediate=True):
        error = record_chunk(
            conn, attempt_id, settlement_key, confirmed_usd=verified_total_chunk_spend_usd
        )
    if error:
        raise error


def get_plan_budget_summary(
    conn: sqlite3.Connection, execution_plan_id: str
) -> tuple[float, float, float]:
    """Return (total_authorised_usd, used_or_reserved_usd, remaining_usd)."""
    total_micros, used_micros, rem_micros = _plan_budget_micros(conn, execution_plan_id)
    return (micros_to_usd(total_micros), micros_to_usd(used_micros), micros_to_usd(rem_micros))


def _row_to_attempt(row: sqlite3.Row) -> ExecutionAttempt:
    fields = dict(row)
    fields["reserved_budget_usd"] = micros_to_usd(fields.pop("reserved_budget_micros"))
    fields["recorded_spend_usd"] = micros_to_usd(fields.pop("confirmed_spend_micros"))
    fields["uncertain_spend_usd"] = micros_to_usd(fields.pop("uncertain_spend_micros"))
    return ExecutionAttempt.model_validate(fields)


def get_execution_attempt(conn: sqlite3.Connection, attempt_id: str) -> ExecutionAttempt:
    row = _named_rows(conn, sql["get_execution_attempt"], (attempt_id,)).fetchone()
    if row is None:
        raise KeyError(f"ExecutionAttempt not found: {attempt_id}")
    return _row_to_attempt(row)


def get_latest_attempt_for_plan(
    conn: sqlite3.Connection, execution_plan_id: str
) -> ExecutionAttempt | None:
    row = _named_rows(conn, sql["get_latest_attempt_for_plan"], (execution_plan_id,)).fetchone()
    return _row_to_attempt(row) if row is not None else None


def create_publication_intent(conn: sqlite3.Connection, intent: PublicationIntent) -> None:
    conn.execute(
        sql["create_publication_intent"],
        dict(
            intent,
            created_at=intent.created_at.isoformat(),
            reconciled_at=_isoformat(intent.reconciled_at),
        ),
    )


def update_publication_intent_status(
    conn: sqlite3.Connection, publication_id: str, status: str
) -> None:
    conn.execute(
        sql["update_publication_intent_status"], (status, utc_now().isoformat(), publication_id)
    )


def get_publication_intent(conn: sqlite3.Connection, publication_id: str) -> PublicationIntent:
    row = _named_rows(conn, sql["get_publication_intent"], (publication_id,)).fetchone()
    if row is None:
        raise KeyError(f"PublicationIntent not found: {publication_id}")
    return PublicationIntent.model_validate(dict(row))


def list_pending_publication_intents(
    conn: sqlite3.Connection, transformation_id: str | None = None
) -> list[PublicationIntent]:
    """List PENDING publication intents for reconciliation after worker crash."""
    rows = _named_rows(
        conn, sql["list_pending_publication_intents"], (transformation_id, transformation_id)
    )
    return [PublicationIntent.model_validate(dict(row)) for row in rows]


def record_audit_event(conn: sqlite3.Connection, event: AuditEvent) -> None:
    conn.execute(sql["record_audit_event"], dict(event, created_at=event.created_at.isoformat()))


def list_audit_events(conn: sqlite3.Connection, transformation_id: str) -> list[AuditEvent]:
    rows = _named_rows(conn, sql["list_audit_events"], (transformation_id,))
    return [AuditEvent.model_validate(dict(row)) for row in rows]
