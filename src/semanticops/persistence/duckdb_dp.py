"""Explicit DuckDB data-plane persistence functions (ADR-0001, ADR-0002, ADR-0006, ADR-0008)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from semanticops.domain.hashing import (
    build_duckdb_current_results_view_sql,
    current_results_view_name,
    duckdb_deletion_where_sql,
)
from semanticops.domain.models import (
    AuthorisationKind,
    CostBoundViolationError,
    DeletionSemantics,
    FieldSpec,
    InferenceOutcome,
    PublicationRecord,
    TransformationContract,
    TransformationManifest,
    utc_now,
)
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil, usd_to_micros_floor


class PublicationConflictError(RuntimeError):
    """Raised when publication_history expected generation does not match."""


@dataclass(frozen=True)
class SourceRow:
    record_id: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class ViewPendingRow:
    record_id: str
    input_revision: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class WriteSummary:
    valid_inserted: int
    valid_skipped_existing: int
    skipped_erased: int
    failures_recorded: int


def connect_dp(db_path: Path) -> duckdb.DuckDBPyConnection:
    """Open DuckDB data-plane connection pinned to UTC session timezone."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    conn.execute("SET TimeZone = 'UTC'")
    return conn


def init_dp_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Initialize source table, history simulation, results, production_runs, and pub history."""
    conn.execute(
        """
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

        CREATE TABLE IF NOT EXISTS production_chunk_settlements (
            run_id VARCHAR NOT NULL,
            settlement_key VARCHAR NOT NULL,
            released_reserve_micros BIGINT NOT NULL CHECK (released_reserve_micros >= 0),
            confirmed_spend_micros BIGINT NOT NULL CHECK (confirmed_spend_micros >= 0),
            uncertain_spend_micros BIGINT NOT NULL CHECK (uncertain_spend_micros >= 0),
            cost_bound_violated BOOLEAN NOT NULL DEFAULT FALSE,
            reconciled BOOLEAN NOT NULL DEFAULT FALSE,
            settled_at VARCHAR NOT NULL,
            PRIMARY KEY (run_id, settlement_key)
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
        """
    )


def ensure_current_results_view(
    conn: duckdb.DuckDBPyConnection,
    spec: TransformationContract | TransformationManifest,
) -> str:
    """Create or replace contract-generated v_<transformation_id>_current_results view."""
    ddl = build_duckdb_current_results_view_sql(spec)
    conn.execute(ddl)
    return current_results_view_name(spec.transformation_id)


def seed_source_conversations(
    conn: duckdb.DuckDBPyConnection, rows: Sequence[dict[str, Any]]
) -> int:
    """Seed or upsert rows into customer_conversations and append history version."""
    conn.execute("BEGIN TRANSACTION")
    try:
        next_ver_row = conn.execute(
            "SELECT COALESCE(MAX(source_version), 0) + 1 FROM customer_conversations_history"
        ).fetchone()
        ver = int(next_ver_row[0]) if next_ver_row is not None else 1
        for r in rows:
            conn.execute(
                """
                INSERT INTO customer_conversations(conversation_id, language, text, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (conversation_id) DO UPDATE SET
                    language = excluded.language,
                    text = excluded.text,
                    updated_at = excluded.updated_at
                """,
                [r["conversation_id"], r["language"], r["text"], r["updated_at"]],
            )
            conn.execute(
                """
                INSERT INTO customer_conversations_history(
                    conversation_id, source_version, language, text, updated_at, is_deleted
                ) VALUES (?, ?, ?, ?, ?, FALSE)
                """,
                [r["conversation_id"], ver, r["language"], r["text"], r["updated_at"]],
            )
        conn.execute("COMMIT")
        return ver
    except Exception:
        conn.execute("ROLLBACK")
        raise


def update_source_conversation(
    conn: duckdb.DuckDBPyConnection,
    *,
    conversation_id: str,
    language: str | None,
    text: str | None,
    updated_at: str | None = None,
) -> int:
    """Correct an existing conversation row and append new source_version."""
    ts = updated_at or utc_now().isoformat()
    return seed_source_conversations(
        conn,
        [
            {
                "conversation_id": conversation_id,
                "language": language,
                "text": text,
                "updated_at": ts,
            }
        ],
    )


def insert_late_arrival(
    conn: duckdb.DuckDBPyConnection,
    *,
    conversation_id: str,
    language: str | None,
    text: str | None,
    updated_at: str | None = None,
) -> int:
    """Insert a late-arriving conversation and append new source_version."""
    return update_source_conversation(
        conn,
        conversation_id=conversation_id,
        language=language,
        text=text,
        updated_at=updated_at,
    )


def erase_source_conversation(
    conn: duckdb.DuckDBPyConnection,
    *,
    conversation_id: str,
) -> int:
    """Hard-delete a source record, record PII-free erasure tombstone, and purge its results."""
    now_iso = utc_now().isoformat()
    conn.execute("BEGIN TRANSACTION")
    try:
        next_ver_row = conn.execute(
            "SELECT COALESCE(MAX(source_version), 0) + 1 FROM customer_conversations_history"
        ).fetchone()
        ver = int(next_ver_row[0]) if next_ver_row is not None else 1

        conn.execute(
            "DELETE FROM customer_conversations WHERE conversation_id = ?",
            [conversation_id],
        )
        conn.execute(
            """
            INSERT INTO customer_conversations_history(
                conversation_id, source_version, language, text, updated_at, is_deleted
            ) VALUES (?, ?, NULL, NULL, ?, TRUE)
            """,
            [conversation_id, ver, now_iso],
        )
        conn.execute(
            """
            INSERT INTO erased_records(input_record_id, erased_at)
            VALUES (?, ?)
            ON CONFLICT (input_record_id) DO UPDATE SET erased_at = excluded.erased_at
            """,
            [conversation_id, now_iso],
        )
        conn.execute("DELETE FROM results WHERE input_record_id = ?", [conversation_id])
        conn.execute("DELETE FROM result_failures WHERE input_record_id = ?", [conversation_id])
        conn.execute("COMMIT")
        return ver
    except Exception:
        conn.execute("ROLLBACK")
        raise


def get_latest_source_version(conn: duckdb.DuckDBPyConnection) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(source_version), 0) FROM customer_conversations_history"
    ).fetchone()
    return int(row[0]) if row is not None else 0


def load_live_source_rows(
    conn: duckdb.DuckDBPyConnection,
    *,
    source_table: str,
    source_record_id: str,
    input_fields: Sequence[FieldSpec],
    deletion_semantics: DeletionSemantics,
) -> list[SourceRow]:
    """Read active rows from the configured source table honoring deletion_semantics."""
    fields_sql = ", ".join(f.name for f in input_fields)
    where_sql = duckdb_deletion_where_sql(deletion_semantics, table_alias="src")
    rows = conn.execute(
        f"SELECT src.{source_record_id}, {fields_sql} "
        f"FROM {source_table} src {where_sql} ORDER BY src.{source_record_id}"
    ).fetchall()
    result: list[SourceRow] = []
    for row in rows:
        payload = {f.name: row[idx + 1] for idx, f in enumerate(input_fields)}
        result.append(SourceRow(record_id=str(row[0]), payload=payload))
    return result


def load_snapshot_source_rows(
    conn: duckdb.DuckDBPyConnection,
    *,
    source_table: str,
    source_record_id: str,
    input_fields: Sequence[FieldSpec],
    source_version: int,
) -> list[SourceRow]:
    """Read source state pinned at source_version (simulating Delta VERSION AS OF V)."""
    fields_sql = ", ".join(f.name for f in input_fields)
    rows = conn.execute(
        f"""
        SELECT {source_record_id}, {fields_sql}
        FROM (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY {source_record_id} ORDER BY source_version DESC
            ) AS rn
            FROM {source_table}_history
            WHERE source_version <= ?
        )
        WHERE rn = 1 AND is_deleted = FALSE
        ORDER BY {source_record_id}
        """,
        [source_version],
    ).fetchall()
    result: list[SourceRow] = []
    for row in rows:
        payload = {f.name: row[idx + 1] for idx, f in enumerate(input_fields)}
        result.append(SourceRow(record_id=str(row[0]), payload=payload))
    return result


def query_pending_from_view(
    conn: duckdb.DuckDBPyConnection,
    *,
    transformation_id: str,
    source_table: str,
    source_record_id: str,
    input_fields: Sequence[FieldSpec],
) -> list[ViewPendingRow]:
    """Read PENDING records with their SQL-computed input_revision directly from the view."""
    view_name = current_results_view_name(transformation_id)
    fields_sql = ", ".join(f"src.{f.name}" for f in input_fields)
    rows = conn.execute(
        f"""
        SELECT v.input_record_id, v.input_revision, {fields_sql}
        FROM {view_name} v
        JOIN {source_table} src ON src.{source_record_id} = v.input_record_id
        WHERE v.result_status = 'PENDING'
        ORDER BY v.input_record_id ASC
        """
    ).fetchall()
    pending: list[ViewPendingRow] = []
    for row in rows:
        payload = {f.name: row[idx + 2] for idx, f in enumerate(input_fields)}
        pending.append(
            ViewPendingRow(
                record_id=str(row[0]),
                input_revision=str(row[1]),
                payload=payload,
            )
        )
    return pending


def create_production_run(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    transformation_id: str,
    release_id: str,
    spend_date: str,
) -> None:
    conn.execute("BEGIN TRANSACTION")
    try:
        conn.execute(
            """
            INSERT INTO production_runs(
                run_id, transformation_id, release_id, spend_date,
                reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
                cost_bound_violated, cost_bound_violated_at, status, started_at, finished_at
            ) VALUES (?, ?, ?, ?, 0, 0, 0, FALSE, NULL, 'RUNNING', ?, NULL)
            """,
            [run_id, transformation_id, release_id, spend_date, utc_now().isoformat()],
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def get_production_run(conn: duckdb.DuckDBPyConnection, run_id: str) -> dict[str, Any]:
    """Read production run with computed USD values from integer micro-USD columns."""
    row = conn.execute(
        """
        SELECT run_id, transformation_id, release_id, spend_date,
               reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros,
               cost_bound_violated, cost_bound_violated_at, status, started_at, finished_at
        FROM production_runs WHERE run_id = ?
        """,
        [run_id],
    ).fetchone()
    if row is None:
        raise KeyError(f"Production run not found: {run_id}")
    res_m = int(row[4])
    conf_m = int(row[5])
    unc_m = int(row[6])
    return {
        "run_id": str(row[0]),
        "transformation_id": str(row[1]),
        "release_id": str(row[2]),
        "spend_date": str(row[3]),
        "reserved_budget_micros": res_m,
        "confirmed_spend_micros": conf_m,
        "uncertain_spend_micros": unc_m,
        "reserved_budget_usd": micros_to_usd(res_m),
        "recorded_spend_usd": micros_to_usd(conf_m),
        "uncertain_spend_usd": micros_to_usd(unc_m),
        "cost_bound_violated": bool(row[7]),
        "cost_bound_violated_at": row[8],
        "status": str(row[9]),
        "started_at": row[10],
        "finished_at": row[11],
    }


def has_production_cost_bound_violation(
    conn: duckdb.DuckDBPyConnection,
    *,
    transformation_id: str,
    spend_date: str,
    release_id: str,
) -> bool:
    """Return True if a cost-bound violation is recorded for this release and spend date."""
    viol_row = conn.execute(
        """
        SELECT COUNT(*) FROM production_runs
        WHERE transformation_id = ? AND spend_date = ? AND release_id = ?
          AND cost_bound_violated = TRUE
        """,
        [transformation_id, spend_date, release_id],
    ).fetchone()
    return viol_row is not None and int(viol_row[0]) > 0


def reserve_production_chunk_budget(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    transformation_id: str,
    spend_date: str,
    chunk_reserve_usd: float,
    max_cost_per_run: float,
    max_daily_cost: float,
) -> bool:
    """Atomically reserve chunk budget against per-run and daily caps in integer micro-USD."""
    chunk_micros = usd_to_micros_ceil(chunk_reserve_usd)
    max_run_micros = usd_to_micros_floor(max_cost_per_run)
    max_day_micros = usd_to_micros_floor(max_daily_cost)

    conn.execute("BEGIN TRANSACTION")
    try:
        run_row = conn.execute(
            """
            SELECT release_id, reserved_budget_micros,
                   confirmed_spend_micros, uncertain_spend_micros
            FROM production_runs
            WHERE run_id = ?
            """,
            [run_id],
        ).fetchone()
        if run_row is None:
            raise KeyError(f"Production run not found: {run_id}")
        release_id = str(run_row[0])
        run_res = int(run_row[1])
        run_used = run_res + int(run_row[2]) + int(run_row[3])

        viol_row = conn.execute(
            """
            SELECT COUNT(*) FROM production_runs
            WHERE transformation_id = ? AND spend_date = ? AND release_id = ?
              AND cost_bound_violated = TRUE
            """,
            [transformation_id, spend_date, release_id],
        ).fetchone()
        if viol_row is not None and int(viol_row[0]) > 0:
            conn.execute("COMMIT")
            raise CostBoundViolationError(
                f"Cost-bound violation recorded for {transformation_id} release {release_id} "
                f"on {spend_date}; further inference blocked until contract/model is fixed"
            )

        day_row = conn.execute(
            """
            SELECT COALESCE(
                SUM(confirmed_spend_micros + uncertain_spend_micros + reserved_budget_micros),
                0
            )
            FROM production_runs
            WHERE transformation_id = ? AND spend_date = ?
            """,
            [transformation_id, spend_date],
        ).fetchone()
        day_used = int(day_row[0]) if day_row is not None else 0

        if (run_used + chunk_micros > max_run_micros) or (day_used + chunk_micros > max_day_micros):
            conn.execute("COMMIT")
            return False

        new_res = run_res + chunk_micros
        conn.execute(
            """
            UPDATE production_runs
            SET reserved_budget_micros = ?
            WHERE run_id = ?
            """,
            [new_res, run_id],
        )
        conn.execute("COMMIT")
        return True
    except Exception:
        if isinstance(conn, duckdb.DuckDBPyConnection):
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
        raise


def settle_production_chunk_budget(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    released_reserve_usd: float,
    actual_chunk_spend_usd: float,
    uncertain_spend_usd: float = 0.0,
    settlement_key: str | None = None,
) -> None:
    """Release chunk reservation and add confirmed/uncertain spend idempotently.

    Always commits confirmed + uncertain expenditure first so ledgers never undercount
    incurred cost, then raises CostBoundViolationError on overrun.
    """
    rel_micros = usd_to_micros_ceil(released_reserve_usd)
    conf_micros = usd_to_micros_ceil(actual_chunk_spend_usd)
    unc_micros = usd_to_micros_ceil(uncertain_spend_usd)
    overrun = (conf_micros + unc_micros) > rel_micros
    now_iso = utc_now().isoformat()

    conn.execute("BEGIN TRANSACTION")
    try:
        if settlement_key is not None:
            existing = conn.execute(
                """
                SELECT cost_bound_violated, confirmed_spend_micros,
                       uncertain_spend_micros, released_reserve_micros
                FROM production_chunk_settlements
                WHERE run_id = ? AND settlement_key = ?
                """,
                [run_id, settlement_key],
            ).fetchone()
            if existing is not None:
                prior_overrun = bool(existing[0])
                conn.execute("COMMIT")
                if prior_overrun:
                    raise CostBoundViolationError(
                        f"Actual production chunk spend "
                        f"${micros_to_usd(int(existing[1]) + int(existing[2])):.6f} "
                        f"exceeded worst-case reservation ${micros_to_usd(int(existing[3])):.6f}"
                    )
                return

        run_row = conn.execute(
            """
            SELECT reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros
            FROM production_runs WHERE run_id = ?
            """,
            [run_id],
        ).fetchone()
        if run_row is None:
            raise KeyError(f"Production run not found: {run_id}")
        new_res = max(0, int(run_row[0]) - rel_micros)
        new_conf = int(run_row[1]) + conf_micros
        new_unc = int(run_row[2]) + unc_micros

        if settlement_key is not None:
            conn.execute(
                """
                INSERT INTO production_chunk_settlements(
                    run_id, settlement_key, released_reserve_micros,
                    confirmed_spend_micros, uncertain_spend_micros,
                    cost_bound_violated, reconciled, settled_at
                ) VALUES (?, ?, ?, ?, ?, ?, FALSE, ?)
                """,
                [run_id, settlement_key, rel_micros, conf_micros, unc_micros, overrun, now_iso],
            )

        conn.execute(
            """
            UPDATE production_runs
            SET reserved_budget_micros = ?,
                confirmed_spend_micros = ?,
                uncertain_spend_micros = ?,
                cost_bound_violated = CASE WHEN ? THEN TRUE ELSE cost_bound_violated END,
                cost_bound_violated_at = CASE WHEN ? THEN ? ELSE cost_bound_violated_at END
            WHERE run_id = ?
            """,
            [
                new_res,
                new_conf,
                new_unc,
                overrun,
                overrun,
                now_iso,
                run_id,
            ],
        )
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    if overrun:
        raise CostBoundViolationError(
            f"Actual production chunk spend ${micros_to_usd(conf_micros + unc_micros):.6f} "
            f"exceeded worst-case reservation ${micros_to_usd(rel_micros):.6f}"
        )


def reconcile_production_uncertain_spend(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    settlement_key: str,
    verified_total_chunk_spend_usd: float,
) -> None:
    """Idempotently replace uncertain spend for a production chunk with verified provider usage."""
    verified_micros = usd_to_micros_ceil(verified_total_chunk_spend_usd)
    now_iso = utc_now().isoformat()
    overrun = False
    rel_micros = 0

    conn.execute("BEGIN TRANSACTION")
    try:
        srow = conn.execute(
            """
            SELECT released_reserve_micros, confirmed_spend_micros,
                   uncertain_spend_micros, reconciled
            FROM production_chunk_settlements
            WHERE run_id = ? AND settlement_key = ?
            """,
            [run_id, settlement_key],
        ).fetchone()
        if srow is None:
            raise KeyError(f"Production settlement not found: {run_id}/{settlement_key}")
        if bool(srow[3]):
            conn.execute("COMMIT")
            return
        rel_micros = int(srow[0])
        old_conf = int(srow[1])
        old_unc = int(srow[2])
        delta_conf = verified_micros - old_conf
        overrun = verified_micros > rel_micros

        rrow = conn.execute(
            "SELECT confirmed_spend_micros, uncertain_spend_micros "
            "FROM production_runs WHERE run_id = ?",
            [run_id],
        ).fetchone()
        if rrow is None:
            raise KeyError(f"Production run not found: {run_id}")
        new_conf = max(0, int(rrow[0]) + delta_conf)
        new_unc = max(0, int(rrow[1]) - old_unc)

        conn.execute(
            """
            UPDATE production_chunk_settlements
            SET confirmed_spend_micros = ?,
                uncertain_spend_micros = 0,
                cost_bound_violated = CASE WHEN ? THEN TRUE ELSE cost_bound_violated END,
                reconciled = TRUE,
                settled_at = ?
            WHERE run_id = ? AND settlement_key = ?
            """,
            [verified_micros, overrun, now_iso, run_id, settlement_key],
        )
        conn.execute(
            """
            UPDATE production_runs
            SET confirmed_spend_micros = ?,
                uncertain_spend_micros = ?,
                cost_bound_violated = CASE WHEN ? THEN TRUE ELSE cost_bound_violated END,
                cost_bound_violated_at = CASE WHEN ? THEN ? ELSE cost_bound_violated_at END
            WHERE run_id = ?
            """,
            [
                new_conf,
                new_unc,
                overrun,
                overrun,
                now_iso,
                run_id,
            ],
        )
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    if overrun:
        raise CostBoundViolationError(
            f"Verified production chunk spend ${micros_to_usd(verified_micros):.6f} "
            f"exceeded worst-case reservation ${micros_to_usd(rel_micros):.6f}"
        )


def finish_production_run(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    recorded_spend_usd: float | None = None,
    status: str = "SUCCEEDED",
) -> None:
    """Finalize production run; convert unsettled reservations to uncertain spend on failure."""
    conn.execute("BEGIN TRANSACTION")
    try:
        row = conn.execute(
            """
            SELECT reserved_budget_micros, confirmed_spend_micros, uncertain_spend_micros
            FROM production_runs WHERE run_id = ?
            """,
            [run_id],
        ).fetchone()
        if row is None:
            raise KeyError(f"Production run not found: {run_id}")
        curr_res = int(row[0])
        curr_conf = int(row[1])
        curr_unc = int(row[2])

        is_failure = status != "SUCCEEDED"
        if recorded_spend_usd is not None:
            target_conf = usd_to_micros_ceil(recorded_spend_usd)
            delta_conf = max(0, target_conf - curr_conf)
            unsettled = max(0, curr_res - delta_conf) if is_failure else 0
            new_conf = target_conf
        else:
            unsettled = curr_res if is_failure else 0
            new_conf = curr_conf
        new_unc = curr_unc + unsettled

        conn.execute(
            """
            UPDATE production_runs
            SET reserved_budget_micros = 0,
                confirmed_spend_micros = ?,
                uncertain_spend_micros = ?,
                status = ?,
                finished_at = ?
            WHERE run_id = ?
            """,
            [
                new_conf,
                new_unc,
                status,
                utc_now().isoformat(),
                run_id,
            ],
        )
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise


def get_daily_production_spend_dp(
    conn: duckdb.DuckDBPyConnection, transformation_id: str, spend_date: str
) -> float:
    row = conn.execute(
        """
        SELECT COALESCE(
            SUM(confirmed_spend_micros + uncertain_spend_micros + reserved_budget_micros),
            0
        )
        FROM production_runs
        WHERE transformation_id = ? AND spend_date = ?
        """,
        [transformation_id, spend_date],
    ).fetchone()
    return micros_to_usd(int(row[0])) if row is not None else 0.0


def get_committed_result_keys(
    conn: duckdb.DuckDBPyConnection, transformation_id: str, release_id: str
) -> set[tuple[str, str]]:
    rows = conn.execute(
        """
        SELECT input_record_id, input_revision
        FROM results
        WHERE transformation_id = ? AND release_id = ?
        """,
        [transformation_id, release_id],
    ).fetchall()
    return {(str(r[0]), str(r[1])) for r in rows}


def get_exhausted_failure_keys(
    conn: duckdb.DuckDBPyConnection,
    transformation_id: str,
    release_id: str,
    max_retries: int,
) -> set[tuple[str, str]]:
    rows = conn.execute(
        """
        SELECT input_record_id, input_revision
        FROM result_failures
        WHERE transformation_id = ? AND release_id = ? AND retry_count >= ?
        """,
        [transformation_id, release_id, max_retries],
    ).fetchall()
    return {(str(r[0]), str(r[1])) for r in rows}


def write_results_batch(
    conn: duckdb.DuckDBPyConnection,
    *,
    transformation_id: str,
    source_table: str,
    source_record_id: str,
    deletion_semantics: DeletionSemantics,
    release_id: str,
    outcomes: Sequence[InferenceOutcome],
    execution_attempt_id: str | None,
) -> WriteSummary:
    """First-valid-write-wins into results with hard & soft deletion erasure guard."""
    now_iso = utc_now().isoformat()
    erased_ids = {
        str(r[0]) for r in conn.execute("SELECT input_record_id FROM erased_records").fetchall()
    }
    where_sql = duckdb_deletion_where_sql(deletion_semantics, table_alias="src")
    live_ids = {
        str(r[0])
        for r in conn.execute(
            f"SELECT src.{source_record_id} FROM {source_table} src {where_sql}"
        ).fetchall()
    }

    valid_inserted = 0
    valid_skipped = 0
    skipped_erased = 0
    failures_recorded = 0

    conn.execute("BEGIN TRANSACTION")
    try:
        for outcome in outcomes:
            if outcome.input_record_id in erased_ids or outcome.input_record_id not in live_ids:
                skipped_erased += 1
                continue

            if outcome.output is not None:
                existing = conn.execute(
                    """
                    SELECT 1 FROM results
                    WHERE transformation_id = ? AND input_record_id = ?
                      AND input_revision = ? AND release_id = ?
                    """,
                    [
                        transformation_id,
                        outcome.input_record_id,
                        outcome.input_revision,
                        release_id,
                    ],
                ).fetchone()
                if existing is not None:
                    valid_skipped += 1
                    continue
                conn.execute(
                    """
                    INSERT INTO results(
                        transformation_id, input_record_id, input_revision, release_id,
                        result_json, processed_at, execution_attempt_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT DO NOTHING
                    """,
                    [
                        transformation_id,
                        outcome.input_record_id,
                        outcome.input_revision,
                        release_id,
                        outcome.output.model_dump_json(),
                        now_iso,
                        execution_attempt_id,
                    ],
                )
                valid_inserted += 1
            else:
                conn.execute(
                    """
                    INSERT INTO result_failures(
                        transformation_id, input_record_id, input_revision, release_id,
                        retry_count, last_error_code, last_failed_at
                    ) VALUES (?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT (transformation_id, input_record_id, input_revision, release_id)
                    DO UPDATE SET
                        retry_count = result_failures.retry_count + 1,
                        last_error_code = excluded.last_error_code,
                        last_failed_at = excluded.last_failed_at
                    """,
                    [
                        transformation_id,
                        outcome.input_record_id,
                        outcome.input_revision,
                        release_id,
                        outcome.error_code or "INVALID_OUTPUT",
                        now_iso,
                    ],
                )
                failures_recorded += 1
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return WriteSummary(
        valid_inserted=valid_inserted,
        valid_skipped_existing=valid_skipped,
        skipped_erased=skipped_erased,
        failures_recorded=failures_recorded,
    )


def sweep_erased_results(conn: duckdb.DuckDBPyConnection) -> int:
    """Post-attempt erasure sweep closing any TOCTOU window (ADR-0005)."""
    conn.execute("BEGIN TRANSACTION")
    try:
        before_row = conn.execute("SELECT COUNT(*) FROM results").fetchone()
        before = int(before_row[0]) if before_row else 0
        conn.execute(
            """
            DELETE FROM results
            WHERE input_record_id IN (SELECT input_record_id FROM erased_records)
            """
        )
        conn.execute(
            """
            DELETE FROM result_failures
            WHERE input_record_id IN (SELECT input_record_id FROM erased_records)
            """
        )
        after_row = conn.execute("SELECT COUNT(*) FROM results").fetchone()
        after = int(after_row[0]) if after_row else 0
        conn.execute("COMMIT")
        return before - after
    except Exception:
        conn.execute("ROLLBACK")
        raise


def get_current_generation(conn: duckdb.DuckDBPyConnection, transformation_id: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(generation), 0) FROM publication_history WHERE transformation_id = ?",
        [transformation_id],
    ).fetchone()
    return int(row[0]) if row is not None else 0


def get_current_publication(
    conn: duckdb.DuckDBPyConnection, transformation_id: str
) -> PublicationRecord | None:
    row = conn.execute(
        """
        SELECT publication_id, transformation_id, generation, previous_generation,
               release_id, manifest_json, authorisation_id, authorisation_kind,
               execution_plan_id, execution_attempt_id, source_snapshot_ref,
               published_by, published_at
        FROM publication_history
        WHERE transformation_id = ?
        ORDER BY generation DESC LIMIT 1
        """,
        [transformation_id],
    ).fetchone()
    if row is None:
        return None
    return _row_to_pub(row)


def lookup_publication_by_id(
    conn: duckdb.DuckDBPyConnection, publication_id: str
) -> PublicationRecord | None:
    row = conn.execute(
        """
        SELECT publication_id, transformation_id, generation, previous_generation,
               release_id, manifest_json, authorisation_id, authorisation_kind,
               execution_plan_id, execution_attempt_id, source_snapshot_ref,
               published_by, published_at
        FROM publication_history
        WHERE publication_id = ?
        """,
        [publication_id],
    ).fetchone()
    return _row_to_pub(row) if row is not None else None


def is_release_published(conn: duckdb.DuckDBPyConnection, release_id: str) -> bool:
    """Return True if release_id has ever been recorded in publication_history."""
    row = conn.execute(
        "SELECT 1 FROM publication_history WHERE release_id = ? LIMIT 1",
        [release_id],
    ).fetchone()
    return row is not None


def list_publications(
    conn: duckdb.DuckDBPyConnection, transformation_id: str
) -> list[PublicationRecord]:
    rows = conn.execute(
        """
        SELECT publication_id, transformation_id, generation, previous_generation,
               release_id, manifest_json, authorisation_id, authorisation_kind,
               execution_plan_id, execution_attempt_id, source_snapshot_ref,
               published_by, published_at
        FROM publication_history
        WHERE transformation_id = ?
        ORDER BY generation ASC
        """,
        [transformation_id],
    ).fetchall()
    return [_row_to_pub(r) for r in rows]


def _row_to_pub(row: tuple[Any, ...]) -> PublicationRecord:
    return PublicationRecord(
        publication_id=str(row[0]),
        transformation_id=str(row[1]),
        generation=int(row[2]),
        previous_generation=int(row[3]),
        release_id=str(row[4]),
        manifest_json=str(row[5]),
        authorisation_id=str(row[6]),
        authorisation_kind=AuthorisationKind(str(row[7])),
        execution_plan_id=str(row[8]) if row[8] is not None else None,
        execution_attempt_id=str(row[9]) if row[9] is not None else None,
        source_snapshot_ref=str(row[10]),
        published_by=str(row[11]),
        published_at=datetime.fromisoformat(str(row[12])),
    )


def commit_publication(
    conn: duckdb.DuckDBPyConnection, record: PublicationRecord
) -> PublicationRecord:
    """Conditionally insert publication row iff current MAX(generation) == previous_generation."""
    conn.execute("BEGIN TRANSACTION")
    try:
        existing_by_id = conn.execute(
            """
            SELECT publication_id, transformation_id, generation, previous_generation,
                   release_id, manifest_json, authorisation_id, authorisation_kind,
                   execution_plan_id, execution_attempt_id, source_snapshot_ref,
                   published_by, published_at
            FROM publication_history
            WHERE publication_id = ?
            """,
            [record.publication_id],
        ).fetchone()
        if existing_by_id is not None:
            conn.execute("COMMIT")
            return _row_to_pub(existing_by_id)

        curr_row = conn.execute(
            """
            SELECT COALESCE(MAX(generation), 0)
            FROM publication_history
            WHERE transformation_id = ?
            """,
            [record.transformation_id],
        ).fetchone()
        curr_gen = int(curr_row[0]) if curr_row is not None else 0
        if curr_gen != record.previous_generation:
            raise PublicationConflictError(
                f"Expected generation {record.previous_generation}, but data plane is at {curr_gen}"
            )

        conn.execute(
            """
            INSERT INTO publication_history(
                transformation_id, generation, previous_generation, publication_id,
                release_id, manifest_json, authorisation_id, authorisation_kind,
                execution_plan_id, execution_attempt_id, source_snapshot_ref,
                published_by, published_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.transformation_id,
                record.generation,
                record.previous_generation,
                record.publication_id,
                record.release_id,
                record.manifest_json,
                record.authorisation_id,
                record.authorisation_kind.value,
                record.execution_plan_id,
                record.execution_attempt_id,
                record.source_snapshot_ref,
                record.published_by,
                record.published_at.isoformat(),
            ],
        )
        conn.execute("COMMIT")
        return record
    except Exception:
        conn.execute("ROLLBACK")
        raise


def query_current_results(
    conn: duckdb.DuckDBPyConnection, transformation_id: str
) -> list[dict[str, Any]]:
    """Query v_<transformation_id>_current_results into structured dicts."""
    view_name = current_results_view_name(transformation_id)
    rows = conn.execute(
        f"""
        SELECT v.transformation_id, v.generation, v.release_id, v.input_record_id,
               v.input_revision, v.result_json, v.execution_attempt_id,
               v.processed_at, v.failure_error_code, v.result_status,
               src.language, src.text
        FROM {view_name} v
        JOIN customer_conversations src ON src.conversation_id = v.input_record_id
        ORDER BY v.input_record_id ASC
        """
    ).fetchall()
    output: list[dict[str, Any]] = []
    for r in rows:
        parsed = json.loads(r[5]) if r[5] is not None else None
        output.append(
            {
                "transformation_id": r[0],
                "generation": r[1],
                "release_id": r[2],
                "input_record_id": r[3],
                "input_revision": r[4],
                "sentiment": parsed["sentiment"] if parsed else None,
                "explanation": parsed["explanation"] if parsed else None,
                "execution_attempt_id": r[6],
                "processed_at": r[7],
                "failure_error_code": r[8],
                "result_status": r[9],
                "language": r[10],
                "text": r[11],
            }
        )
    return output
