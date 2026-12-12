"""Explicit DuckDB data-plane persistence functions (ADR-0001, ADR-0002, ADR-0006, ADR-0008)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from semanticops.domain.hashing import (
    build_duckdb_current_results_view_sql,
    current_results_view_name,
    duckdb_deletion_where_sql,
)
from semanticops.domain.models import (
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
from semanticops.persistence.ledger import init_ledger, record_chunk
from semanticops.sql import duckdb as sql
from semanticops.sql import identifier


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
    set_utc(conn)
    return conn


def set_utc(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(sql["set_utc"])


@contextmanager
def _transaction(conn: duckdb.DuckDBPyConnection) -> Iterator[None]:
    conn.execute("BEGIN TRANSACTION")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        # A failed commit may already have rolled back. Preserve the original error.
        with suppress(duckdb.Error):
            conn.execute("ROLLBACK")
        raise


def init_dp_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Initialize source table, history simulation, results, production_runs, and pub history."""
    conn.execute(sql["init_dp_schema"])
    with _transaction(conn):
        init_ledger(conn)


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
    with _transaction(conn):
        ver = get_latest_source_version(conn) + 1
        for r in rows:
            conn.execute(
                sql["upsert_source"],
                [r["conversation_id"], r["language"], r["text"], r["updated_at"]],
            )
            conn.execute(
                sql["record_source_version"],
                [r["conversation_id"], ver, r["language"], r["text"], r["updated_at"]],
            )
        return ver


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
        conn, conversation_id=conversation_id, language=language, text=text, updated_at=updated_at
    )


def erase_source_conversation(
    conn: duckdb.DuckDBPyConnection,
    *,
    conversation_id: str,
) -> int:
    """Hard-delete a source record, record PII-free erasure tombstone, and purge its results."""
    now_iso = utc_now().isoformat()
    with _transaction(conn):
        ver = get_latest_source_version(conn) + 1

        conn.execute(sql["delete_source"], [conversation_id])
        conn.execute(sql["record_deleted_version"], [conversation_id, ver, now_iso])
        conn.execute(sql["record_erasure"], [conversation_id, now_iso])
        conn.execute(sql["erase_results"], [conversation_id])
        conn.execute(sql["erase_failures"], [conversation_id])
        return ver


def get_latest_source_version(conn: duckdb.DuckDBPyConnection) -> int:
    row = conn.execute(sql["get_latest_source_version"]).fetchone()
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
        sql["load_live_source_rows"].format(
            source_record_id=identifier(source_record_id),
            fields_sql=fields_sql,
            source_table=identifier(source_table),
            where_sql=where_sql,
        )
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
        sql["load_snapshot_source_rows"].format(
            source_record_id=identifier(source_record_id),
            fields_sql=fields_sql,
            source_table=identifier(source_table),
        ),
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
        sql["query_pending_from_view"].format(
            fields_sql=fields_sql,
            view_name=view_name,
            source_table=identifier(source_table),
            source_record_id=identifier(source_record_id),
        )
    ).fetchall()
    pending: list[ViewPendingRow] = []
    for row in rows:
        payload = {f.name: row[idx + 2] for idx, f in enumerate(input_fields)}
        pending.append(
            ViewPendingRow(record_id=str(row[0]), input_revision=str(row[1]), payload=payload)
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
    with _transaction(conn):
        conn.execute(
            sql["create_production_run"],
            [run_id, transformation_id, release_id, spend_date, utc_now().isoformat()],
        )


def get_production_run(conn: duckdb.DuckDBPyConnection, run_id: str) -> dict[str, Any]:
    """Read production run with computed USD values from integer micro-USD columns."""
    row = conn.execute(sql["get_production_run"], [run_id]).fetchone()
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
        sql["has_production_cost_bound_violation"], [transformation_id, spend_date, release_id]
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

    with _transaction(conn):
        run_row = conn.execute(sql["production_balance"], [run_id]).fetchone()
        if run_row is None:
            raise KeyError(f"Production run not found: {run_id}")
        release_id = str(run_row[0])
        run_res = int(run_row[1])
        run_used = run_res + int(run_row[2]) + int(run_row[3])

        if has_production_cost_bound_violation(
            conn, transformation_id=transformation_id, spend_date=spend_date, release_id=release_id
        ):
            raise CostBoundViolationError(
                f"Cost-bound violation recorded for {transformation_id} release {release_id} "
                f"on {spend_date}; further inference blocked until contract/model is fixed"
            )

        day_used = _daily_production_spend_micros(conn, transformation_id, spend_date)

        if (run_used + chunk_micros > max_run_micros) or (day_used + chunk_micros > max_day_micros):
            return False

        new_res = run_res + chunk_micros
        conn.execute(sql["reserve_chunk"], [new_res, run_id])
        return True


def settle_production_chunk_budget(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    released_reserve_usd: float,
    actual_chunk_spend_usd: float,
    uncertain_spend_usd: float = 0.0,
    settlement_key: str | None = None,
) -> None:
    with _transaction(conn):
        error = record_chunk(
            conn,
            run_id,
            settlement_key,
            reserve_usd=released_reserve_usd,
            confirmed_usd=actual_chunk_spend_usd,
            uncertain_usd=uncertain_spend_usd,
        )
    if error:
        raise error


def reconcile_production_uncertain_spend(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    settlement_key: str,
    verified_total_chunk_spend_usd: float,
) -> None:
    with _transaction(conn):
        error = record_chunk(
            conn, run_id, settlement_key, confirmed_usd=verified_total_chunk_spend_usd
        )
    if error:
        raise error


def finish_production_run(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    recorded_spend_usd: float | None = None,
    status: str = "SUCCEEDED",
) -> None:
    """Finalize production run; convert unsettled reservations to uncertain spend on failure."""
    with _transaction(conn):
        row = conn.execute(sql["final_balance"], [run_id]).fetchone()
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
            sql["finish_run"],
            [
                new_conf,
                new_unc,
                status,
                utc_now().isoformat(),
                run_id,
            ],
        )


def get_daily_production_spend_dp(
    conn: duckdb.DuckDBPyConnection, transformation_id: str, spend_date: str
) -> float:
    return micros_to_usd(_daily_production_spend_micros(conn, transformation_id, spend_date))


def _daily_production_spend_micros(
    conn: duckdb.DuckDBPyConnection, transformation_id: str, spend_date: str
) -> int:
    row = conn.execute(
        sql["daily_production_spend_micros"], [transformation_id, spend_date]
    ).fetchone()
    return int(row[0]) if row is not None else 0


def get_committed_result_keys(
    conn: duckdb.DuckDBPyConnection, transformation_id: str, release_id: str
) -> set[tuple[str, str]]:
    rows = conn.execute(
        sql["get_committed_result_keys"], [transformation_id, release_id]
    ).fetchall()
    return {(str(r[0]), str(r[1])) for r in rows}


def get_exhausted_failure_keys(
    conn: duckdb.DuckDBPyConnection,
    transformation_id: str,
    release_id: str,
    max_retries: int,
) -> set[tuple[str, str]]:
    rows = conn.execute(
        sql["get_exhausted_failure_keys"], [transformation_id, release_id, max_retries]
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
    erased_ids = {str(r[0]) for r in conn.execute(sql["erased_ids"]).fetchall()}
    where_sql = duckdb_deletion_where_sql(deletion_semantics, table_alias="src")
    live_ids = {
        str(r[0])
        for r in conn.execute(
            sql["live_ids"].format(
                source_record_id=identifier(source_record_id),
                source_table=identifier(source_table),
                where_sql=where_sql,
            )
        ).fetchall()
    }

    valid_inserted = 0
    valid_skipped = 0
    skipped_erased = 0
    failures_recorded = 0

    with _transaction(conn):
        for outcome in outcomes:
            if outcome.input_record_id in erased_ids or outcome.input_record_id not in live_ids:
                skipped_erased += 1
                continue

            if outcome.output is not None:
                existing = conn.execute(
                    sql["result_exists"],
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
                    sql["insert_result"],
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
                    sql["record_failure"],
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

    return WriteSummary(
        valid_inserted=valid_inserted,
        valid_skipped_existing=valid_skipped,
        skipped_erased=skipped_erased,
        failures_recorded=failures_recorded,
    )


def sweep_erased_results(conn: duckdb.DuckDBPyConnection) -> int:
    """Post-attempt erasure sweep closing any TOCTOU window (ADR-0005)."""
    with _transaction(conn):
        before_row = conn.execute(sql["count_results"]).fetchone()
        before = int(before_row[0]) if before_row else 0
        conn.execute(sql["sweep_results"])
        conn.execute(sql["sweep_failures"])
        after_row = conn.execute(sql["count_results"]).fetchone()
        after = int(after_row[0]) if after_row else 0
        return before - after


def get_current_generation(conn: duckdb.DuckDBPyConnection, transformation_id: str) -> int:
    row = conn.execute(sql["get_current_generation"], [transformation_id]).fetchone()
    return int(row[0]) if row is not None else 0


_PUBLICATION_FIELDS = (
    "publication_id",
    "transformation_id",
    "generation",
    "previous_generation",
    "release_id",
    "manifest_json",
    "authorisation_id",
    "authorisation_kind",
    "execution_plan_id",
    "execution_attempt_id",
    "source_snapshot_ref",
    "published_by",
    "published_at",
)
_PUBLICATION_COLUMNS = ", ".join(_PUBLICATION_FIELDS)


def get_current_publication(
    conn: duckdb.DuckDBPyConnection, transformation_id: str
) -> PublicationRecord | None:
    row = conn.execute(
        sql["get_current_publication"].format(columns=_PUBLICATION_COLUMNS), [transformation_id]
    ).fetchone()
    if row is None:
        return None
    return _row_to_pub(row)


def lookup_publication_by_id(
    conn: duckdb.DuckDBPyConnection, publication_id: str
) -> PublicationRecord | None:
    row = conn.execute(
        sql["lookup_publication_by_id"].format(columns=_PUBLICATION_COLUMNS), [publication_id]
    ).fetchone()
    return _row_to_pub(row) if row is not None else None


def lookup_plan_publication(
    conn: duckdb.DuckDBPyConnection,
    *,
    transformation_id: str,
    execution_plan_id: str,
    release_id: str,
    expected_generation: int,
) -> PublicationRecord | None:
    """Find this plan's commit even if later generations have been published."""
    row = conn.execute(
        sql["lookup_plan_publication"].format(columns=_PUBLICATION_COLUMNS),
        [transformation_id, execution_plan_id, release_id, expected_generation],
    ).fetchone()
    return _row_to_pub(row) if row is not None else None


def is_release_published(conn: duckdb.DuckDBPyConnection, release_id: str) -> bool:
    """Return True if release_id has ever been recorded in publication_history."""
    row = conn.execute(sql["is_release_published"], [release_id]).fetchone()
    return row is not None


def list_publications(
    conn: duckdb.DuckDBPyConnection, transformation_id: str
) -> list[PublicationRecord]:
    rows = conn.execute(
        sql["list_publications"].format(columns=_PUBLICATION_COLUMNS), [transformation_id]
    ).fetchall()
    return [_row_to_pub(r) for r in rows]


def _row_to_pub(row: tuple[Any, ...]) -> PublicationRecord:
    return PublicationRecord.model_validate(dict(zip(_PUBLICATION_FIELDS, row, strict=True)))


def commit_publication(
    conn: duckdb.DuckDBPyConnection, record: PublicationRecord
) -> PublicationRecord:
    """Conditionally insert publication row iff current MAX(generation) == previous_generation."""
    with _transaction(conn):
        existing = lookup_publication_by_id(conn, record.publication_id)
        if existing is not None:
            return existing

        curr_gen = get_current_generation(conn, record.transformation_id)
        if curr_gen != record.previous_generation:
            raise PublicationConflictError(
                f"Expected generation {record.previous_generation}, but data plane is at {curr_gen}"
            )

        conn.execute(
            sql["commit_publication"],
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
        return record


def query_current_results(
    conn: duckdb.DuckDBPyConnection, transformation_id: str
) -> list[dict[str, Any]]:
    """Query v_<transformation_id>_current_results into structured dicts."""
    view_name = current_results_view_name(transformation_id)
    rows = conn.execute(sql["query_current_results"].format(view_name=view_name)).fetchall()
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
