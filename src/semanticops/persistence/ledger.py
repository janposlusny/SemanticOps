"""Append-only chunk accounting. Callers own the transaction, including balance updates."""

from __future__ import annotations

import sqlite3
import uuid

import duckdb

from semanticops.domain.models import CostBoundViolationError, utc_now
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil
from semanticops.sql import ledger as sql

Connection = sqlite3.Connection | duckdb.DuckDBPyConnection


def init_ledger(conn: Connection) -> None:
    local = isinstance(conn, sqlite3.Connection)
    reference = "REFERENCES execution_attempts (attempt_id)" if local else ""
    conn.execute(sql["create_ledger"].format(reference=reference))
    # Old rows already contributed to balances. Import only the last known event.
    if local:
        legacy, owner = "attempt_chunk_settlements", "attempt_id"
        tables = sql["sqlite_legacy"]
    else:
        legacy, owner = "production_chunk_settlements", "run_id"
        tables = sql["duckdb_legacy"]
    if conn.execute(tables, (legacy,)).fetchone():
        conn.execute(sql["copy_legacy"].format(owner=owner, legacy=legacy))
        conn.execute(sql["drop_legacy"].format(legacy=legacy))


def record_chunk(
    conn: Connection,
    owner_id: str,
    key: str | None,
    *,
    confirmed_usd: float,
    reserve_usd: float | None = None,
    uncertain_usd: float = 0.0,
) -> CostBoundViolationError | None:
    """Append usage or a verified replacement. Raise the returned error only after commit."""
    verifying = reserve_usd is None
    key = key if key is not None else uuid.uuid4().hex
    previous = conn.execute(sql["prior_event"], (owner_id, key)).fetchone()
    confirmed = usd_to_micros_ceil(confirmed_usd)
    uncertain = usd_to_micros_ceil(uncertain_usd)
    old_confirmed = old_uncertain = 0
    prior_violation = False
    if reserve_usd is None:
        if previous is None:
            raise KeyError(f"Settlement record not found: {owner_id}/{key}")
        kind, reserved, old_confirmed, old_uncertain, prior_violation = previous
        if kind == "VERIFIED":
            return None
    elif previous:
        _, reserved, confirmed, uncertain, prior_violation = previous
        if not prior_violation:
            return None
        return _overrun(confirmed + uncertain, reserved)
    else:
        reserved = usd_to_micros_ceil(reserve_usd)

    now = utc_now().isoformat()
    overrun = confirmed + uncertain > reserved
    conn.execute(
        sql["append_event"],
        (
            owner_id,
            key,
            "VERIFIED" if verifying else "SETTLED",
            reserved,
            confirmed,
            uncertain,
            prior_violation or overrun,
            now,
        ),
    )
    table, pk = (
        ("execution_attempts", "attempt_id")
        if isinstance(conn, sqlite3.Connection)
        else ("production_runs", "run_id")
    )
    release = 0 if verifying else reserved
    row = conn.execute(
        sql["update_balance"].format(table=table, pk=pk),
        (
            release,
            release,
            confirmed - old_confirmed,
            uncertain - old_uncertain,
            overrun,
            now if overrun else None,
            owner_id,
        ),
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown chunk owner: {owner_id}")
    return _overrun(confirmed + uncertain, reserved) if overrun else None


def _overrun(spent: int, reserved: int) -> CostBoundViolationError:
    return CostBoundViolationError(
        f"Chunk spend ${micros_to_usd(spent):.6f} exceeded worst-case reservation "
        f"${micros_to_usd(reserved):.6f}"
    )
