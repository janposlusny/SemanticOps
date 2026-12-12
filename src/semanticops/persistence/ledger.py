"""Append-only chunk accounting. Callers own the transaction, including balance updates."""

from __future__ import annotations

import sqlite3
import uuid

import duckdb

from semanticops.domain.models import CostBoundViolationError, utc_now
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil

Connection = sqlite3.Connection | duckdb.DuckDBPyConnection


def init_ledger(conn: Connection) -> None:
    local = isinstance(conn, sqlite3.Connection)
    reference = "REFERENCES execution_attempts(attempt_id)" if local else ""
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS chunk_events (
            owner_id TEXT NOT NULL {reference},
            settlement_key TEXT NOT NULL,
            event_type TEXT NOT NULL CHECK (event_type IN ('SETTLED', 'VERIFIED')),
            released_reserve_micros BIGINT NOT NULL CHECK (released_reserve_micros >= 0),
            confirmed_spend_micros BIGINT NOT NULL CHECK (confirmed_spend_micros >= 0),
            uncertain_spend_micros BIGINT NOT NULL CHECK (uncertain_spend_micros >= 0),
            cost_bound_violated BOOLEAN NOT NULL,
            settled_at TEXT NOT NULL,
            PRIMARY KEY (owner_id, settlement_key, event_type)
        )
    """)
    # Old rows already contributed to balances. Import only the last known event.
    if local:
        legacy, owner = "attempt_chunk_settlements", "attempt_id"
        tables = "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?"
    else:
        legacy, owner = "production_chunk_settlements", "run_id"
        tables = "SELECT table_name FROM information_schema.tables WHERE table_name = ?"
    if conn.execute(tables, (legacy,)).fetchone():
        conn.execute(f"""
            INSERT INTO chunk_events
            SELECT {owner}, settlement_key, CASE WHEN reconciled THEN 'VERIFIED' ELSE 'SETTLED' END,
                   released_reserve_micros, confirmed_spend_micros, uncertain_spend_micros,
                   cost_bound_violated, settled_at FROM {legacy}
        """)
        conn.execute(f"DROP TABLE {legacy}")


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
    previous = conn.execute(
        """
        SELECT event_type, released_reserve_micros, confirmed_spend_micros,
               uncertain_spend_micros, cost_bound_violated
        FROM chunk_events WHERE owner_id = ? AND settlement_key = ?
        ORDER BY event_type = 'VERIFIED' DESC LIMIT 1
        """,
        (owner_id, key),
    ).fetchone()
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
        "INSERT INTO chunk_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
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
        f"""
        UPDATE {table}
        SET reserved_budget_micros = CASE WHEN reserved_budget_micros > ?
                THEN reserved_budget_micros - ? ELSE 0 END,
            confirmed_spend_micros = confirmed_spend_micros + ?,
            uncertain_spend_micros = uncertain_spend_micros + ?,
            cost_bound_violated = cost_bound_violated OR ?,
            cost_bound_violated_at = COALESCE(?, cost_bound_violated_at)
        WHERE {pk} = ? RETURNING {pk}
        """,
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
