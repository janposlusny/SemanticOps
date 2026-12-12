"""Executable invariants across the local control and data planes."""

from __future__ import annotations

import sqlite3

import duckdb

from semanticops.domain.hashing import current_results_view_name
from semanticops.domain.models import TransformationContract
from semanticops.domain.money import usd_to_micros_floor
from semanticops.sql import duckdb as dp_sql
from semanticops.sql import sqlite


def assert_invariants(
    cp_conn: sqlite3.Connection,
    dp_conn: duckdb.DuckDBPyConnection,
    contract: TransformationContract,
) -> None:
    """Return only counterexamples from each store. Cross the boundary with IDs and metadata."""
    tid = contract.transformation_id
    bad_history = dp_conn.execute(dp_sql["invalid_history"], [tid]).fetchone()
    assert not bad_history, f"Invariant 3 violated: invalid publication history {bad_history}"

    history = dp_conn.execute(dp_sql["publication_metadata"], [tid]).fetchone()
    if history and history[0]:
        bad_approval = cp_conn.execute(
            sqlite["invalid_approval"], (history[0], contract.approval_policy.forbid_self_approval)
        ).fetchone()
        assert not bad_approval, f"Invariants 4/6/7 violated: invalid approval {bad_approval}"

        attempts = cp_conn.execute(sqlite["attempt_ids"], (tid,))
        bad_result = dp_conn.execute(
            dp_sql["invalid_read_model"].format(view_name=current_results_view_name(tid)),
            [tid, [row[0] for row in attempts], tid],
        ).fetchone()
        assert not bad_result, f"Invariants 1/2/9 violated: invalid published row {bad_result}"

    duplicate = dp_conn.execute(dp_sql["invalid_result"]).fetchone()
    assert not duplicate, f"Invariant 5 violated: duplicate or invalid result {duplicate}"

    # Floor each individual grant with the same decimal conversion used at reservation time.
    cp_conn.create_function("usd_to_micros_floor", 1, usd_to_micros_floor, deterministic=True)
    over_budget = cp_conn.execute(sqlite["over_budget"], (tid,)).fetchone()
    assert not over_budget, f"Invariant 8 violated: plan budget or overrun halt {over_budget}"

    over_daily = dp_conn.execute(
        dp_sql["over_daily"],
        [tid, usd_to_micros_floor(contract.production_execution_policy.max_daily_cost)],
    ).fetchone()
    assert not over_daily, f"Invariant 8 violated: daily budget or overrun halt {over_daily}"
