"""Shared Databricks SQL Statement Execution helper for Phase 2 verification."""

from __future__ import annotations

import time
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import Disposition, Format, StatementState


def execute_sql_with_meta(
    w: WorkspaceClient,
    warehouse_id: str,
    sql: str,
    *,
    timeout_s: int = 180,
) -> tuple[list[list[Any]], str]:
    """Execute SQL statement on Databricks SQL warehouse and return (rows, statement_id)."""
    resp = w.statement_execution.execute_statement(
        warehouse_id=warehouse_id,
        statement=sql,
        wait_timeout="50s",
        disposition=Disposition.INLINE,
        format=Format.JSON_ARRAY,
    )
    stmt_id = resp.statement_id or "unknown"
    deadline = time.monotonic() + timeout_s
    while resp.status and resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Statement {stmt_id} timed out after {timeout_s}s")
        time.sleep(2.0)
        resp = w.statement_execution.get_statement(stmt_id)

    state = resp.status.state if resp.status else None
    if state != StatementState.SUCCEEDED:
        err = resp.status.error.message if resp.status and resp.status.error else "Unknown error"
        raise RuntimeError(f"SQL failed ({state}, statement_id={stmt_id}): {err}\nSQL:\n{sql}")

    rows = (
        [list(row) for row in resp.result.data_array]
        if resp.result and resp.result.data_array
        else []
    )
    return rows, stmt_id


def execute_sql(
    w: WorkspaceClient,
    warehouse_id: str,
    sql: str,
    *,
    timeout_s: int = 180,
) -> list[list[Any]]:
    """Execute SQL statement on Databricks SQL warehouse and wait for completion."""
    rows, _ = execute_sql_with_meta(w, warehouse_id, sql, timeout_s=timeout_s)
    return rows
