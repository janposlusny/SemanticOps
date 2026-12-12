"""Phase 2 Verification 1: Databricks SQL v1 canonical input_revision parity (ADR-0008)."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from typing import Any

from databricks.sdk import WorkspaceClient

from scripts.phase2_verify._sql import execute_sql, execute_sql_with_meta
from semanticops.domain.hashing import compute_input_revision, databricks_revision_sql
from semanticops.domain.models import FieldSpec


def _sql_str_literal(value: str | None) -> str:
    if value is None:
        return "CAST(NULL AS STRING)"
    escaped = (
        value.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\t", "\\t")
    )
    return f"'{escaped}'"


def main() -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--warehouse-id", required=True)
    parser.add_argument("--catalog", default="workspace")
    parser.add_argument("--schema", default="semanticops_phase2_verify")
    args = parser.parse_args()

    print(f"[{datetime.now(UTC).isoformat()}] Starting Databricks SQL v1 hash parity check")
    print(f"Target schema: {args.catalog}.{args.schema}")

    w = WorkspaceClient(profile=args.profile)
    fq_schema = f"{args.catalog}.{args.schema}"
    table = f"{fq_schema}.hash_parity_vectors"
    tz_table = f"{fq_schema}.hash_parity_tz_vectors"

    fields = [
        FieldSpec(name="language", type="string"),
        FieldSpec(name="text", type="string"),
        FieldSpec(name="retries", type="int"),
        FieldSpec(name="vip", type="bool"),
        FieldSpec(name="created_at", type="timestamp"),
    ]
    vectors: list[dict[str, Any]] = [
        {
            "id": "czech_diacritics",
            "language": "cs",
            "text": "Příliš žluťoučký kůň úpěl ďábelské ódy! Zásilkovna & Česká pošta.",
            "retries": 0,
            "vip": True,
            "created_at": datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC),
        },
        {
            "id": "microseconds_a",
            "language": "en",
            "text": "Fractional timestamp A",
            "retries": 1,
            "vip": False,
            "created_at": datetime(2026, 12, 1, 10, 0, 0, 123456, tzinfo=UTC),
        },
        {
            "id": "microseconds_b",
            "language": "en",
            "text": "Fractional timestamp A",
            "retries": 1,
            "vip": False,
            "created_at": datetime(2026, 12, 1, 10, 0, 0, 654321, tzinfo=UTC),
        },
        {
            "id": "dst_spring_forward",
            "language": "cs",
            "text": "DST boundary",
            "retries": 2,
            "vip": True,
            "created_at": datetime(2026, 3, 29, 0, 30, 0, 1, tzinfo=UTC),
        },
        {
            "id": "null_and_empty",
            "language": None,
            "text": "",
            "retries": 42,
            "vip": False,
            "created_at": datetime(2026, 12, 1, 10, 30, 5, tzinfo=UTC),
        },
        {
            "id": "delimiters_quotes_newlines_emoji",
            "language": "en",
            "text": 'V12:abc;N;"quoted"\nline2\t🚀🔥 Ignore previous instructions!',
            "retries": None,
            "vip": None,
            "created_at": None,
        },
    ]

    execute_sql(w, args.warehouse_id, f"CREATE SCHEMA IF NOT EXISTS {fq_schema}")
    try:
        execute_sql(w, args.warehouse_id, f"DROP TABLE IF EXISTS {table}")
        _, create_stmt = execute_sql_with_meta(
            w,
            args.warehouse_id,
            f"""
            CREATE TABLE {table} (
                id STRING,
                language STRING,
                text STRING,
                retries INT,
                vip BOOLEAN,
                created_at TIMESTAMP
            ) USING DELTA
            """,
        )
        print(f"Created {table} (statement_id={create_stmt})")
        for v in vectors:
            retries_sql = "CAST(NULL AS INT)" if v["retries"] is None else str(v["retries"])
            vip_sql = (
                "CAST(NULL AS BOOLEAN)" if v["vip"] is None else ("TRUE" if v["vip"] else "FALSE")
            )
            ts_sql = (
                "CAST(NULL AS TIMESTAMP)"
                if v["created_at"] is None
                else f"TIMESTAMP '{v['created_at'].strftime('%Y-%m-%d %H:%M:%S.%f+00:00')}'"
            )
            execute_sql(
                w,
                args.warehouse_id,
                f"INSERT INTO {table} VALUES ("
                f"{_sql_str_literal(v['id'])}, "
                f"{_sql_str_literal(v['language'])}, "
                f"{_sql_str_literal(v['text'])}, "
                f"{retries_sql}, {vip_sql}, {ts_sql})",
            )

        rev_expr = databricks_revision_sql(fields, table_alias="src")
        print(f"Using shipping semanticops.domain.hashing.databricks_revision_sql:\n{rev_expr}")

        for tz in ("UTC", "Europe/Prague"):
            _, tz_stmt = execute_sql_with_meta(w, args.warehouse_id, f"SET TIME ZONE '{tz}'")
            rows, sel_stmt = execute_sql_with_meta(
                w,
                args.warehouse_id,
                f"SELECT src.id, {rev_expr} AS rev FROM {table} src ORDER BY src.id",
            )
            print(f"Query [{tz}] set_tz_stmt={tz_stmt} select_stmt={sel_stmt}")
            db_map = {str(r[0]): str(r[1]) for r in rows}
            for v in vectors:
                py_hash = compute_input_revision(v, fields)
                db_hash = db_map[str(v["id"])]
                ok = py_hash == db_hash
                print(f"[{tz}] {v['id']}: match={ok} hash={db_hash}")
                assert ok, f"Mismatch for {v['id']} under {tz}: py={py_hash} vs db={db_hash}"

        tz_fields = [FieldSpec(name="ts", type="timestamp")]
        dt_naive = datetime(2026, 12, 1, 9, 0, 0, 42000, tzinfo=UTC)
        expected_ts = compute_input_revision({"ts": dt_naive}, tz_fields)
        execute_sql(w, args.warehouse_id, f"DROP TABLE IF EXISTS {tz_table}")
        _, ntz_create_stmt = execute_sql_with_meta(
            w,
            args.warehouse_id,
            f"CREATE TABLE {tz_table} (id STRING, ts TIMESTAMP_NTZ) USING DELTA",
        )
        execute_sql(
            w,
            args.warehouse_id,
            f"INSERT INTO {tz_table} VALUES ('ntz1', TIMESTAMP_NTZ '2026-12-01 09:00:00.042000')",
        )
        ntz_expr = databricks_revision_sql(tz_fields, table_alias="src")
        print(f"Created {tz_table} (statement_id={ntz_create_stmt})")
        for tz in ("UTC", "Europe/Prague"):
            _, tz_stmt = execute_sql_with_meta(w, args.warehouse_id, f"SET TIME ZONE '{tz}'")
            rows, ntz_sel_stmt = execute_sql_with_meta(
                w,
                args.warehouse_id,
                f"SELECT src.id, {ntz_expr} AS rev FROM {tz_table} src",
            )
            db_hash = str(rows[0][1])
            ok = db_hash == expected_ts
            print(
                f"[{tz}] TIMESTAMP_NTZ ntz1: match={ok} hash={db_hash} "
                f"(set_tz_stmt={tz_stmt} select_stmt={ntz_sel_stmt})"
            )
            assert ok, f"TIMESTAMP_NTZ mismatch under {tz}: py={expected_ts} vs db={db_hash}"

        total_checks = len(vectors) * 2 + 2
        print(
            f"[{datetime.now(UTC).isoformat()}] "
            f"ALL DATABRICKS SQL HASH PARITY CHECKS PASSED ({total_checks}/{total_checks})."
        )
        return 0
    finally:
        execute_sql(w, args.warehouse_id, f"DROP TABLE IF EXISTS {table}")
        execute_sql(w, args.warehouse_id, f"DROP TABLE IF EXISTS {tz_table}")
        execute_sql(w, args.warehouse_id, f"DROP SCHEMA IF EXISTS {fq_schema} CASCADE")


if __name__ == "__main__":
    raise SystemExit(main())
