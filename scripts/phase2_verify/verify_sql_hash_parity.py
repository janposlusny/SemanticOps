"""Read-only Databricks SQL v1 revision parity check (ADR-0008).

uv run --with databricks-sql-connector==4.11.0 python -m \\
    scripts.phase2_verify.verify_sql_hash_parity \\
    --profile <profile> --warehouse-id <warehouse-id>
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from databricks import sql
from databricks.sdk import WorkspaceClient

from semanticops.domain.hashing import compute_input_revision, databricks_revision_sql
from semanticops.domain.models import FieldSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--warehouse-id", required=True)
    args = parser.parse_args()
    client = WorkspaceClient(profile=args.profile)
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

    ntz_fields = [FieldSpec(name="ts", type="timestamp")]
    ntz = datetime(2026, 12, 1, 9, 0, 0, 42000)
    expected_ntz = compute_input_revision({"ts": ntz}, ntz_fields)
    query = (
        Path(__file__)
        .with_name("hash_vectors.sql")
        .read_text()
        .format(
            revision=databricks_revision_sql(fields),
            ntz_revision=databricks_revision_sql(ntz_fields),
        )
    )
    payload = json.dumps(vectors, default=datetime.isoformat, ensure_ascii=False)
    expected = {v["id"]: compute_input_revision(v, fields) for v in vectors}
    print(f"{datetime.now(UTC).isoformat()} Databricks SQL revision parity")
    with (
        sql.connect(
            server_hostname=urlparse(client.config.host).hostname,
            http_path=f"/sql/1.0/warehouses/{args.warehouse_id}",
            credentials_provider=lambda: client.config.authenticate,
        ) as conn,
        conn.cursor() as cursor,
    ):
        for zone in ("UTC", "Europe/Prague"):
            cursor.execute(f"SET TIME ZONE '{zone}'")
            cursor.execute(query, [payload])
            rows = cursor.fetchall()
            print(f"Requested {zone} (statement_id={cursor.query_id})")
            if len(rows) != len(expected) or {row[1] for row in rows} != expected.keys():
                raise ValueError("Missing or duplicate hash vectors")
            for actual_zone, key, revision, ntz_revision in rows:
                print(f"[{actual_zone}] {key} hash={revision}")
                if actual_zone != zone or revision != expected[key] or ntz_revision != expected_ntz:
                    raise ValueError(f"Parity failure for {key} in {zone}")
            print(f"[{zone}] TIMESTAMP_NTZ hash={expected_ntz}")
    print(f"All {2 * (len(expected) + 1)} checks passed.")


if __name__ == "__main__":
    main()
