"""Cross-engine parity tests for canonical v1 input_revision & generated views (ADR-0008)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb

from semanticops.domain.hashing import (
    build_duckdb_current_results_view_sql,
    compute_input_revision,
    databricks_revision_sql,
    duckdb_revision_sql,
)
from semanticops.domain.models import (
    AuthorisationKind,
    DeletionSemantics,
    FieldSpec,
    PublicationRecord,
    TransformationContract,
    utc_now,
)
from semanticops.persistence import duckdb_dp


def test_python_and_duckdb_v1_revision_parity() -> None:
    fields = [
        FieldSpec(name="language", type="string"),
        FieldSpec(name="text", type="string"),
        FieldSpec(name="retries", type="int"),
        FieldSpec(name="vip", type="bool"),
        FieldSpec(name="created_at", type="timestamp"),
    ]
    test_vectors: list[dict[str, Any]] = [
        {
            "id": "czech_diacritics",
            "language": "cs",
            "text": "Příliš žluťoučký kůň úpěl ďábelské ódy! Zásilkovna & Česká pošta.",
            "retries": 0,
            "vip": True,
            "created_at": datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC),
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

    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE test_src (
            id VARCHAR,
            language VARCHAR,
            text VARCHAR,
            retries INTEGER,
            vip BOOLEAN,
            created_at TIMESTAMP WITH TIME ZONE
        )
        """
    )
    for row in test_vectors:
        conn.execute(
            "INSERT INTO test_src VALUES (?, ?, ?, ?, ?, ?)",
            [
                row["id"],
                row["language"],
                row["text"],
                row["retries"],
                row["vip"],
                row["created_at"],
            ],
        )

    sql_expr = duckdb_revision_sql(fields, table_alias="src")
    sql_rows = conn.execute(f"SELECT id, {sql_expr} AS rev FROM test_src src").fetchall()
    sql_map = {str(r[0]): str(r[1]) for r in sql_rows}

    for row in test_vectors:
        py_hash = compute_input_revision(row, fields)
        assert py_hash == sql_map[str(row["id"])], f"Hash mismatch for {row['id']}"
        assert len(py_hash) == 64


def test_timestamp_parity_with_non_utc_host_and_connect_dp(tmp_path: Path) -> None:
    fields = [FieldSpec(name="ts", type="timestamp")]
    dt_utc = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)
    dt_naive = datetime(2026, 12, 1, 9, 0, 0)
    expected = compute_input_revision({"ts": dt_utc}, fields)
    expected_null = compute_input_revision({"ts": None}, fields)
    sql_expr = duckdb_revision_sql(fields, table_alias="src")

    # Reader connection session timezone MUST NOT affect view revision hashes.
    for tz in ("UTC", "Europe/Prague", "America/Los_Angeles"):
        reader = duckdb.connect(":memory:")
        reader.execute(f"SET TimeZone = '{tz}'")
        reader.execute("CREATE TABLE t_tz (ts TIMESTAMPTZ)")
        reader.execute("INSERT INTO t_tz VALUES (?), (NULL)", [dt_utc])
        tz_hashes = [r[0] for r in reader.execute(f"SELECT {sql_expr} FROM t_tz src").fetchall()]
        assert tz_hashes == [expected, expected_null]

        reader.execute("CREATE TABLE t_naive (ts TIMESTAMP)")
        reader.execute("INSERT INTO t_naive VALUES (?), (NULL)", [dt_naive])
        naive_hashes = [
            r[0] for r in reader.execute(f"SELECT {sql_expr} FROM t_naive src").fetchall()
        ]
        assert naive_hashes == [expected, expected_null]
        reader.close()

    # Also verify connect_dp pins UTC cleanly.
    dp = duckdb_dp.connect_dp(tmp_path / "tz.duckdb")
    dp.execute("CREATE TABLE t_dp (ts TIMESTAMPTZ)")
    dp.execute("INSERT INTO t_dp VALUES (?)", [dt_utc])
    utc_hash = dp.execute(f"SELECT {sql_expr} FROM t_dp src").fetchone()
    assert utc_hash is not None and utc_hash[0] == expected
    dp.close()


def test_timestamp_microsecond_precision_dst_and_non_timestamp_stability() -> None:
    """Verify fractional microseconds, whole seconds, TZ normalization, DST, and unchanged v1."""
    # 1. Existing non-timestamp inputs retain byte-identical v1 SHA-256 digests.
    text_fields = [
        FieldSpec(name="language", type="string"),
        FieldSpec(name="text", type="string"),
    ]
    assert (
        compute_input_revision(
            {
                "language": "cs",
                "text": "Příliš žluťoučký kůň úpěl ďábelské ódy! Zásilkovna & Česká pošta.",
            },
            text_fields,
        )
        == "f5424678e4bbafaf1bc5838bf5bde847e38c49eae9a49a44f0df9afe0f70a6de"
    )

    ts_fields = [FieldSpec(name="ts", type="timestamp")]
    ts_a = datetime(2026, 12, 1, 10, 0, 0, 123456, tzinfo=UTC)
    ts_b = datetime(2026, 12, 1, 10, 0, 0, 654321, tzinfo=UTC)
    assert compute_input_revision({"ts": ts_a}, ts_fields) != compute_input_revision(
        {"ts": ts_b}, ts_fields
    )

    # Timezone normalization: same instant with +02:00 / Europe/Prague == UTC instant.
    plus2 = timezone(timedelta(hours=2))
    ts_plus2 = datetime(2026, 7, 1, 12, 0, 0, 42000, tzinfo=plus2)
    ts_utc_eq = datetime(2026, 7, 1, 10, 0, 0, 42000, tzinfo=UTC)
    assert compute_input_revision({"ts": ts_plus2}, ts_fields) == compute_input_revision(
        {"ts": ts_utc_eq}, ts_fields
    )

    # Whole-second timestamps normalize consistently with .000000Z.
    ts_whole = datetime(2026, 12, 1, 10, 0, 0, 0, tzinfo=UTC)
    # DST spring-forward (2026-03-29 Europe/Prague skips 02:00->03:00 CET->CEST)
    prague = ZoneInfo("Europe/Prague")
    dst_before = datetime(2026, 3, 29, 1, 30, 0, 1, tzinfo=prague)  # 00:30:00.000001Z
    dst_after = datetime(2026, 3, 29, 3, 30, 0, 999999, tzinfo=prague)  # 01:30:00.999999Z
    # DST fall-back (2026-10-25 02:30 occurs twice in Europe/Prague)
    fall_first = datetime(2026, 10, 25, 2, 30, 0, 500000, tzinfo=prague, fold=0)  # 00:30Z
    fall_second = datetime(2026, 10, 25, 2, 30, 0, 500000, tzinfo=prague, fold=1)  # 01:30Z
    assert compute_input_revision({"ts": fall_first}, ts_fields) != compute_input_revision(
        {"ts": fall_second}, ts_fields
    )

    sql_expr = duckdb_revision_sql(ts_fields, table_alias="src")
    vectors = [
        ("micro_a", ts_a),
        ("micro_b", ts_b),
        ("whole", ts_whole),
        ("plus2", ts_plus2),
        ("dst_before", dst_before),
        ("dst_after", dst_after),
        ("fall_0", fall_first),
        ("fall_1", fall_second),
        ("null_ts", None),
    ]
    for tz in ("UTC", "Europe/Prague"):
        con = duckdb.connect(":memory:")
        con.execute(f"SET TimeZone = '{tz}'")
        con.execute("CREATE TABLE vec_tz (id VARCHAR, ts TIMESTAMPTZ)")
        for vid, val in vectors:
            con.execute("INSERT INTO vec_tz VALUES (?, ?)", [vid, val])
        got = {
            str(r[0]): str(r[1])
            for r in con.execute(f"SELECT id, {sql_expr} FROM vec_tz src").fetchall()
        }
        assert len({got["micro_a"], got["micro_b"], got["whole"]}) == 3
        for vid, val in vectors:
            assert got[vid] == compute_input_revision({"ts": val}, ts_fields), (tz, vid)
        con.close()


def test_generated_view_deletion_modes_and_failed_status(tmp_path: Path) -> None:
    dp = duckdb_dp.connect_dp(tmp_path / "dp.duckdb")
    duckdb_dp.init_dp_schema(dp)
    dp.execute(
        """
        CREATE TABLE soft_src (
            conversation_id VARCHAR PRIMARY KEY,
            language VARCHAR,
            text VARCHAR,
            is_deleted BOOLEAN DEFAULT FALSE
        )
        """
    )
    dp.execute(
        "INSERT INTO soft_src VALUES "
        "('c1', 'cs', 'Dobrý den', FALSE), "
        "('c2', 'en', 'Bad payload', FALSE), "
        "('c3', 'en', 'Deleted row', TRUE)"
    )
    contract = TransformationContract.from_yaml(
        Path(__file__).resolve().parents[2] / "contracts" / "customer_sentiment.yaml"
    ).model_copy(
        update={
            "source_table": "soft_src",
            "deletion_semantics": DeletionSemantics(
                mode="soft_delete", column="is_deleted", active_when="is_false"
            ),
            "max_result_retries": 3,
        }
    )
    dp.execute(build_duckdb_current_results_view_sql(contract))

    pub = PublicationRecord(
        publication_id="pub_test_1",
        transformation_id=contract.transformation_id,
        generation=1,
        previous_generation=0,
        release_id="rel_1",
        manifest_json="{}",
        authorisation_id="auth_1",
        authorisation_kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
        source_snapshot_ref="source_version:1",
        published_by="carol",
        published_at=utc_now(),
    )
    duckdb_dp.commit_publication(dp, pub)

    # Mark c2 as permanently failed after 3 retries (1 row in result_failures).
    c2_rev = compute_input_revision(
        {"language": "en", "text": "Bad payload"}, contract.input_fields
    )
    for _ in range(3):
        dp.execute(
            """
            INSERT INTO result_failures VALUES (
                'customer_sentiment', 'c2', ?, 'rel_1', 1,
                'SCHEMA_VIOLATION', '2026-12-12T00:00:00Z'
            )
            ON CONFLICT (transformation_id, input_record_id, input_revision, release_id)
            DO UPDATE SET retry_count = result_failures.retry_count + 1
            """,
            [c2_rev],
        )

    rows = dp.execute(
        "SELECT input_record_id, result_status, failure_error_code "
        "FROM v_customer_sentiment_current_results ORDER BY input_record_id"
    ).fetchall()
    assert rows == [
        ("c1", "PENDING", None),
        ("c2", "FAILED", "SCHEMA_VIOLATION"),
    ]
    dp.close()


def test_databricks_revision_sql_generation() -> None:
    fields = [
        FieldSpec(name="language", type="string"),
        FieldSpec(name="retries", type="int"),
        FieldSpec(name="vip", type="bool"),
        FieldSpec(name="created_at", type="timestamp"),
    ]
    expr = databricks_revision_sql(fields, table_alias="s")
    assert expr.startswith("sha2(concat('v1|', ")
    assert expr.endswith("), 256)")
    assert "octet_length(CAST(s.language AS STRING))" in expr
    assert "octet_length(CAST(s.retries AS STRING))" in expr
    assert "CASE WHEN s.vip THEN 'true' ELSE 'false' END" in expr
    assert "convert_timezone('UTC', s.created_at)" in expr
    assert "typeof(s.created_at) = 'timestamp_ntz'" in expr
    assert "yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'" in expr
