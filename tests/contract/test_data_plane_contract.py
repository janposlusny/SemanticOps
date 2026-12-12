"""Shared behavioural contract tests for data-plane persistence (ADR-0001, ADR-0006).

Future Phase 2 Databricks Delta adapters must satisfy this exact contract suite
in addition to workspace Spark OCC / Serializable integration tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from semanticops.domain.models import (
    AuthorisationKind,
    DeletionSemantics,
    InferenceOutcome,
    PublicationRecord,
    SentimentLabel,
    SentimentOutput,
    TransformationContract,
    utc_now,
)
from semanticops.persistence import duckdb_dp
from semanticops.persistence.duckdb_dp import PublicationConflictError


def test_dp_contract_first_valid_write_wins_and_single_row_failures(tmp_path: Path) -> None:
    dp = duckdb_dp.connect_dp(tmp_path / "dp.duckdb")
    duckdb_dp.init_dp_schema(dp)
    duckdb_dp.seed_source_conversations(
        dp,
        [
            {
                "conversation_id": "c1",
                "language": "cs",
                "text": "Skvělé!",
                "updated_at": "2026-12-01T00:00:00Z",
            },
            {
                "conversation_id": "c2",
                "language": "en",
                "text": "__INVALID_JSON__",
                "updated_at": "2026-12-01T00:00:00Z",
            },
        ],
    )
    ds = DeletionSemantics(mode="hard_delete")
    first = SentimentOutput(sentiment=SentimentLabel.POSITIVE, explanation="first wins")
    second = SentimentOutput(sentiment=SentimentLabel.NEGATIVE, explanation="must not overwrite")

    s1 = duckdb_dp.write_results_batch(
        dp,
        transformation_id="customer_sentiment",
        source_table="customer_conversations",
        source_record_id="conversation_id",
        deletion_semantics=ds,
        release_id="rel_1",
        outcomes=[
            InferenceOutcome(input_record_id="c1", input_revision="rev1", output=first),
            InferenceOutcome(
                input_record_id="c2",
                input_revision="rev2",
                output=None,
                error_code="SCHEMA_VIOLATION",
            ),
        ],
        execution_attempt_id="att_1",
    )
    assert s1.valid_inserted == 1
    assert s1.failures_recorded == 1

    # Retry writes: c1 must NOT be overwritten; c2 failure must increment retry_count on 1 row.
    s2 = duckdb_dp.write_results_batch(
        dp,
        transformation_id="customer_sentiment",
        source_table="customer_conversations",
        source_record_id="conversation_id",
        deletion_semantics=ds,
        release_id="rel_1",
        outcomes=[
            InferenceOutcome(input_record_id="c1", input_revision="rev1", output=second),
            InferenceOutcome(
                input_record_id="c2",
                input_revision="rev2",
                output=None,
                error_code="SCHEMA_VIOLATION",
            ),
        ],
        execution_attempt_id="att_2",
    )
    assert s2.valid_inserted == 0
    assert s2.valid_skipped_existing == 1

    r_row = dp.execute(
        "SELECT result_json, execution_attempt_id FROM results WHERE input_record_id = 'c1'"
    ).fetchone()
    assert r_row is not None
    assert "first wins" in r_row[0]
    assert r_row[1] == "att_1"

    f_rows = dp.execute(
        "SELECT retry_count FROM result_failures WHERE input_record_id = 'c2'"
    ).fetchall()
    assert f_rows == [(2,)]
    dp.close()


def test_dp_contract_conditional_publication_and_idempotency(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    contract = TransformationContract.from_yaml(root / "contracts" / "customer_sentiment.yaml")
    dp = duckdb_dp.connect_dp(tmp_path / "dp.duckdb")
    duckdb_dp.init_dp_schema(dp)
    duckdb_dp.ensure_current_results_view(dp, contract)

    pub1 = PublicationRecord(
        publication_id="pub_dp_1",
        transformation_id=contract.transformation_id,
        generation=1,
        previous_generation=0,
        release_id="rel_1",
        manifest_json="{}",
        authorisation_id="auth_1",
        authorisation_kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
        source_snapshot_ref="source_version:1",
        published_by="user_carol",
        published_at=utc_now(),
    )
    duckdb_dp.commit_publication(dp, pub1)

    # Idempotent replay of exact same publication_id succeeds without inserting a second row.
    replayed = duckdb_dp.commit_publication(dp, pub1)
    assert replayed.generation == 1

    # Concurrent stale publication with previous_generation=0 must fail.
    stale = pub1.model_copy(update={"publication_id": "pub_dp_stale"})
    with pytest.raises(PublicationConflictError):
        duckdb_dp.commit_publication(dp, stale)

    # Lookup by publication_id works even after generation 2 is published.
    pub2 = pub1.model_copy(
        update={
            "publication_id": "pub_dp_2",
            "generation": 2,
            "previous_generation": 1,
            "release_id": "rel_2",
        }
    )
    duckdb_dp.commit_publication(dp, pub2)
    found1 = duckdb_dp.lookup_publication_by_id(dp, "pub_dp_1")
    assert found1 is not None and found1.generation == 1
    dp.close()


def test_dp_contract_production_overrun_records_actual_spend(tmp_path: Path) -> None:
    dp = duckdb_dp.connect_dp(tmp_path / "dp.duckdb")
    duckdb_dp.init_dp_schema(dp)
    duckdb_dp.create_production_run(
        dp,
        run_id="prod_overrun",
        transformation_id="customer_sentiment",
        release_id="rel_1",
        spend_date="2026-12-12",
    )
    assert duckdb_dp.reserve_production_chunk_budget(
        dp,
        run_id="prod_overrun",
        transformation_id="customer_sentiment",
        spend_date="2026-12-12",
        chunk_reserve_usd=0.01,
        max_cost_per_run=1.0,
        max_daily_cost=1.0,
    )
    with pytest.raises(ValueError, match="exceeded worst-case reservation"):
        duckdb_dp.settle_production_chunk_budget(
            dp,
            run_id="prod_overrun",
            released_reserve_usd=0.01,
            actual_chunk_spend_usd=0.05,
        )
    duckdb_dp.finish_production_run(dp, run_id="prod_overrun", status="FAILED")
    row = dp.execute(
        "SELECT recorded_spend_usd, reserved_budget_usd, status FROM production_runs "
        "WHERE run_id = 'prod_overrun'"
    ).fetchone()
    assert row is not None
    assert float(row[0]) == pytest.approx(0.05)
    assert float(row[1]) == pytest.approx(0.0)
    assert row[2] == "FAILED"
    dp.close()
