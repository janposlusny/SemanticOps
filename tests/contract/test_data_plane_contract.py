"""Shared behavioural contract tests for data-plane persistence (ADR-0001, ADR-0006).

Future Phase 2 Databricks Delta adapters must satisfy this exact contract suite
in addition to workspace Spark OCC / Serializable integration tests.
"""

from __future__ import annotations

import json
from decimal import Decimal
from functools import partial
from pathlib import Path

import duckdb
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from semanticops.cli import DEMO_DATA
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
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil, usd_to_micros_floor
from semanticops.persistence import duckdb_dp
from semanticops.persistence.duckdb_dp import PublicationConflictError


@settings(max_examples=15, deadline=None)
@given(labels=st.lists(st.sampled_from(list(SentimentLabel)), min_size=2, max_size=6))
def test_dp_contract_first_valid_write_wins_and_single_row_failures(
    labels: list[SentimentLabel],
) -> None:
    with duckdb.connect() as dp:
        duckdb_dp.init_dp_schema(dp)
        duckdb_dp.seed_source_conversations(
            dp,
            [
                {
                    "conversation_id": id_,
                    "text": "test",
                    "language": "en",
                    "updated_at": "2026-01-01",
                }
                for id_ in ("c1", "c2")
            ],
        )
        for i, label in enumerate(labels):
            output = SentimentOutput(sentiment=label, explanation=f"write {i}")
            summary = duckdb_dp.write_results_batch(
                dp,
                transformation_id="customer_sentiment",
                source_table="customer_conversations",
                source_record_id="conversation_id",
                deletion_semantics=DeletionSemantics(),
                release_id="rel_1",
                execution_attempt_id=f"att_{i}",
                outcomes=[
                    InferenceOutcome(input_record_id="c1", input_revision="rev1", output=output),
                    InferenceOutcome(
                        input_record_id="c2", input_revision="rev2", error_code="SCHEMA_VIOLATION"
                    ),
                ],
            )
            assert summary.valid_inserted == int(i == 0)
            assert summary.valid_skipped_existing == int(i > 0)
            assert summary.failures_recorded == 1
        first = SentimentOutput(sentiment=labels[0], explanation="write 0")
        assert dp.execute("SELECT result_json, execution_attempt_id FROM results").fetchall() == [
            (first.model_dump_json(), "att_0")
        ]
        assert dp.execute("SELECT retry_count FROM result_failures").fetchall() == [(len(labels),)]


@given(usd=st.one_of(st.decimals(0, 1000, places=9), st.floats(0, 1000)))
@example(usd=0.1 + 0.2)
@example(usd=Decimal("0.1") + Decimal("0.2"))
def test_money_rounding(usd: Decimal | float) -> None:
    floor, ceil = usd_to_micros_floor(usd), usd_to_micros_ceil(usd)
    micros = Decimal(str(usd)) * 1_000_000
    assert floor <= micros < floor + 1
    assert ceil - 1 < micros <= ceil
    assert micros_to_usd(ceil) == ceil / 1_000_000


@settings(max_examples=15, deadline=None)
@given(cap=st.integers(1, 100), amounts=st.lists(st.integers(1, 50), min_size=1, max_size=10))
def test_production_reservations_fit(cap: int, amounts: list[int]) -> None:
    with duckdb.connect() as dp:
        duckdb_dp.init_dp_schema(dp)
        duckdb_dp.create_production_run(
            dp, run_id="run", transformation_id="t", release_id="r", spend_date="day"
        )
        used = 0
        for amount in amounts:
            accepted = duckdb_dp.reserve_production_chunk_budget(
                dp,
                run_id="run",
                transformation_id="t",
                spend_date="day",
                chunk_reserve_usd=amount / 1e6,
                max_cost_per_run=cap / 1e6,
                max_daily_cost=cap / 1e6,
            )
            assert accepted == (used + amount <= cap)
            if accepted:
                used += amount
            assert (
                duckdb_dp.get_daily_production_spend_dp(dp, "t", "day") == used / 1e6 <= cap / 1e6
            )


def test_dp_contract_conditional_publication_and_idempotency(tmp_path: Path) -> None:
    contract = TransformationContract.from_yaml(DEMO_DATA / "customer_sentiment.yaml")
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
    run_info = duckdb_dp.get_production_run(dp, "prod_overrun")
    assert run_info["recorded_spend_usd"] == pytest.approx(0.05)
    assert run_info["reserved_budget_usd"] == pytest.approx(0.0)
    assert run_info["status"] == "FAILED"
    dp.close()


def test_dp_contract_soft_deleted_rows_are_never_written(tmp_path: Path) -> None:
    dp = duckdb_dp.connect_dp(tmp_path / "soft.duckdb")
    duckdb_dp.init_dp_schema(dp)
    dp.execute("""
        CREATE TABLE soft_src (
            conversation_id VARCHAR, language VARCHAR, text VARCHAR, is_deleted BOOLEAN
        )
    """)
    dp.execute("INSERT INTO soft_src VALUES ('c1', 'en', 'Great!', TRUE)")
    summary = duckdb_dp.write_results_batch(
        dp,
        transformation_id="t1",
        source_table="soft_src",
        source_record_id="conversation_id",
        deletion_semantics=DeletionSemantics(
            mode="soft_delete", column="is_deleted", active_when="is_false"
        ),
        release_id="rel_1",
        outcomes=[InferenceOutcome(input_record_id="c1", input_revision="rev1", output=None)],
        execution_attempt_id="att_1",
    )
    assert (summary.skipped_erased, summary.valid_inserted) == (1, 0)
    dp.close()


def test_dp_contract_mixed_chunk_writes_each_outcome_to_its_own_record() -> None:
    with duckdb.connect() as dp:
        duckdb_dp.init_dp_schema(dp)
        duckdb_dp.seed_source_conversations(
            dp,
            [
                {"conversation_id": f"c{i}", "text": "t", "language": "en", "updated_at": "x"}
                for i in range(1, 6)
            ],
        )
        duckdb_dp.erase_source_conversation(dp, conversation_id="c3")
        write = partial(
            duckdb_dp.write_results_batch,
            dp,
            transformation_id="t1",
            source_table="customer_conversations",
            source_record_id="conversation_id",
            deletion_semantics=DeletionSemantics(),
            release_id="rel_1",
            execution_attempt_id="att_1",
        )

        def valid(record: str, label: SentimentLabel) -> InferenceOutcome:
            output = SentimentOutput(sentiment=label, explanation=record)
            return InferenceOutcome(
                input_record_id=record, input_revision=f"r{record}", output=output
            )

        write(outcomes=[valid("c4", SentimentLabel.NEGATIVE)])
        summary = write(
            outcomes=[
                InferenceOutcome(input_record_id="c1", input_revision="rc1", error_code="E"),
                InferenceOutcome(input_record_id="c3", input_revision="rc3"),
                valid("c2", SentimentLabel.POSITIVE),
                valid("c4", SentimentLabel.POSITIVE),
                valid("c5", SentimentLabel.NEUTRAL),
                valid("c5", SentimentLabel.NEGATIVE),
            ]
        )
        assert (
            summary.valid_inserted,
            summary.valid_skipped_existing,
            summary.skipped_erased,
            summary.failures_recorded,
        ) == (2, 2, 1, 1)
        rows = dp.execute(
            "SELECT input_record_id, input_revision, result_json FROM results ORDER BY 1"
        ).fetchall()
        assert [(r, rev, json.loads(out)["sentiment"]) for r, rev, out in rows] == [
            ("c2", "rc2", "positive"),
            ("c4", "rc4", "negative"),
            ("c5", "rc5", "neutral"),
        ]
        failures = dp.execute("SELECT input_record_id, last_error_code FROM result_failures")
        assert failures.fetchall() == [("c1", "E")]
