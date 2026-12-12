"""Milestone B targeted tests: authZ, concurrency, faults, mutations, budgets, rollback."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import DEFAULT, Mock, patch

import pytest

from semanticops.cli import INITIAL_PROMPT, UPDATED_PROMPT, run_milestone_b_failures_demo
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    AcceptanceRateLimit,
    AttemptState,
    AuthorizationError,
    DeletionSemantics,
    ExecutionIntent,
    FieldSpec,
    InferenceConfig,
    InferenceOutcome,
    ProductionExecutionPolicy,
    SentimentLabel,
    SentimentOutput,
    StakeholderAcceptanceView,
    StateTransitionError,
    TransformationContract,
    ValidationPolicyError,
    local_identities,
    utc_now,
)
from semanticops.inference.fake import InferenceResult, UnsupportedConfigurationError, classify_text
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.persistence.duckdb_dp import PublicationConflictError
from semanticops.pipeline import (
    ResolvedRelease,
    pending_records_from_view,
    resolve_published_release,
    run_production_batch,
)
from semanticops.services.workflow import (
    SemanticOpsService,
    load_source_jsonl,
)

ROOT = Path(__file__).resolve().parents[2]
ACTORS = local_identities()
CONFIG = InferenceConfig(model_endpoint="local-rule-classifier-v1")


def _submit(
    svc: SemanticOpsService,
    contract: TransformationContract,
    prompt: str = UPDATED_PROMPT,
    budget: float = 5,
) -> tuple[str, str, str]:
    draft = svc.create_draft(
        ACTORS["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=prompt,
        inference_config=CONFIG,
    )
    manifest, evidence, plan = svc.submit_manifest_and_plan(
        ACTORS["alice"], draft_id=draft.draft_id, authorised_budget_usd=budget
    )
    assert isinstance(evidence, StakeholderAcceptanceView) and evidence.gate_passed
    assert not hasattr(evidence, "metrics")
    return manifest.release_id, plan.plan_id, evidence.evidence_id


def _approve(
    svc: SemanticOpsService,
    contract: TransformationContract,
    prompt: str = UPDATED_PROMPT,
    budget: float = 5,
) -> ExecutionIntent:
    release_id, plan_id, evidence_id = _submit(svc, contract, prompt, budget)
    _, intent = svc.approve_manifest(
        ACTORS["bob"],
        release_id=release_id,
        plan_id=plan_id,
        evidence_id=evidence_id,
        reason="Reviewed",
    )
    return intent


def _bootstrap_gen1(
    tmp_path: Path,
    *,
    contract_overrides: dict[str, object] | None = None,
) -> tuple[SemanticOpsService, TransformationContract, str]:
    contract = TransformationContract.from_yaml(ROOT / "contracts" / "customer_sentiment.yaml")
    if contract_overrides:
        contract = contract.model_copy(update=contract_overrides)
    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=ROOT / "datasets",
        mlflow_dir=None,
    )
    svc.register_contract(ACTORS["carol"], contract)
    source_rows = load_source_jsonl(ROOT / "datasets" / "source_conversations.jsonl")
    svc.seed_source_data(ACTORS["carol"], source_rows)
    i1 = _approve(svc, contract, INITIAL_PROMPT)
    att1 = svc.run_materialisation_for_intent(ACTORS["exec"], intent_id=i1.intent_id)
    pub1 = svc.publish_attempt(ACTORS["carol"], attempt_id=att1.attempt_id)
    assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    return svc, contract, pub1.release_id


@pytest.mark.parametrize("cap", ["max_cost_per_run", "max_daily_cost"])
def test_rollback_cannot_publish_past_spend_cap(tmp_path: Path, cap: str) -> None:
    limits = {"max_cost_per_run": 5.0, "max_daily_cost": 20.0, cap: 0.000001}
    svc, contract, _ = _bootstrap_gen1(
        tmp_path,
        contract_overrides={"production_execution_policy": ProductionExecutionPolicy(**limits)},
    )
    try:
        tid = contract.transformation_id
        release = resolve_published_release(svc.dp_conn, tid)
        duckdb_dp.update_source_conversation(
            svc.dp_conn, conversation_id="conv_001", language="en", text="Changed"
        )
        classify = Mock(side_effect=AssertionError("Inference without a reservation"))
        with pytest.raises(ValidationPolicyError, match="cap"):
            svc.rollback_to_release(
                ACTORS["bob"],
                transformation_id=tid,
                target_release_id=release.release_id,
                expected_generation=1,
                reason="cap test",
                classify_fn=classify,
            )
        classify.assert_not_called()
        assert duckdb_dp.get_current_generation(svc.dp_conn, tid) == 1
        assert (
            duckdb_dp.get_daily_production_spend_dp(svc.dp_conn, tid, utc_now().date().isoformat())
            == 0
        )
        assert len(pending_records_from_view(svc.dp_conn, release)) == 1
    finally:
        svc.close()


def test_unauthorised_operations_and_self_approval_and_stakeholder_isolation(
    tmp_path: Path,
) -> None:
    svc, contract, baseline_id = _bootstrap_gen1(tmp_path)
    try:
        with pytest.raises(AuthorizationError):
            svc.register_contract(ACTORS["alice"], contract)
        with pytest.raises(AuthorizationError):
            svc.seed_source_data(ACTORS["alice"], [])

        release_id, plan_id, evidence_id = _submit(svc, contract)
        sh_summary = svc.get_acceptance_evidence_summary(ACTORS["alice"], release_id)
        assert isinstance(sh_summary, StakeholderAcceptanceView)
        assert not hasattr(sh_summary, "metrics")
        with pytest.raises(AuthorizationError):
            svc.get_acceptance_failure_details(ACTORS["alice"], evidence_id)

        for name in ("alice", "alice_dual", "dana"):
            with pytest.raises(AuthorizationError):
                svc.approve_manifest(
                    ACTORS[name],
                    release_id=release_id,
                    plan_id=plan_id,
                    evidence_id=evidence_id,
                    reason="Unauthorised",
                )
        # Stakeholder cannot run acceptance directly or roll back.
        with pytest.raises(AuthorizationError):
            svc.run_acceptance_evaluation(ACTORS["alice"], release_id=release_id)
        with pytest.raises(AuthorizationError):
            svc.rollback_to_release(
                ACTORS["alice"],
                transformation_id=contract.transformation_id,
                target_release_id=baseline_id,
                expected_generation=1,
                reason="Unauthorized rollback",
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_duplicate_submission_stale_approval_and_rate_limit_no_orphan(tmp_path: Path) -> None:
    svc, contract, baseline_id = _bootstrap_gen1(
        tmp_path,
        contract_overrides={
            "acceptance_rate_limit": AcceptanceRateLimit(max_runs=2, window_hours=24)
        },
    )
    try:
        release_id, plan_id, evidence_id = _submit(svc, contract)
        with pytest.raises(StateTransitionError):
            _submit(svc, contract)

        # The third submission must leave no orphan manifest.
        alt_prompt = UPDATED_PROMPT.replace(
            "Classify mixed sentiment as neutral.",
            "Classify mixed sentiment as negative.",
        )
        before = sqlite_cp.list_manifests(svc.cp_conn, contract.transformation_id)
        with pytest.raises(ValidationPolicyError, match="Acceptance rate limit"):
            _submit(svc, contract, alt_prompt)
        assert sqlite_cp.list_manifests(svc.cp_conn, contract.transformation_id) == before

        # A rollback advances the generation and invalidates the pending plan.
        svc.rollback_to_release(
            ACTORS["bob"],
            transformation_id=contract.transformation_id,
            target_release_id=baseline_id,
            expected_generation=1,
            reason="Advance generation to test stale plan",
        )
        with pytest.raises(StateTransitionError, match="Stale plan"):
            svc.approve_manifest(
                ACTORS["bob"],
                release_id=release_id,
                plan_id=plan_id,
                evidence_id=evidence_id,
                reason="Should fail because generation moved from 1 to 2",
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_publication_fault_boundaries_and_reconciliation_after_later_pub(tmp_path: Path) -> None:
    svc, contract, baseline_id = _bootstrap_gen1(tmp_path)
    try:
        i2 = _approve(svc, contract)
        att2 = svc.run_materialisation_for_intent(ACTORS["exec"], intent_id=i2.intent_id)

        # A crash before publication leaves the same generation available for retry.
        with (
            patch.object(duckdb_dp, "commit_publication", side_effect=SystemExit),
            pytest.raises(SystemExit),
        ):
            svc.publish_attempt(ACTORS["carol"], attempt_id=att2.attempt_id)
        [pending] = sqlite_cp.list_pending_publication_intents(svc.cp_conn)
        rec_failed = svc.reconcile_publication_intent(
            ACTORS["carol"], publication_id=pending.publication_id
        )
        assert rec_failed.status == "FAILED"

        # The retry commits but crashes before confirmation.
        with (
            patch.object(sqlite_cp, "update_publication_intent_status", side_effect=SystemExit),
            pytest.raises(SystemExit),
        ):
            svc.publish_attempt(ACTORS["carol"], attempt_id=att2.attempt_id)
        gen2_pub = duckdb_dp.get_current_publication(svc.dp_conn, contract.transformation_id)
        assert gen2_pub is not None and gen2_pub.generation == 2

        # Reconciliation must find generation two in history even after a rollback.
        pub3 = svc.rollback_to_release(
            ACTORS["bob"],
            transformation_id=contract.transformation_id,
            target_release_id=baseline_id,
            expected_generation=2,
            reason="Publish generation 3 before reconciling generation 2",
        )
        assert pub3.generation == 3

        reconciled_gen2 = svc.reconcile_publication_intent(
            ACTORS["carol"], publication_id=gen2_pub.publication_id
        )
        assert reconciled_gen2.status == "CONFIRMED"

        # Concurrent/stale write for generation 2 fails at DP boundary.
        with pytest.raises(PublicationConflictError):
            duckdb_dp.commit_publication(
                svc.dp_conn,
                gen2_pub.model_copy(update={"publication_id": "pub_race_loser"}),
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_mid_run_erasure_race_never_recreates_erased_results(tmp_path: Path) -> None:
    """Erase a record mid-run, finish the run, and assert NO result exists for it."""
    svc, contract, _ = _bootstrap_gen1(tmp_path)
    try:
        intent = _approve(svc, contract)
        calls = 0

        def erase_during_inference(
            text: str, language: str, prompt: str, config: InferenceConfig
        ) -> InferenceResult:
            nonlocal calls
            calls += 1
            if calls == 6:  # Start of chunk two, before the snapshot reaches conv_018.
                duckdb_dp.erase_source_conversation(svc.dp_conn, conversation_id="conv_018")
            return classify_text(text=text, language=language, prompt_text=prompt, config=config)

        att2 = svc.run_materialisation_for_intent(
            ACTORS["exec"],
            intent_id=intent.intent_id,
            chunk_size=5,
            classify_fn=erase_during_inference,
        )
        assert calls >= 6
        assert att2.state == AttemptState.SUCCEEDED
        svc.publish_attempt(ACTORS["carol"], attempt_id=att2.attempt_id)

        for table in ("results", "result_failures"):
            ids = svc.dp_conn.table(table).project("input_record_id").fetchall()
            assert ("conv_018",) not in ids
        rows = duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)
        assert all(r["input_record_id"] != "conv_018" for r in rows)
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_standing_production_cost_cap_enforced_before_call_and_in_library(
    tmp_path: Path,
) -> None:
    svc, contract, _ = _bootstrap_gen1(
        tmp_path,
        contract_overrides={
            "production_execution_policy": ProductionExecutionPolicy(
                max_cost_per_run=0.012, max_daily_cost=0.013
            )
        },
    )
    try:
        for idx in range(1, 9):
            duckdb_dp.insert_late_arrival(
                svc.dp_conn,
                conversation_id=f"burst_{idx}",
                language="en",
                text="Everything worked smoothly, super helpful team!",
            )

        def _infer(payload: dict[str, Any], release: ResolvedRelease) -> InferenceResult:
            return InferenceResult(
                output=SentimentOutput(sentiment=SentimentLabel.POSITIVE, explanation="ok"),
                error_code=None,
                prompt_tokens=100,
                completion_tokens=20,
                cost_usd=0.0012,
                latency_ms=10.0,
            )

        # Crash after chunk 1 (2 records): chunk 1's results AND spend must persist!
        with (
            patch.object(
                duckdb_dp,
                "reserve_production_chunk_budget",
                wraps=duckdb_dp.reserve_production_chunk_budget,
                side_effect=[DEFAULT, RuntimeError("Simulated crash")],
            ),
            pytest.raises(RuntimeError, match="Simulated crash"),
        ):
            run_production_batch(
                svc.dp_conn,
                transformation_id=contract.transformation_id,
                classify_fn=_infer,
                chunk_size=2,
            )

        ready_after_crash = [
            r
            for r in duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)
            if r["input_record_id"].startswith("burst_") and r["result_status"] == "READY"
        ]
        assert len(ready_after_crash) == 2
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Second run sees prior spend ($0.0024) in daily ledger and stops at max_daily_cost.
        res2 = run_production_batch(
            svc.dp_conn,
            transformation_id=contract.transformation_id,
            classify_fn=_infer,
            chunk_size=2,
        )
        assert res2.stopped_by_cap is True
        pending_left = pending_records_from_view(
            svc.dp_conn, resolve_published_release(svc.dp_conn, contract.transformation_id)
        )
        assert len(pending_left) >= 1
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_invariant8_worst_case_bound_and_expensive_model_protection(tmp_path: Path) -> None:
    """Materialisation reserves worst-case UTF-8 byte + max_tokens bound; Invariant 8 holds."""
    svc, contract, _ = _bootstrap_gen1(tmp_path)
    try:
        i2 = _approve(svc, contract, budget=0.005)
        plan_id = i2.execution_plan_id
        att = svc.run_materialisation_for_intent(
            ACTORS["exec"], intent_id=i2.intent_id, chunk_size=2
        )
        assert att.state == AttemptState.BUDGET_EXHAUSTED
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Verify mispriced model exceeding worst-case reservation is caught explicitly.
        extension = svc.authorise_budget_extension(
            ACTORS["bob"], plan_id=plan_id, additional_budget_usd=1.0, reason="Extend"
        )
        assert extension.budget_amount_usd == 1.0
        i3 = svc.retry_materialisation(ACTORS["carol"], plan_id=plan_id, reason="Test guard")

        def _overpriced(
            text: str, language: str, prompt_text: str, config: InferenceConfig
        ) -> InferenceResult:
            return InferenceResult(
                output=SentimentOutput(sentiment=SentimentLabel.NEUTRAL, explanation="ok"),
                error_code=None,
                prompt_tokens=200,
                completion_tokens=200,
                cost_usd=0.05,
                latency_ms=5.0,
            )

        with pytest.raises(ValidationPolicyError, match="exceeded worst-case reservation"):
            svc.run_materialisation_for_intent(
                ACTORS["exec"], intent_id=i3.intent_id, chunk_size=2, classify_fn=_overpriced
            )
        # Actual $0.10 spend from the overrun chunk must be recorded and reservation cleared.
        latest_att = sqlite_cp.get_latest_attempt_for_plan(svc.cp_conn, plan_id)
        assert latest_att is not None
        assert latest_att.state == AttemptState.FAILED
        assert latest_att.reserved_budget_usd == pytest.approx(0.0)
        assert latest_att.recorded_spend_usd == pytest.approx(0.10)
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_frozen_manifest_isolation_and_immutable_source_binding(tmp_path: Path) -> None:
    """Changing source binding under same transformation_id is rejected; governance edits safe."""
    svc, contract_v1, _ = _bootstrap_gen1(tmp_path)
    try:
        bad_v2 = contract_v1.model_copy(
            update={
                "contract_version": "2.0.0",
                "input_fields": [
                    FieldSpec(name="language", type="string"),
                    FieldSpec(name="text", type="string"),
                    FieldSpec(name="channel", type="string"),
                ],
            }
        )
        with pytest.raises(ValidationPolicyError, match="requires a new transformation_id"):
            svc.register_contract(ACTORS["carol"], bad_v2)

        gov_v2 = contract_v1.model_copy(
            update={
                "contract_version": "2.0.0",
                "production_execution_policy": ProductionExecutionPolicy(
                    max_cost_per_run=10.0, max_daily_cost=40.0
                ),
            }
        )
        svc.register_contract(ACTORS["carol"], gov_v2)
        rows = duckdb_dp.query_current_results(svc.dp_conn, contract_v1.transformation_id)
        assert len(rows) == 20
        assert all(r["result_status"] == "READY" for r in rows)
        assert_invariants(svc.cp_conn, svc.dp_conn, gov_v2)
    finally:
        svc.close()


def test_invalid_outputs_exhaust_retries_and_unsupported_directive_fails(tmp_path: Path) -> None:
    svc, contract, _ = _bootstrap_gen1(tmp_path)
    try:
        # Insert an unparseable payload that fails schema validation on every attempt.
        duckdb_dp.insert_late_arrival(
            svc.dp_conn,
            conversation_id="conv_bad",
            language="en",
            text="__INVALID_JSON__",
        )
        for _ in range(contract.max_result_retries):
            svc.run_production_convergence(
                ACTORS["exec"], transformation_id=contract.transformation_id
            )

        rows = {
            r["input_record_id"]: r
            for r in duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)
        }
        assert rows["conv_bad"]["result_status"] == "FAILED"
        assert rows["conv_bad"]["failure_error_code"] == "SCHEMA_VIOLATION"

        # Unsupported directive fails explicitly without fallback.
        with pytest.raises(UnsupportedConfigurationError):
            d_bad = svc.create_draft(
                ACTORS["alice"],
                transformation_id=contract.transformation_id,
                prompt_text="Guess sentiment from vibes.",
                inference_config=CONFIG,
            )
            svc.run_draft_evaluation(
                ACTORS["alice"], draft_id=d_bad.draft_id, dataset_kind="exploration"
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_rollback_rejected_outside_retention_window(tmp_path: Path) -> None:
    svc, contract, baseline_id = _bootstrap_gen1(tmp_path)
    try:
        i2 = _approve(svc, contract)
        att2 = svc.run_materialisation_for_intent(ACTORS["exec"], intent_id=i2.intent_id)
        svc.publish_attempt(ACTORS["carol"], attempt_id=att2.attempt_id)

        # Rollback 45 days later exceeds 30-day retention/rollback window.
        with pytest.raises(ValidationPolicyError, match="Rollback window expired"):
            svc.rollback_to_release(
                ACTORS["bob"],
                transformation_id=contract.transformation_id,
                target_release_id=baseline_id,
                expected_generation=2,
                reason="Too late to roll back",
                now_override=utc_now() + timedelta(days=45),
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_soft_delete_write_time_guard(tmp_path: Path) -> None:
    dp = duckdb_dp.connect_dp(tmp_path / "soft.duckdb")
    duckdb_dp.init_dp_schema(dp)
    dp.execute(
        "CREATE TABLE soft_src ("
        "conversation_id VARCHAR PRIMARY KEY, language VARCHAR, text VARCHAR, is_deleted BOOLEAN)"
    )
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
    assert summary.skipped_erased == 1
    assert summary.valid_inserted == 0
    dp.close()


def test_milestone_b_failures_demo_end_to_end(tmp_path: Path) -> None:
    run_milestone_b_failures_demo(tmp_path / "demo_b", enable_mlflow=False)
