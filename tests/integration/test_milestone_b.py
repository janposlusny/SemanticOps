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
    AuthorisationKind,
    AuthorizationError,
    DeletionSemantics,
    FieldSpec,
    InferenceConfig,
    InferenceOutcome,
    ProductionExecutionPolicy,
    PublicationRecord,
    SentimentLabel,
    SentimentOutput,
    StakeholderAcceptanceView,
    StateTransitionError,
    TransformationContract,
    ValidationPolicyError,
    local_identities,
    utc_now,
)
from semanticops.inference.fake import InferenceResult, UnsupportedConfigurationError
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


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bootstrap_gen1(
    tmp_path: Path,
    *,
    contract_overrides: dict[str, object] | None = None,
) -> tuple[SemanticOpsService, TransformationContract, dict[str, object]]:
    root = _repo_root()
    contract = TransformationContract.from_yaml(root / "contracts" / "customer_sentiment.yaml")
    if contract_overrides:
        contract = contract.model_copy(update=contract_overrides)
    ids = local_identities()
    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=root / "datasets",
        mlflow_dir=None,
    )
    svc.register_contract(ids["carol"], contract)
    source_rows = load_source_jsonl(root / "datasets" / "source_conversations.jsonl")
    svc.seed_source_data(ids["carol"], source_rows)
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    d1 = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=INITIAL_PROMPT,
        inference_config=cfg,
    )
    m1, ev1, p1 = svc.submit_manifest_and_plan(
        ids["alice"], draft_id=d1.draft_id, authorised_budget_usd=5.0
    )
    _, i1 = svc.approve_manifest(
        ids["bob"],
        release_id=m1.release_id,
        plan_id=p1.plan_id,
        evidence_id=ev1.evidence_id,
        reason="Initial baseline",
    )
    att1 = svc.run_materialisation_for_intent(ids["exec"], intent_id=i1.intent_id)
    pub1 = svc.publish_attempt(ids["carol"], attempt_id=att1.attempt_id)
    assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    return svc, contract, {"m1": m1, "p1": p1, "pub1": pub1, "ids": ids, "cfg": cfg}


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
                local_identities()["bob"],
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
    svc, contract, state = _bootstrap_gen1(tmp_path)
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        # Stakeholder cannot register contract or seed data or run materialisation.
        with pytest.raises(AuthorizationError):
            svc.register_contract(ids["alice"], contract)
        with pytest.raises(AuthorizationError):
            svc.seed_source_data(ids["alice"], [])

        d2 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=5.0
        )

        # Stakeholder gets pass/fail view only (no metrics, no failures).
        sh_summary = svc.get_acceptance_evidence_summary(ids["alice"], m2.release_id)
        assert isinstance(sh_summary, StakeholderAcceptanceView)
        assert not hasattr(sh_summary, "metrics")
        with pytest.raises(AuthorizationError):
            svc.get_acceptance_failure_details(ids["alice"], ev2.evidence_id)

        # Stakeholder & governance cannot approve manifest; dual-role self-approver refused.
        with pytest.raises(AuthorizationError):
            svc.approve_manifest(
                ids["alice"],
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2.evidence_id,
                reason="Unauthorized role",
            )
        with pytest.raises(AuthorizationError):
            svc.approve_manifest(
                ids["alice_dual"],
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2.evidence_id,
                reason="Self-approval must fail",
            )
        # Stakeholder cannot run acceptance directly or roll back.
        with pytest.raises(AuthorizationError):
            svc.run_acceptance_evaluation(ids["alice"], release_id=m2.release_id)
        with pytest.raises(AuthorizationError):
            svc.rollback_to_release(
                ids["alice"],
                transformation_id=contract.transformation_id,
                target_release_id=state["m1"].release_id,  # type: ignore[attr-defined]
                expected_generation=1,
                reason="Unauthorized rollback",
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_duplicate_submission_stale_approval_and_rate_limit_no_orphan(tmp_path: Path) -> None:
    svc, contract, state = _bootstrap_gen1(
        tmp_path,
        contract_overrides={
            "acceptance_rate_limit": AcceptanceRateLimit(max_runs=2, window_hours=24)
        },
    )
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        d2 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=5.0
        )

        # Duplicate identical manifest submission fails cleanly.
        d2_dup = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        with pytest.raises(StateTransitionError):
            svc.submit_manifest_and_plan(
                ids["alice"], draft_id=d2_dup.draft_id, authorised_budget_usd=5.0
            )

        # Acceptance rate limit (2 runs already executed: gen1 + m2) blocks third WITHOUT orphan.
        alt_prompt = UPDATED_PROMPT.replace(
            "Classify mixed sentiment as neutral.",
            "Classify mixed sentiment as negative.",
        )
        d3 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=alt_prompt,
            inference_config=cfg,
        )
        before_manifests = len(sqlite_cp.list_manifests(svc.cp_conn, contract.transformation_id))
        with pytest.raises(ValidationPolicyError, match="Acceptance rate limit"):
            svc.submit_manifest_and_plan(
                ids["alice"], draft_id=d3.draft_id, authorised_budget_usd=5.0
            )
        after_manifests = len(sqlite_cp.list_manifests(svc.cp_conn, contract.transformation_id))
        assert after_manifests == before_manifests, "Rate limit must not leave orphaned manifest!"

        # Stale approval: advance generation via rollback (gen 1 -> gen 2), then approve m2.
        # Simulate another publication advancing DP to gen 2:
        svc.rollback_to_release(
            ids["bob"],
            transformation_id=contract.transformation_id,
            target_release_id=state["m1"].release_id,  # type: ignore[attr-defined]
            expected_generation=1,
            reason="Advance generation to test stale plan",
        )
        with pytest.raises(StateTransitionError, match="Stale plan"):
            svc.approve_manifest(
                ids["bob"],
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2.evidence_id,
                reason="Should fail because generation moved from 1 to 2",
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_publication_fault_boundaries_and_reconciliation_after_later_pub(tmp_path: Path) -> None:
    svc, contract, state = _bootstrap_gen1(tmp_path)
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        d2 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=5.0
        )
        _, i2 = svc.approve_manifest(
            ids["bob"],
            release_id=m2.release_id,
            plan_id=p2.plan_id,
            evidence_id=ev2.evidence_id,
            reason="Approve Gen 2",
        )
        att2 = svc.run_materialisation_for_intent(ids["exec"], intent_id=i2.intent_id)

        # 1. Transient failure before DP write -> reconcile FAILED -> retry at same generation=1!
        with (
            patch.object(duckdb_dp, "commit_publication", side_effect=SystemExit),
            pytest.raises(SystemExit),
        ):
            svc.publish_attempt(ids["carol"], attempt_id=att2.attempt_id)
        pending_intents = svc.cp_conn.execute(
            "SELECT publication_id FROM publication_intents WHERE status = 'PENDING'"
        ).fetchall()
        assert len(pending_intents) == 1
        rec_failed = svc.reconcile_publication_intent(
            ids["carol"], publication_id=pending_intents[0][0]
        )
        assert rec_failed.status == "FAILED"

        # 2. Retry succeeds on DP write, then crashes BEFORE CP confirmation.
        with (
            patch.object(sqlite_cp, "update_publication_intent_status", side_effect=SystemExit),
            pytest.raises(SystemExit),
        ):
            svc.publish_attempt(ids["carol"], attempt_id=att2.attempt_id)
        gen2_pub = duckdb_dp.get_current_publication(svc.dp_conn, contract.transformation_id)
        assert gen2_pub is not None and gen2_pub.generation == 2

        # 3. Even AFTER generation 3 (rollback) is published, reconciling gen 2's publication_id
        # finds it in publication_history and confirms it cleanly!
        pub3 = svc.rollback_to_release(
            ids["bob"],
            transformation_id=contract.transformation_id,
            target_release_id=state["m1"].release_id,  # type: ignore[attr-defined]
            expected_generation=2,
            reason="Publish generation 3 before reconciling generation 2",
        )
        assert pub3.generation == 3

        reconciled_gen2 = svc.reconcile_publication_intent(
            ids["carol"], publication_id=gen2_pub.publication_id
        )
        assert reconciled_gen2.status == "CONFIRMED"

        # Concurrent/stale write for generation 2 fails at DP boundary.
        with pytest.raises(PublicationConflictError):
            duckdb_dp.commit_publication(
                svc.dp_conn,
                PublicationRecord(
                    publication_id="pub_race_loser",
                    transformation_id=contract.transformation_id,
                    generation=2,
                    previous_generation=1,
                    release_id=m2.release_id,
                    manifest_json=m2.model_dump_json(),
                    authorisation_id="auth_x",
                    authorisation_kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
                    source_snapshot_ref="source_version:1",
                    published_by="user_carol",
                    published_at=utc_now(),
                ),
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_mid_run_erasure_race_never_recreates_erased_results(tmp_path: Path) -> None:
    """Erase a record mid-run, finish the run, and assert NO result exists for it."""
    svc, contract, _ = _bootstrap_gen1(tmp_path)
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        d2 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=5.0
        )
        _, i2 = svc.approve_manifest(
            ids["bob"],
            release_id=m2.release_id,
            plan_id=p2.plan_id,
            evidence_id=ev2.evidence_id,
            reason="Approve Gen 2 for erasure race test",
        )

        # Erase conv_018 AFTER chunk 1 while snapshot still contains conv_018 in chunks 2-4!
        reserve = sqlite_cp.reserve_additional_chunk_budget

        def erase_before_second_chunk(*args: Any, **kwargs: Any) -> tuple[bool, float]:
            if mocked.call_count == 2:
                duckdb_dp.erase_source_conversation(svc.dp_conn, conversation_id="conv_018")
            return reserve(*args, **kwargs)

        with patch.object(
            sqlite_cp, "reserve_additional_chunk_budget", side_effect=erase_before_second_chunk
        ) as mocked:
            att2 = svc.run_materialisation_for_intent(
                ids["exec"], intent_id=i2.intent_id, chunk_size=5
            )
        assert mocked.call_count >= 2
        assert att2.state == AttemptState.SUCCEEDED
        svc.publish_attempt(ids["carol"], attempt_id=att2.attempt_id)

        # Assert NO result exists anywhere in results, result_failures, or read model for conv_018.
        res_count = svc.dp_conn.execute(
            "SELECT COUNT(*) FROM results WHERE input_record_id = 'conv_018'"
        ).fetchone()
        assert res_count is not None and res_count[0] == 0
        view_rows = {
            r["input_record_id"]: r
            for r in duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)
        }
        assert "conv_018" not in view_rows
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
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        d2 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        # Tight budget ($0.005): worst-case bound stops safely BEFORE exceeding budget.
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=0.005
        )
        _, i2 = svc.approve_manifest(
            ids["bob"],
            release_id=m2.release_id,
            plan_id=p2.plan_id,
            evidence_id=ev2.evidence_id,
            reason="Approve tight budget test",
        )

        att = svc.run_materialisation_for_intent(ids["exec"], intent_id=i2.intent_id, chunk_size=2)
        assert att.state == AttemptState.BUDGET_EXHAUSTED
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Verify mispriced model exceeding worst-case reservation is caught explicitly.
        extension = svc.authorise_budget_extension(
            ids["bob"], plan_id=p2.plan_id, additional_budget_usd=1.0, reason="Extend"
        )
        assert extension.budget_amount_usd == 1.0
        i3 = svc.retry_materialisation(ids["carol"], plan_id=p2.plan_id, reason="Test guard")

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
                ids["exec"], intent_id=i3.intent_id, chunk_size=2, classify_fn=_overpriced
            )
        # Actual $0.10 spend from the overrun chunk must be recorded and reservation cleared.
        latest_att = sqlite_cp.get_latest_attempt_for_plan(svc.cp_conn, p2.plan_id)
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
    ids = local_identities()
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
            svc.register_contract(ids["carol"], bad_v2)

        gov_v2 = contract_v1.model_copy(
            update={
                "contract_version": "2.0.0",
                "production_execution_policy": ProductionExecutionPolicy(
                    max_cost_per_run=10.0, max_daily_cost=40.0
                ),
            }
        )
        svc.register_contract(ids["carol"], gov_v2)
        rows = duckdb_dp.query_current_results(svc.dp_conn, contract_v1.transformation_id)
        assert len(rows) == 20
        assert all(r["result_status"] == "READY" for r in rows)
        assert_invariants(svc.cp_conn, svc.dp_conn, gov_v2)
    finally:
        svc.close()


def test_invalid_outputs_exhaust_retries_and_unsupported_directive_fails(tmp_path: Path) -> None:
    svc, contract, _ = _bootstrap_gen1(tmp_path)
    ids = local_identities()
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
                ids["exec"], transformation_id=contract.transformation_id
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
                ids["alice"],
                transformation_id=contract.transformation_id,
                prompt_text="Guess sentiment from vibes.",
                inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
            )
            svc.run_draft_evaluation(
                ids["alice"], draft_id=d_bad.draft_id, dataset_kind="exploration"
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_rollback_rejected_outside_retention_window(tmp_path: Path) -> None:
    svc, contract, state = _bootstrap_gen1(tmp_path)
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        d2 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=5.0
        )
        _, i2 = svc.approve_manifest(
            ids["bob"],
            release_id=m2.release_id,
            plan_id=p2.plan_id,
            evidence_id=ev2.evidence_id,
            reason="Approve Gen 2",
        )
        att2 = svc.run_materialisation_for_intent(ids["exec"], intent_id=i2.intent_id)
        svc.publish_attempt(ids["carol"], attempt_id=att2.attempt_id)

        # Rollback 45 days later exceeds 30-day retention/rollback window.
        with pytest.raises(ValidationPolicyError, match="Rollback window expired"):
            svc.rollback_to_release(
                ids["bob"],
                transformation_id=contract.transformation_id,
                target_release_id=state["m1"].release_id,  # type: ignore[attr-defined]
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
