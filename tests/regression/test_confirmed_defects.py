"""Regression tests for defects confirmed during independent review (Checkpoint A).

These reproduce the scenarios Claude ran against commit 114e3ead. Tests marked
``xfail(strict=True)`` fail on the current implementation by design. When a fix
lands, the strict xfail turns into an unexpected pass: remove the marker then.
No confirmed defect may remain marked xfail at the end of Checkpoint A.

Injection points (``sqlite_cp.save_authorisation``, ``classify_fn``) reflect the
current code. If a fix moves or merges them, keep an equivalent fault injection
rather than deleting the scenario.

Budget assertions go through the existing ledger read paths
(``get_daily_production_spend_dp``, ``get_plan_budget_summary``). If uncertain
expenditure gets its own column, those read paths must include it, so these
tests stay valid.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import semanticops.pipeline as pipeline_mod
from semanticops.cli import INITIAL_PROMPT, UPDATED_PROMPT
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    AcceptanceRateLimit,
    ActorContext,
    AttemptState,
    CostBoundViolationError,
    ExecutionAttempt,
    InferenceConfig,
    ManifestState,
    Role,
    SentimentLabel,
    SentimentOutput,
    StaleOwnershipError,
    StateTransitionError,
    TransformationContract,
    ValidationPolicyError,
    local_identities,
    utc_now,
)
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil
from semanticops.inference.fake import InferenceResult, classify_text
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.pipeline import ResolvedRelease, run_production_batch
from semanticops.services.workflow import SemanticOpsService, load_source_jsonl

ROOT = Path(__file__).resolve().parents[2]


def _submitted(
    tmp_path: Path,
) -> tuple[SemanticOpsService, TransformationContract, dict[str, Any], Any, Any, Any]:
    contract = TransformationContract.from_yaml(ROOT / "contracts" / "customer_sentiment.yaml")
    ids = local_identities()
    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=ROOT / "datasets",
    )
    svc.register_contract(ids["carol"], contract)
    svc.seed_source_data(
        ids["carol"], load_source_jsonl(ROOT / "datasets" / "source_conversations.jsonl")
    )
    draft = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=UPDATED_PROMPT,
        inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
    )
    manifest, evidence, plan = svc.submit_manifest_and_plan(
        ids["alice"], draft_id=draft.draft_id, authorised_budget_usd=5.0
    )
    return svc, contract, ids, manifest, evidence, plan


def _published_with_new_records(
    tmp_path: Path, n_new: int = 5
) -> tuple[SemanticOpsService, TransformationContract]:
    svc, contract, ids, manifest, evidence, plan = _submitted(tmp_path)
    _, intent = svc.approve_manifest(
        ids["bob"],
        release_id=manifest.release_id,
        plan_id=plan.plan_id,
        evidence_id=evidence.evidence_id,
        reason="regression setup",
    )
    attempt = svc.run_materialisation_for_intent(ids["exec"], intent_id=intent.intent_id)
    svc.publish_attempt(ids["carol"], attempt_id=attempt.attempt_id)
    svc.seed_source_data(
        ids["carol"],
        [
            {
                "conversation_id": f"new_{k}",
                "language": "en",
                "text": f"Great service number {k}!",
                "updated_at": "2026-12-02T08:00:00Z",
            }
            for k in range(n_new)
        ],
    )
    return svc, contract


# ---------------------------------------------------------------------------
# Regression A: stranded approval
# ---------------------------------------------------------------------------


def test_a_failed_authorisation_save_leaves_no_partial_approval(tmp_path: Path) -> None:
    svc, contract, ids, manifest, evidence, plan = _submitted(tmp_path)
    try:
        with mock.patch.object(
            sqlite_cp, "save_authorisation", side_effect=RuntimeError("injected")
        ):
            with pytest.raises(RuntimeError, match="injected"):
                svc.approve_manifest(
                    ids["bob"],
                    release_id=manifest.release_id,
                    plan_id=plan.plan_id,
                    evidence_id=evidence.evidence_id,
                    reason="first attempt",
                )

        # No partial approval survives.
        assert (
            sqlite_cp.get_manifest(svc.cp_conn, manifest.release_id).state
            == ManifestState.SUBMITTED
        )
        assert sqlite_cp.get_authorisation_for_plan(svc.cp_conn, plan.plan_id) is None
        assert sqlite_cp.list_execution_intents(svc.cp_conn, contract.transformation_id) == []

        # Retrying succeeds and yields exactly one authorisation and one intent.
        svc.approve_manifest(
            ids["bob"],
            release_id=manifest.release_id,
            plan_id=plan.plan_id,
            evidence_id=evidence.evidence_id,
            reason="retry",
        )
        assert (
            sqlite_cp.get_manifest(svc.cp_conn, manifest.release_id).state == ManifestState.APPROVED
        )
        assert sqlite_cp.get_authorisation_for_plan(svc.cp_conn, plan.plan_id) is not None
        assert len(sqlite_cp.list_execution_intents(svc.cp_conn, contract.transformation_id)) == 1
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


@pytest.mark.parametrize(
    "fail_target",
    [
        "update_manifest_state",
        "save_authorisation",
        "create_execution_intent",
        "record_audit_event",
    ],
)
def test_a_atomic_approval_rolls_back_all_constituent_writes(
    tmp_path: Path, fail_target: str
) -> None:
    """Inject a post-write fault in every constituent operation and verify full rollback."""
    svc, contract, ids, manifest, evidence, plan = _submitted(tmp_path)
    try:
        orig_fn = getattr(sqlite_cp, fail_target)

        def _write_then_fail(*args: Any, **kwargs: Any) -> Any:
            orig_fn(*args, **kwargs)
            raise RuntimeError(f"injected failure after {fail_target}")

        with mock.patch.object(sqlite_cp, fail_target, side_effect=_write_then_fail):
            with pytest.raises(RuntimeError, match=f"injected failure after {fail_target}"):
                svc.approve_manifest(
                    ids["bob"],
                    release_id=manifest.release_id,
                    plan_id=plan.plan_id,
                    evidence_id=evidence.evidence_id,
                    reason="faulted approval",
                )

        assert not svc.cp_conn.in_transaction
        assert (
            sqlite_cp.get_manifest(svc.cp_conn, manifest.release_id).state
            == ManifestState.SUBMITTED
        )
        assert sqlite_cp.get_authorisation_for_plan(svc.cp_conn, plan.plan_id) is None
        assert sqlite_cp.list_execution_intents(svc.cp_conn, contract.transformation_id) == []
        approved_audits = [
            e
            for e in sqlite_cp.list_audit_events(svc.cp_conn, contract.transformation_id)
            if e.event_type == "MANIFEST_APPROVED"
        ]
        assert approved_audits == []

        # Retry succeeds with strictly 1 authorisation, 1 intent, 1 approval audit event.
        auth, intent = svc.approve_manifest(
            ids["bob"],
            release_id=manifest.release_id,
            plan_id=plan.plan_id,
            evidence_id=evidence.evidence_id,
            reason="clean retry",
        )
        assert (
            sqlite_cp.get_manifest(svc.cp_conn, manifest.release_id).state == ManifestState.APPROVED
        )
        assert sqlite_cp.get_authorisation_for_plan(svc.cp_conn, plan.plan_id) == auth
        assert len(sqlite_cp.list_execution_intents(svc.cp_conn, contract.transformation_id)) == 1
        approved_audits_after = [
            e
            for e in sqlite_cp.list_audit_events(svc.cp_conn, contract.transformation_id)
            if e.event_type == "MANIFEST_APPROVED" and e.object_id == manifest.release_id
        ]
        [event] = approved_audits_after
        assert event.event_id and event.actor_user_id == ids["bob"].user_id
        assert event.actor_email == ids["bob"].email
        assert event.acting_principal != event.actor_user_id
        assert auth.authorisation_id in event.details_json
        # Repeat call returns exact same auth and intent idempotently.
        auth2, intent2 = svc.approve_manifest(
            ids["bob"],
            release_id=manifest.release_id,
            plan_id=plan.plan_id,
            evidence_id=evidence.evidence_id,
            reason="idempotent replay",
        )
        assert auth2.authorisation_id == auth.authorisation_id
        assert intent2.intent_id == intent.intent_id
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_a_concurrent_approvals_yield_single_authorisation_and_intent(tmp_path: Path) -> None:
    """Two concurrent reviewers racing to approve produce strictly one auth and one intent."""
    svc, contract, ids, manifest, evidence, plan = _submitted(tmp_path)
    second_reviewer = ActorContext(
        user_id="user_bob_2",
        email="bob2@company.example",
        roles=frozenset({Role.REVIEWER}),
    )
    cp_path = tmp_path / "cp.sqlite"
    dp_path = tmp_path / "dp.duckdb"
    svc.close()

    dp_shared = duckdb_dp.connect_dp(dp_path)
    barrier = threading.Barrier(2)

    def _approve(actor: ActorContext) -> str:
        service = SemanticOpsService(
            cp_db_path=cp_path,
            dp_db_path=dp_path,
            datasets_dir=ROOT / "datasets",
            dp_conn=dp_shared.cursor(),
            owns_dp_conn=True,
        )
        try:
            barrier.wait(timeout=10)
            a, x = service.approve_manifest(
                actor,
                release_id=manifest.release_id,
                plan_id=plan.plan_id,
                evidence_id=evidence.evidence_id,
                reason="concurrent review",
            )
            return f"OK:{a.authorisation_id}:{x.intent_id}"
        except StateTransitionError:
            return "REJECTED_STATE"
        finally:
            service.close()

    cp_check = None
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_approve, ids["bob"])
            f2 = pool.submit(_approve, second_reviewer)
            r1 = f1.result()
            r2 = f2.result()

        outcomes = sorted([r1, r2])
        assert outcomes[0].startswith("OK:")
        assert outcomes[1] == "REJECTED_STATE"

        cp_check = sqlite_cp.connect_cp(cp_path)
        auth_count = cp_check.execute(
            "SELECT COUNT(*) FROM authorisations "
            "WHERE execution_plan_id = ? AND kind = 'PUBLISH_NEW_RELEASE'",
            (plan.plan_id,),
        ).fetchone()
        assert auth_count is not None and auth_count[0] == 1
        assert len(sqlite_cp.list_execution_intents(cp_check, contract.transformation_id)) == 1
        assert_invariants(cp_check, dp_shared, contract)
    finally:
        if cp_check is not None:
            cp_check.close()
        dp_shared.close()


# ---------------------------------------------------------------------------
# Regression B: lost partial inference expenditure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rollback", [False, True], ids=["production", "rollback"])
def test_b_production_partial_spend_is_accounted(tmp_path: Path, rollback: bool) -> None:
    svc, contract = _published_with_new_records(tmp_path)
    spent = {"calls": 0, "usd": 0.0}

    def flaky(text: str, language: str, prompt: str, config: InferenceConfig) -> InferenceResult:
        spent["calls"] += 1
        if spent["calls"] == 4:
            raise TimeoutError("provider timeout")
        res = classify_text(text=text, language=language, prompt_text=prompt, config=config)
        spent["usd"] += res.cost_usd
        return res

    try:
        day = utc_now().date().isoformat()
        tid = contract.transformation_id
        with pytest.raises(TimeoutError, match="provider timeout"):
            if rollback:
                svc.rollback_to_release(
                    local_identities()["bob"],
                    transformation_id=tid,
                    target_release_id=pipeline_mod.resolve_published_release(
                        svc.dp_conn, tid
                    ).release_id,
                    expected_generation=1,
                    reason="timeout test",
                    classify_fn=flaky,
                )
            else:
                run_production_batch(
                    svc.dp_conn,
                    transformation_id=tid,
                    classify_fn=lambda row, r: flaky(
                        row["text"], row["language"], r.prompt_text, r.inference_config
                    ),
                    spend_date=day,
                )
        assert duckdb_dp.get_current_generation(svc.dp_conn, tid) == 1
        assert spent["usd"] > 0
        accounted = duckdb_dp.get_daily_production_spend_dp(
            svc.dp_conn, contract.transformation_id, day
        )
        # Confirmed plus conservatively accounted spend must cover what was actually incurred.
        assert accounted >= spent["usd"] - 1e-9, (accounted, spent["usd"])
        row = svc.dp_conn.execute(
            "SELECT reserved_budget_micros, confirmed_spend_micros, "
            "uncertain_spend_micros, status "
            "FROM production_runs WHERE spend_date = ?",
            [day],
        ).fetchone()
        assert row is not None
        assert int(row[0]) == 0
        assert int(row[1]) == round(spent["usd"] * 1_000_000)
        assert int(row[2]) > 0
        assert row[3] == "FAILED"
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_b_materialisation_partial_spend_is_accounted(tmp_path: Path) -> None:
    svc, contract, ids, manifest, evidence, plan = _submitted(tmp_path)
    _, intent = svc.approve_manifest(
        ids["bob"],
        release_id=manifest.release_id,
        plan_id=plan.plan_id,
        evidence_id=evidence.evidence_id,
        reason="regression",
    )
    spent = {"calls": 0, "usd": 0.0}

    def flaky(
        text: str, language: str, prompt_text: str, config: InferenceConfig
    ) -> InferenceResult:
        spent["calls"] += 1
        if spent["calls"] == 4:
            raise RuntimeError("provider timeout")
        res = classify_text(text=text, language=language, prompt_text=prompt_text, config=config)
        spent["usd"] += res.cost_usd
        return res

    try:
        with pytest.raises(RuntimeError, match="provider timeout"):
            svc.run_materialisation_for_intent(
                ids["exec"], intent_id=intent.intent_id, classify_fn=flaky
            )
        _, used, remaining = sqlite_cp.get_plan_budget_summary(svc.cp_conn, plan.plan_id)
        assert used >= spent["usd"] - 1e-9, (used, spent["usd"])
        att = sqlite_cp.get_latest_attempt_for_plan(svc.cp_conn, plan.plan_id)
        assert att is not None
        assert att.state == AttemptState.FAILED
        assert att.reserved_budget_usd == pytest.approx(0.0)
        assert att.estimated_cost_usd >= used
        assert att.recorded_spend_usd >= spent["usd"] - 1e-9
        assert att.uncertain_spend_usd > 0.0
        assert remaining == pytest.approx(5.0 - used, abs=1e-6)
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Verify retry cannot reuse uncertain expenditure (tight budget minus used would fail).
        narrow_res = sqlite_cp.create_attempt_and_reserve_budget(
            svc.cp_conn,
            ExecutionAttempt(
                attempt_id="att_reuse_check",
                execution_plan_id=plan.plan_id,
                execution_intent_id=intent.intent_id,
                transformation_id=contract.transformation_id,
                release_id=manifest.release_id,
                started_at=utc_now(),
            ),
            reserve_usd=remaining + 0.001,
        )
        assert narrow_res[0] is False

        # A provider receipt replaces the uncertain charge exactly once, even on replay.
        verified = att.recorded_spend_usd + 0.000001
        for _ in range(2):
            sqlite_cp.reconcile_attempt_uncertain_spend(
                svc.cp_conn,
                attempt_id=att.attempt_id,
                settlement_key="mat_chunk_0",
                verified_total_chunk_spend_usd=verified,
            )
            settled = sqlite_cp.get_execution_attempt(svc.cp_conn, att.attempt_id)
            assert settled.uncertain_spend_usd == 0
            assert settled.recorded_spend_usd == pytest.approx(verified)
            assert sqlite_cp.get_plan_budget_summary(svc.cp_conn, plan.plan_id)[1] == pytest.approx(
                verified
            )
        events = svc.cp_conn.execute(
            "SELECT event_type FROM chunk_events WHERE owner_id = ? ORDER BY event_type",
            (att.attempt_id,),
        ).fetchall()
        assert events == [("SETTLED",), ("VERIFIED",)]
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# Regression C: reservation overrun
# ---------------------------------------------------------------------------


def test_c_production_overrun_is_recorded_and_stops(tmp_path: Path) -> None:
    svc, contract = _published_with_new_records(tmp_path)
    calls = {"n": 0, "usd": 0.0}

    def overpriced(payload: dict[str, Any], release: ResolvedRelease) -> InferenceResult:
        calls["n"] += 1
        res = classify_text(
            text=str(payload["text"]),
            language=str(payload["language"]),
            prompt_text=release.prompt_text,
            config=release.inference_config,
        )
        res = replace(res, cost_usd=res.cost_usd * 1000)  # provider reports far more than reserved
        calls["usd"] += res.cost_usd
        return res

    try:
        day = date.today().isoformat()
        with pytest.raises(CostBoundViolationError):
            run_production_batch(
                svc.dp_conn,
                transformation_id=contract.transformation_id,
                classify_fn=overpriced,
                spend_date=day,
            )
        accounted = duckdb_dp.get_daily_production_spend_dp(
            svc.dp_conn, contract.transformation_id, day
        )
        assert accounted >= calls["usd"] - 1e-9, (accounted, calls["usd"])
        # Inference stops at the chunk where the overrun is detected.
        assert calls["n"] <= 5
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Subsequent batch on the same day under violating release is blocked immediately.
        with pytest.raises(CostBoundViolationError):
            run_production_batch(
                svc.dp_conn,
                transformation_id=contract.transformation_id,
                classify_fn=overpriced,
                spend_date=day,
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_c_materialisation_overrun_exceeding_budget_records_spend_and_halts(tmp_path: Path) -> None:
    """Overrun exceeding total plan budget records actual spend and blocks retry until auth."""
    svc, contract, ids, manifest, evidence, _ = _submitted(tmp_path)
    # Create tight $0.05 plan and make 2-record chunk incur $1.00 total (> plan budget!).
    tight_draft = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=UPDATED_PROMPT + "\n# tight overrun test",
        inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
    )
    m_tight, ev_tight, p_tight = svc.submit_manifest_and_plan(
        ids["alice"], draft_id=tight_draft.draft_id, authorised_budget_usd=0.05
    )
    _, intent = svc.approve_manifest(
        ids["bob"],
        release_id=m_tight.release_id,
        plan_id=p_tight.plan_id,
        evidence_id=ev_tight.evidence_id,
        reason="overrun regression",
    )

    def _huge_cost(
        text: str, language: str, prompt_text: str, config: InferenceConfig
    ) -> InferenceResult:
        return InferenceResult(
            output=SentimentOutput(sentiment=SentimentLabel.NEUTRAL, explanation="ok"),
            error_code=None,
            prompt_tokens=100,
            completion_tokens=50,
            cost_usd=0.50,
            latency_ms=1.0,
        )

    try:
        with pytest.raises(CostBoundViolationError, match="exceeded worst-case reservation"):
            svc.run_materialisation_for_intent(
                ids["exec"], intent_id=intent.intent_id, chunk_size=2, classify_fn=_huge_cost
            )
        _, used, _ = sqlite_cp.get_plan_budget_summary(svc.cp_conn, p_tight.plan_id)
        assert used == pytest.approx(1.0)
        att = sqlite_cp.get_latest_attempt_for_plan(svc.cp_conn, p_tight.plan_id)
        assert att is not None
        assert att.state == AttemptState.FAILED
        assert att.cost_bound_violated is True
        assert att.reserved_budget_usd == pytest.approx(0.0)
        assert att.recorded_spend_usd == pytest.approx(1.0)
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Further attempt on same plan is blocked until new authorisation.
        retry_int = svc.retry_materialisation(ids["carol"], plan_id=p_tight.plan_id, reason="retry")
        assert retry_int.authorisation_id == intent.authorisation_id
        with pytest.raises(CostBoundViolationError, match="unresolved cost-bound violation"):
            svc.run_materialisation_for_intent(
                ids["exec"], intent_id=retry_int.intent_id, chunk_size=2
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Extending budget beyond the overrun unblocks retry cleanly.
        svc.authorise_budget_extension(
            ids["bob"], plan_id=p_tight.plan_id, additional_budget_usd=2.0, reason="cover overrun"
        )
        retry_int_2 = svc.retry_materialisation(
            ids["carol"], plan_id=p_tight.plan_id, reason="retry after auth"
        )
        att2 = svc.run_materialisation_for_intent(
            ids["exec"], intent_id=retry_int_2.intent_id, chunk_size=5
        )
        assert att2.state == AttemptState.SUCCEEDED
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_b_boundary_failures_idempotent_settlement_and_reconciliation(tmp_path: Path) -> None:
    """Verify failures before/after persistence, before/after settlement, and reconciliation."""
    svc, contract = _published_with_new_records(tmp_path, n_new=5)
    day = date.today().isoformat()

    def _ok_prod(payload: dict[str, Any], release: ResolvedRelease) -> InferenceResult:
        return classify_text(
            text=str(payload["text"]),
            language=str(payload["language"]),
            prompt_text=release.prompt_text,
            config=release.inference_config,
        )

    try:
        # 1. Failure BEFORE result persistence (write_results raises): all 5 calls confirmed.
        with mock.patch.object(
            pipeline_mod, "write_results", side_effect=RuntimeError("dp write failed")
        ):
            with pytest.raises(RuntimeError, match="dp write failed"):
                run_production_batch(
                    svc.dp_conn,
                    transformation_id=contract.transformation_id,
                    classify_fn=_ok_prod,
                    chunk_size=5,
                    spend_date=day,
                )
        spend_after_write_fail = duckdb_dp.get_daily_production_spend_dp(
            svc.dp_conn, contract.transformation_id, day
        )
        assert spend_after_write_fail > 0.0

        # 2. Failure AFTER result persistence BEFORE accounting settlement (settle raises DB err):
        # outer finalizer converts unsettled reservation conservatively to uncertain_spend.
        with mock.patch.object(
            duckdb_dp,
            "settle_production_chunk_budget",
            side_effect=RuntimeError("settlement db timeout"),
        ):
            with pytest.raises(RuntimeError, match="settlement db timeout"):
                run_production_batch(
                    svc.dp_conn,
                    transformation_id=contract.transformation_id,
                    classify_fn=_ok_prod,
                    chunk_size=5,
                    spend_date=day,
                )
        spend_after_settle_fail = duckdb_dp.get_daily_production_spend_dp(
            svc.dp_conn, contract.transformation_id, day
        )
        assert spend_after_settle_fail > spend_after_write_fail
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # 3. Direct idempotent settlement and downward reconciliation with provider evidence.
        run_id = "prod_reconcile_check"
        duckdb_dp.create_production_run(
            svc.dp_conn,
            run_id=run_id,
            transformation_id=contract.transformation_id,
            release_id="rel_x",
            spend_date="2026-12-20",
        )
        assert duckdb_dp.reserve_production_chunk_budget(
            svc.dp_conn,
            run_id=run_id,
            transformation_id=contract.transformation_id,
            spend_date="2026-12-20",
            chunk_reserve_usd=0.02,
            max_cost_per_run=1.0,
            max_daily_cost=1.0,
        )
        duckdb_dp.settle_production_chunk_budget(
            svc.dp_conn,
            run_id=run_id,
            released_reserve_usd=0.02,
            actual_chunk_spend_usd=0.003,
            uncertain_spend_usd=0.005,
            settlement_key="c0",
        )
        # Replay exact same settlement_key -> idempotent no-op.
        duckdb_dp.settle_production_chunk_budget(
            svc.dp_conn,
            run_id=run_id,
            released_reserve_usd=0.02,
            actual_chunk_spend_usd=0.003,
            uncertain_spend_usd=0.005,
            settlement_key="c0",
        )
        assert duckdb_dp.get_daily_production_spend_dp(
            svc.dp_conn, contract.transformation_id, "2026-12-20"
        ) == pytest.approx(0.008)

        # Reconcile with verified provider usage ($0.003 + $0.001 = $0.004 total), then replay.
        duckdb_dp.reconcile_production_uncertain_spend(
            svc.dp_conn,
            run_id=run_id,
            settlement_key="c0",
            verified_total_chunk_spend_usd=0.004,
        )
        duckdb_dp.reconcile_production_uncertain_spend(
            svc.dp_conn,
            run_id=run_id,
            settlement_key="c0",
            verified_total_chunk_spend_usd=0.004,
        )
        assert duckdb_dp.get_daily_production_spend_dp(
            svc.dp_conn, contract.transformation_id, "2026-12-20"
        ) == pytest.approx(0.004)
        events = svc.dp_conn.execute(
            "SELECT event_type, confirmed_spend_micros, uncertain_spend_micros "
            "FROM chunk_events WHERE owner_id = ? ORDER BY event_type",
            [run_id],
        ).fetchall()
        assert events == [("SETTLED", 3000, 5000), ("VERIFIED", 4000, 0)]
    finally:
        svc.close()


def test_b_concurrent_chunk_reservations_and_fixed_point_micros(tmp_path: Path) -> None:
    """Concurrent SQLite chunk reservations cannot overshoot exact micro-USD budget."""
    svc, contract, ids, manifest, evidence, _ = _submitted(tmp_path)
    d2 = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=UPDATED_PROMPT + "\n# concurrent reserve",
        inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
    )
    # Decimal avoids IEEE-754 float noise (0.1 + 0.2) while float rounds up conservatively.
    assert usd_to_micros_ceil(Decimal("0.1") + Decimal("0.2")) == 300_000
    assert usd_to_micros_ceil(0.1 + 0.2) == 300_001
    assert micros_to_usd(300_000) == pytest.approx(0.3)
    m2, ev2, p2 = svc.submit_manifest_and_plan(
        ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=0.30
    )
    _, intent = svc.approve_manifest(
        ids["bob"],
        release_id=m2.release_id,
        plan_id=p2.plan_id,
        evidence_id=ev2.evidence_id,
        reason="concurrent reserve",
    )
    att = ExecutionAttempt(
        attempt_id="att_conc_res",
        execution_plan_id=p2.plan_id,
        execution_intent_id=intent.intent_id,
        transformation_id=contract.transformation_id,
        release_id=m2.release_id,
        started_at=utc_now(),
    )
    ok_init, _ = sqlite_cp.create_attempt_and_reserve_budget(svc.cp_conn, att, reserve_usd=0.0)
    assert ok_init is True
    cp_path = tmp_path / "cp.sqlite"
    svc.close()

    barrier = threading.Barrier(2)

    def _try_reserve() -> bool:
        c = sqlite_cp.connect_cp(cp_path)
        try:
            barrier.wait(timeout=10)
            ok, _ = sqlite_cp.reserve_additional_chunk_budget(
                c,
                attempt_id="att_conc_res",
                execution_plan_id=p2.plan_id,
                chunk_reserve_usd=0.20,
            )
            return ok
        finally:
            c.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_try_reserve)
        f2 = pool.submit(_try_reserve)
        results = [f1.result(), f2.result()]

    assert sorted(results) == [False, True]
    c_chk = sqlite_cp.connect_cp(cp_path)
    try:
        total, used, rem = sqlite_cp.get_plan_budget_summary(c_chk, p2.plan_id)
        assert total == pytest.approx(0.30)
        assert used == pytest.approx(0.20)
        assert rem == pytest.approx(0.10)
    finally:
        c_chk.close()


# ---------------------------------------------------------------------------
# Recoverable two-transaction submission & acceptance evaluation (§3.2)
# ---------------------------------------------------------------------------


def test_s_two_tx_submission_runs_outside_db_tx_and_recovers_failures(tmp_path: Path) -> None:  # noqa: PLR0915
    """Verify Tx1 -> external inference (non-tx) -> Tx2 + recovery before/during/after."""
    contract = TransformationContract.from_yaml(ROOT / "contracts" / "customer_sentiment.yaml")
    ids = local_identities()
    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=ROOT / "datasets",
    )
    try:
        svc.register_contract(ids["carol"], contract)
        svc.seed_source_data(
            ids["carol"], load_source_jsonl(ROOT / "datasets" / "source_conversations.jsonl")
        )
        draft = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
        )

        # Publish gen 1 baseline first so resubmissions have a base_release_id.
        d_base = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=INITIAL_PROMPT,
            inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
        )
        m1, ev1, p1 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d_base.draft_id, authorised_budget_usd=5.0
        )
        _, i1 = svc.approve_manifest(
            ids["bob"],
            release_id=m1.release_id,
            plan_id=p1.plan_id,
            evidence_id=ev1.evidence_id,
            reason="baseline",
        )
        att1 = svc.run_materialisation_for_intent(ids["exec"], intent_id=i1.intent_id)
        svc.publish_attempt(ids["carol"], attempt_id=att1.attempt_id)

        # Raise right after Tx1 before inference starts (via baseline evidence lookup).
        with mock.patch.object(
            sqlite_cp,
            "get_comparable_acceptance_evidence",
            side_effect=RuntimeError("pre-inference failure"),
        ):
            with pytest.raises(RuntimeError, match="pre-inference failure"):
                svc.submit_manifest_and_plan(
                    ids["alice"], draft_id=draft.draft_id, authorised_budget_usd=5.0
                )

        # Candidate is SUBMITTED from Tx1, 0 spend on intent, 0 rate-limit burn, not approvable.
        rel_id = sqlite_cp.list_manifests(svc.cp_conn, contract.transformation_id)[0].release_id
        intents_pre = sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, rel_id)
        assert len(intents_pre) == 1
        assert intents_pre[0].status == "FAILED"
        assert intents_pre[0].confirmed_spend_usd == pytest.approx(0.0)
        assert intents_pre[0].uncertain_spend_usd == pytest.approx(0.0)
        with pytest.raises(ValidationPolicyError, match="Acceptance evidence"):
            plan_pre = sqlite_cp.get_plan_for_release(svc.cp_conn, rel_id)
            assert plan_pre is not None
            svc.approve_manifest(
                ids["bob"],
                release_id=rel_id,
                plan_id=plan_pre.plan_id,
                evidence_id="ev_nonexistent",
                reason="must fail without evidence",
            )

        # 2. Failure DURING inference (4th call raises — Regression B for acceptance).
        calls = {"n": 0, "usd": 0.0, "saw_open_tx": False}

        def _flaky_acc(
            text: str, language: str, prompt_text: str, config: InferenceConfig
        ) -> InferenceResult:
            if svc.cp_conn.in_transaction:
                calls["saw_open_tx"] = True
            calls["n"] += 1
            if calls["n"] == 4:
                raise RuntimeError("acceptance provider timeout")
            res = classify_text(
                text=text, language=language, prompt_text=prompt_text, config=config
            )
            calls["usd"] += res.cost_usd
            return res

        with pytest.raises(RuntimeError, match="acceptance provider timeout"):
            svc.submit_manifest_and_plan(
                ids["alice"],
                draft_id=draft.draft_id,
                authorised_budget_usd=5.0,
                classify_fn=_flaky_acc,
            )
        assert calls["saw_open_tx"] is False
        intents_mid = sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, rel_id)
        assert len(intents_mid) == 2
        assert intents_mid[0].status == "FAILED"
        assert intents_mid[0].confirmed_spend_usd == pytest.approx(calls["usd"])
        assert intents_mid[0].uncertain_spend_usd > 0.0
        assert intents_mid[0].reserved_budget_usd == pytest.approx(0.0)
        assert sqlite_cp.get_latest_acceptance_evidence(svc.cp_conn, rel_id) is None

        # 3. Failure AFTER inference BEFORE evidence persistence (Tx2 rolls back completely).
        calls_tx2 = {"usd": 0.0, "saw_open_tx": False}

        def _ok_track(
            text: str, language: str, prompt_text: str, config: InferenceConfig
        ) -> InferenceResult:
            if svc.cp_conn.in_transaction:
                calls_tx2["saw_open_tx"] = True
            res = classify_text(
                text=text, language=language, prompt_text=prompt_text, config=config
            )
            calls_tx2["usd"] += res.cost_usd
            return res

        with mock.patch.object(
            sqlite_cp, "save_acceptance_evidence", side_effect=RuntimeError("tx2 evidence db error")
        ):
            with pytest.raises(RuntimeError, match="tx2 evidence db error"):
                svc.submit_manifest_and_plan(
                    ids["alice"],
                    draft_id=draft.draft_id,
                    authorised_budget_usd=5.0,
                    classify_fn=_ok_track,
                )
        assert calls_tx2["saw_open_tx"] is False
        assert sqlite_cp.get_latest_acceptance_evidence(svc.cp_conn, rel_id) is None
        intents_after_tx2 = sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, rel_id)
        assert len(intents_after_tx2) == 3
        assert intents_after_tx2[0].status == "FAILED"
        assert intents_after_tx2[0].confirmed_spend_usd == pytest.approx(calls_tx2["usd"])
        assert intents_after_tx2[0].uncertain_spend_usd == pytest.approx(0.0)

        # 4. Clean recovery reuses the exact same manifest and execution plan with zero duplicates.
        manifest, ev, plan = svc.submit_manifest_and_plan(
            ids["alice"],
            draft_id=draft.draft_id,
            authorised_budget_usd=5.0,
            classify_fn=_ok_track,
        )
        assert manifest.release_id == rel_id
        assert plan.plan_id == plan_pre.plan_id
        intents_done = sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, rel_id)
        assert intents_done[0].status == "COMPLETED"
        assert intents_done[0].evidence_id == ev.evidence_id
        assert len(sqlite_cp.list_manifests(svc.cp_conn, contract.transformation_id)) == 2
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_s_acceptance_overrun_records_actual_spend_and_blocks_approval(tmp_path: Path) -> None:
    """Regression C for acceptance: overrun records actual spend and blocks approval."""
    svc, contract, ids, manifest, evidence, plan = _submitted(tmp_path)
    draft_ov = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=UPDATED_PROMPT + "\n# acc overrun",
        inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
    )

    def _overpriced_acc(
        text: str, language: str, prompt_text: str, config: InferenceConfig
    ) -> InferenceResult:
        return InferenceResult(
            output=SentimentOutput(sentiment=SentimentLabel.NEUTRAL, explanation="ok"),
            error_code=None,
            prompt_tokens=100,
            completion_tokens=20,
            cost_usd=0.50,
            latency_ms=1.0,
        )

    try:
        with pytest.raises(CostBoundViolationError, match="Acceptance inference spend"):
            svc.submit_manifest_and_plan(
                ids["alice"],
                draft_id=draft_ov.draft_id,
                authorised_budget_usd=5.0,
                classify_fn=_overpriced_acc,
            )
        manifests = sqlite_cp.list_manifests(svc.cp_conn, contract.transformation_id)
        ov_rel = [m for m in manifests if m.release_id != manifest.release_id][0]
        intents = sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, ov_rel.release_id)
        assert len(intents) == 1
        assert intents[0].status == "FAILED"
        assert intents[0].cost_bound_violated is True
        assert intents[0].confirmed_spend_usd == pytest.approx(7.0)
        assert sqlite_cp.get_latest_acceptance_evidence(svc.cp_conn, ov_rel.release_id) is None

        ov_plan = sqlite_cp.get_plan_for_release(svc.cp_conn, ov_rel.release_id)
        assert ov_plan is not None
        with pytest.raises(ValidationPolicyError):
            svc.approve_manifest(
                ids["bob"],
                release_id=ov_rel.release_id,
                plan_id=ov_plan.plan_id,
                evidence_id="ev_missing",
                reason="must refuse",
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_s_content_addressed_resubmission_after_generation_advances(tmp_path: Path) -> None:
    """Stale unpublished content-addressed manifest can be resubmitted with a fresh plan."""
    contract = TransformationContract.from_yaml(ROOT / "contracts" / "customer_sentiment.yaml")
    ids = local_identities()
    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=ROOT / "datasets",
    )
    try:
        svc.register_contract(ids["carol"], contract)
        svc.seed_source_data(
            ids["carol"], load_source_jsonl(ROOT / "datasets" / "source_conversations.jsonl")
        )
        # Candidate B submitted at generation=0.
        d_cand = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
        )
        m_cand, ev_old, plan_old = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d_cand.draft_id, authorised_budget_usd=5.0
        )
        assert plan_old.expected_publication_generation == 0

        # Meanwhile baseline A publishes -> generation moves to 1, making plan_old stale.
        d_base = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=INITIAL_PROMPT,
            inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
        )
        m1, ev1, p1 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d_base.draft_id, authorised_budget_usd=5.0
        )
        _, i1 = svc.approve_manifest(
            ids["bob"],
            release_id=m1.release_id,
            plan_id=p1.plan_id,
            evidence_id=ev1.evidence_id,
            reason="publish gen 1",
        )
        att1 = svc.run_materialisation_for_intent(ids["exec"], intent_id=i1.intent_id)
        svc.publish_attempt(ids["carol"], attempt_id=att1.attempt_id)

        with pytest.raises(StateTransitionError, match="Stale plan"):
            svc.approve_manifest(
                ids["bob"],
                release_id=m_cand.release_id,
                plan_id=plan_old.plan_id,
                evidence_id=ev_old.evidence_id,
                reason="stale",
            )

        # Resubmit same content-addressed candidate -> same release_id, new plan for gen=1!
        m_resub, ev_new, plan_new = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d_cand.draft_id, authorised_budget_usd=5.0
        )
        assert m_resub.release_id == m_cand.release_id
        assert plan_new.plan_id != plan_old.plan_id
        assert plan_new.expected_publication_generation == 1

        _, i_new = svc.approve_manifest(
            ids["bob"],
            release_id=m_resub.release_id,
            plan_id=plan_new.plan_id,
            evidence_id=ev_new.evidence_id,
            reason="approve resubmitted candidate",
        )
        att_new = svc.run_materialisation_for_intent(ids["exec"], intent_id=i_new.intent_id)
        pub2 = svc.publish_attempt(ids["carol"], attempt_id=att_new.attempt_id)
        assert pub2.generation == 2
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_s_concurrent_submissions_enforce_atomic_rate_limit(tmp_path: Path) -> None:
    """Two concurrent submissions against max_runs=1 allow at most one without orphans."""
    contract = TransformationContract.from_yaml(
        ROOT / "contracts" / "customer_sentiment.yaml"
    ).model_copy(update={"acceptance_rate_limit": AcceptanceRateLimit(max_runs=1, window_hours=24)})
    ids = local_identities()
    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=ROOT / "datasets",
    )
    svc.register_contract(ids["carol"], contract)
    svc.seed_source_data(
        ids["carol"], load_source_jsonl(ROOT / "datasets" / "source_conversations.jsonl")
    )
    d1 = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=INITIAL_PROMPT,
        inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
    )
    d2 = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=UPDATED_PROMPT,
        inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
    )
    cp_path = tmp_path / "cp.sqlite"
    dp_path = tmp_path / "dp.duckdb"
    svc.close()

    dp_shared = duckdb_dp.connect_dp(dp_path)
    barrier = threading.Barrier(2)

    def _submit(draft_id: str) -> str:
        s = SemanticOpsService(
            cp_db_path=cp_path,
            dp_db_path=dp_path,
            datasets_dir=ROOT / "datasets",
            dp_conn=dp_shared.cursor(),
            owns_dp_conn=True,
        )
        try:
            barrier.wait(timeout=10)
            s.submit_manifest_and_plan(ids["alice"], draft_id=draft_id, authorised_budget_usd=5.0)
            return "OK"
        except ValidationPolicyError as exc:
            if "rate limit" in str(exc).lower():
                return "RATE_LIMITED"
            raise
        finally:
            s.close()

    cp_chk = None
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_submit, d1.draft_id)
            f2 = pool.submit(_submit, d2.draft_id)
            outcomes = sorted([f1.result(), f2.result()])

        assert outcomes == ["OK", "RATE_LIMITED"]
        cp_chk = sqlite_cp.connect_cp(cp_path)
        assert len(sqlite_cp.list_manifests(cp_chk, contract.transformation_id)) == 1
        assert_invariants(cp_chk, dp_shared, contract)
    finally:
        if cp_chk is not None:
            cp_chk.close()
        dp_shared.close()


def test_s_acceptance_process_crash_systemexit_reclaims_lease_and_recovers(
    tmp_path: Path,
) -> None:
    """Process kill (SystemExit) mid-acceptance leaves lease reclaimable upon expiry."""
    contract = TransformationContract.from_yaml(ROOT / "contracts" / "customer_sentiment.yaml")
    ids = local_identities()
    cp_path = tmp_path / "cp.sqlite"
    dp_path = tmp_path / "dp.duckdb"

    svc = SemanticOpsService(
        cp_db_path=cp_path,
        dp_db_path=dp_path,
        datasets_dir=ROOT / "datasets",
        acceptance_lease_seconds=0.05,
    )
    svc.register_contract(ids["carol"], contract)
    svc.seed_source_data(
        ids["carol"], load_source_jsonl(ROOT / "datasets" / "source_conversations.jsonl")
    )
    draft = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=INITIAL_PROMPT,
        inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
    )
    calls = {"n": 0}

    def crash_on_3(
        text: str, language: str, prompt_text: str, config: InferenceConfig
    ) -> InferenceResult:
        calls["n"] += 1
        if calls["n"] == 3:
            raise SystemExit(1)
        return classify_text(text=text, language=language, prompt_text=prompt_text, config=config)

    try:
        with pytest.raises(SystemExit):
            svc.submit_manifest_and_plan(
                ids["alice"],
                draft_id=draft.draft_id,
                authorised_budget_usd=5.0,
                classify_fn=crash_on_3,
            )
    finally:
        svc.close()

    # Wait briefly past the 50ms lease expiry, then simulate service restart and resubmission.
    time.sleep(0.08)
    svc2 = SemanticOpsService(
        cp_db_path=cp_path,
        dp_db_path=dp_path,
        datasets_dir=ROOT / "datasets",
    )
    try:
        manifests = sqlite_cp.list_manifests(svc2.cp_conn, contract.transformation_id)
        assert len(manifests) == 1
        rel_id = manifests[0].release_id
        before = sqlite_cp.list_acceptance_evaluation_intents(svc2.cp_conn, rel_id)
        assert len(before) == 1 and before[0].status == "RUNNING"
        prior_reserve = before[0].reserved_budget_usd
        assert prior_reserve > 0.0

        # Active-lease check with a future non-expired intent: verify active leases still block.
        m_resub, ev_resub, plan_resub = svc2.submit_manifest_and_plan(
            ids["alice"],
            draft_id=draft.draft_id,
            authorised_budget_usd=5.0,
        )
        assert m_resub.release_id == rel_id
        assert ev_resub.gate_passed is True

        after = sqlite_cp.list_acceptance_evaluation_intents(svc2.cp_conn, rel_id)
        assert len(after) == 2
        failed_old = next(i for i in after if i.eval_intent_id == before[0].eval_intent_id)
        assert failed_old.status == "FAILED"
        assert failed_old.reserved_budget_usd == 0.0
        assert failed_old.uncertain_spend_usd == pytest.approx(prior_reserve)

        completed_new = next(i for i in after if i.eval_intent_id != before[0].eval_intent_id)
        assert completed_new.status == "COMPLETED"
        assert completed_new.evidence_id == ev_resub.evidence_id

        _, intent = svc2.approve_manifest(
            ids["bob"],
            release_id=m_resub.release_id,
            plan_id=plan_resub.plan_id,
            evidence_id=ev_resub.evidence_id,
            reason="Approve recovered submission after SystemExit crash",
        )
        att = svc2.run_materialisation_for_intent(ids["exec"], intent_id=intent.intent_id)
        pub = svc2.publish_attempt(ids["carol"], attempt_id=att.attempt_id)
        assert pub.generation == 1
        assert_invariants(svc2.cp_conn, svc2.dp_conn, contract)
    finally:
        svc2.close()


def test_s_acceptance_active_lease_blocks_and_stale_runner_is_fenced(tmp_path: Path) -> None:
    """While acceptance lease is active, duplicate submission is rejected; expired runner fenced."""
    contract = TransformationContract.from_yaml(ROOT / "contracts" / "customer_sentiment.yaml")
    ids = local_identities()
    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=ROOT / "datasets",
        acceptance_lease_seconds=300.0,
    )
    try:
        svc.register_contract(ids["carol"], contract)
        svc.seed_source_data(
            ids["carol"], load_source_jsonl(ROOT / "datasets" / "source_conversations.jsonl")
        )
        draft = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=INITIAL_PROMPT,
            inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
        )
        # Crash with BaseException so RUNNING intent keeps an active 300s lease.
        calls = {"n": 0}

        def crash_on_2(
            text: str, language: str, prompt_text: str, config: InferenceConfig
        ) -> InferenceResult:
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt("simulated kill")
            return classify_text(
                text=text, language=language, prompt_text=prompt_text, config=config
            )

        with pytest.raises(KeyboardInterrupt):
            svc.submit_manifest_and_plan(
                ids["alice"],
                draft_id=draft.draft_id,
                authorised_budget_usd=5.0,
                classify_fn=crash_on_2,
            )

        manifests = sqlite_cp.list_manifests(svc.cp_conn, contract.transformation_id)
        rel_id = manifests[0].release_id
        crashed_intent = sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, rel_id)[0]
        assert crashed_intent.status == "RUNNING"

        # Active lease prevents concurrent resubmission.
        with pytest.raises(StateTransitionError, match="already exists"):
            svc.submit_manifest_and_plan(
                ids["alice"], draft_id=draft.draft_id, authorised_budget_usd=5.0
            )

        # Operator reclaims once lease window elapses.
        reclaimed = svc.reclaim_expired_acceptance_intents(
            ids["carol"],
            release_id=rel_id,
            now=crashed_intent.created_at + timedelta(minutes=10),
        )
        assert reclaimed == 1

        # Old runner trying to complete or fail the reclaimed intent raises StaleOwnershipError.
        with pytest.raises(StaleOwnershipError):
            sqlite_cp.complete_acceptance_evaluation_intent(
                svc.cp_conn,
                crashed_intent.eval_intent_id,
                evidence_id="ev_stale",
                confirmed_spend_usd=0.001,
                expected_worker_id=crashed_intent.worker_id,
                expected_claim_generation=crashed_intent.claim_generation,
            )
        with pytest.raises(StaleOwnershipError):
            sqlite_cp.fail_acceptance_evaluation_intent(
                svc.cp_conn,
                crashed_intent.eval_intent_id,
                confirmed_spend_usd=0.001,
                uncertain_spend_usd=0.0,
                error_message="stale fail",
                expected_worker_id=crashed_intent.worker_id,
                expected_claim_generation=crashed_intent.claim_generation,
            )

        # Resubmission now succeeds cleanly.
        _, ev, _ = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=draft.draft_id, authorised_budget_usd=5.0
        )
        assert ev.gate_passed is True
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()
