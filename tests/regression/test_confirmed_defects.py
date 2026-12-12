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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import semanticops.pipeline as pipeline_mod
from semanticops.cli import UPDATED_PROMPT
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    ActorContext,
    AttemptState,
    CostBoundViolationError,
    ExecutionAttempt,
    InferenceConfig,
    ManifestState,
    Role,
    SentimentLabel,
    SentimentOutput,
    StateTransitionError,
    TransformationContract,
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
        assert len(approved_audits_after) == 1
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
        cp_local = sqlite_cp.connect_cp(cp_path)
        dp_cursor = dp_shared.cursor()
        service = SemanticOpsService.__new__(SemanticOpsService)
        service.cp_conn = cp_local
        service.dp_conn = dp_cursor
        service.datasets_dir = ROOT / "datasets"
        service.mlflow_dir = None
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
            cp_local.close()
            dp_cursor.close()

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


def test_b_production_partial_spend_is_accounted(tmp_path: Path) -> None:
    svc, contract = _published_with_new_records(tmp_path)
    spent = {"calls": 0, "usd": 0.0}

    def flaky(payload: dict[str, Any], release: ResolvedRelease) -> InferenceResult:
        spent["calls"] += 1
        if spent["calls"] == 4:
            raise RuntimeError("provider timeout")
        res = classify_text(
            text=str(payload["text"]),
            language=str(payload["language"]),
            prompt_text=release.prompt_text,
            config=release.inference_config,
        )
        spent["usd"] += res.cost_usd
        return res

    try:
        day = date.today().isoformat()
        with pytest.raises(RuntimeError, match="provider timeout"):
            run_production_batch(
                svc.dp_conn,
                transformation_id=contract.transformation_id,
                classify_fn=flaky,
                spend_date=day,
            )
        assert spent["usd"] > 0
        accounted = duckdb_dp.get_daily_production_spend_dp(
            svc.dp_conn, contract.transformation_id, day
        )
        # Confirmed plus conservatively accounted spend must cover what was actually incurred.
        assert accounted >= spent["usd"] - 1e-9, (accounted, spent["usd"])
        row = svc.dp_conn.execute(
            "SELECT reserved_budget_usd, recorded_spend_usd, uncertain_spend_usd, status "
            "FROM production_runs WHERE spend_date = ?",
            [day],
        ).fetchone()
        assert row is not None
        assert float(row[0]) == pytest.approx(0.0)
        assert float(row[1]) >= spent["usd"] - 1e-9
        assert float(row[2]) > 0.0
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
