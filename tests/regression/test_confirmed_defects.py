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
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from semanticops.cli import UPDATED_PROMPT
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    ActorContext,
    InferenceConfig,
    ManifestState,
    Role,
    StateTransitionError,
    TransformationContract,
    local_identities,
)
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


@pytest.mark.xfail(
    strict=True, reason="Confirmed defect: failed run zeroes reservation, drops spend"
)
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
    finally:
        svc.close()


@pytest.mark.xfail(
    strict=True, reason="Confirmed defect: failed attempt zeroes reservation, drops spend"
)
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
        _, used, _ = sqlite_cp.get_plan_budget_summary(svc.cp_conn, plan.plan_id)
        assert used >= spent["usd"] - 1e-9, (used, spent["usd"])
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
        with pytest.raises(Exception):  # noqa: B017 - the violation must surface, type is the fix's choice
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
    finally:
        svc.close()
