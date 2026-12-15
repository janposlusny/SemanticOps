"""Defects that need real races, storage failures or an independent record of spend."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from typing import Any
from unittest.mock import Mock

import duckdb
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from semanticops.cli import DEMO_DATA, INITIAL_PROMPT, UPDATED_PROMPT
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    AcceptanceRateLimit,
    ActorContext,
    AttemptState,
    CostBoundViolationError,
    ExecutionAttempt,
    ManifestState,
    StaleOwnershipError,
    StateTransitionError,
    ValidationPolicyError,
    utc_now,
)
from semanticops.inference.fake import InferenceResult
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.pipeline import run_production_batch
from semanticops.services.worker import ExecutionWorker
from semanticops.services.workflow import SemanticOpsService, load_eval_dataset
from tests.support import (
    ACTORS,
    CONTRACT,
    REPLY,
    TID,
    approved,
    claim,
    draft,
    open_service,
    publish,
    workspace,
)

OVERPRICED = replace(REPLY, cost_usd=0.50)
EXAMPLES = 30 if os.getenv("CI") else 5
ACCEPTANCE_SIZE = len(load_eval_dataset(DEMO_DATA / "acceptance.jsonl"))
CHUNK_EVENTS = Path(__file__).with_name("chunk_events.sql").read_text()


@pytest.fixture
def svc(tmp_path: Path) -> Iterator[SemanticOpsService]:
    with workspace(tmp_path) as service:
        yield service


@pytest.mark.parametrize(
    "fault",
    [
        "AFTER UPDATE ON manifests",
        "BEFORE INSERT ON authorisations",
        "AFTER INSERT ON authorisations",
        "AFTER INSERT ON intents",
        "AFTER INSERT ON audit_events",
    ],
)
def test_approval_is_atomic_and_replayable(
    svc: SemanticOpsService, tmp_path: Path, fault: str
) -> None:
    manifest, evidence, plan = svc.submit_manifest_and_plan(
        ACTORS["alice"], draft_id=draft(svc), authorised_budget_usd=5
    )
    approve = partial(
        SemanticOpsService.approve_manifest,
        actor=ACTORS["bob"],
        release_id=manifest.release_id,
        plan_id=plan.plan_id,
        evidence_id=evidence.evidence_id,
    )
    with closing(open_service(tmp_path, svc)) as writer:
        trigger = Path(__file__).with_name("fail_approval.sql").read_text()
        writer.cp_conn.execute(trigger.format(fault=fault))
        with pytest.raises(sqlite3.IntegrityError, match="injected approval failure"):
            approve(writer, reason="first attempt")
        assert not writer.cp_conn.in_transaction

    cp = svc.cp_conn
    assert sqlite_cp.get_manifest(cp, manifest.release_id).state == ManifestState.SUBMITTED
    assert sqlite_cp.get_authorisation_for_plan(cp, plan.plan_id) is None
    assert sqlite_cp.list_execution_intents(cp, TID) == []
    assert all(e.event_type != "MANIFEST_APPROVED" for e in sqlite_cp.list_audit_events(cp, TID))

    auth, intent = approve(svc, reason="retry")
    assert approve(svc, reason="replay") == (auth, intent)
    assert sqlite_cp.get_manifest(cp, manifest.release_id).state == ManifestState.APPROVED
    assert sqlite_cp.get_authorisation_for_plan(cp, plan.plan_id) == auth
    assert sqlite_cp.list_execution_intents(cp, TID) == [intent]
    [event] = [
        e for e in sqlite_cp.list_audit_events(cp, TID) if e.event_type == "MANIFEST_APPROVED"
    ]
    assert event.object_id == manifest.release_id
    assert event.event_id and event.actor_user_id == ACTORS["bob"].user_id
    assert event.actor_email == ACTORS["bob"].email
    assert event.acting_principal != event.actor_user_id
    assert auth.authorisation_id in event.details_json


def test_concurrent_approvals_have_one_winner(svc: SemanticOpsService, tmp_path: Path) -> None:
    manifest, evidence, plan = svc.submit_manifest_and_plan(
        ACTORS["alice"], draft_id=draft(svc), authorised_budget_usd=5
    )
    reviewers = [
        ACTORS["bob"],
        ACTORS["bob"].model_copy(update={"user_id": "bob2", "email": "bob2@company.example"}),
    ]
    barrier = Barrier(2, timeout=10)

    def approve(actor: ActorContext) -> bool:
        with closing(open_service(tmp_path, svc)) as writer:
            barrier.wait()
            try:
                writer.approve_manifest(
                    actor,
                    release_id=manifest.release_id,
                    plan_id=plan.plan_id,
                    evidence_id=evidence.evidence_id,
                    reason="reviewed",
                )
            except StateTransitionError:
                return False
            return True

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(approve, reviewers)) == 1
    [intent] = sqlite_cp.list_execution_intents(svc.cp_conn, TID)
    sql = Path(__file__).with_name("plan_authorisations.sql").read_text()
    assert svc.cp_conn.execute(sql, (plan.plan_id,)).fetchall() == [(intent.authorisation_id,)]


def test_concurrent_submissions_share_one_rate_limit_slot(tmp_path: Path) -> None:
    limit = AcceptanceRateLimit(max_runs=1, window_hours=24)
    barrier = Barrier(2, timeout=10)
    with workspace(tmp_path, CONTRACT.model_copy(update={"acceptance_rate_limit": limit})) as svc:
        drafts = [draft(svc, prompt) for prompt in (INITIAL_PROMPT, UPDATED_PROMPT)]

        def submit(draft_id: str) -> bool:
            with closing(open_service(tmp_path, svc)) as writer:
                barrier.wait()
                try:
                    writer.submit_manifest_and_plan(
                        ACTORS["alice"], draft_id=draft_id, authorised_budget_usd=5
                    )
                except ValidationPolicyError as exc:
                    assert "rate limit" in str(exc)
                    return False
                return True

        with ThreadPoolExecutor(2) as pool:
            assert sum(pool.map(submit, drafts)) == 1
        assert len(sqlite_cp.list_manifests(svc.cp_conn, TID)) == 1


def test_concurrent_reservations_cannot_overspend(svc: SemanticOpsService, tmp_path: Path) -> None:
    intent = approved(svc, budget=0.30)
    plan = intent.execution_plan_id
    attempt = ExecutionAttempt(
        attempt_id="race",
        execution_plan_id=plan,
        execution_intent_id=intent.intent_id,
        transformation_id=TID,
        release_id=intent.release_id,
        started_at=utc_now(),
    )
    assert sqlite_cp.create_attempt_and_reserve_budget(svc.cp_conn, attempt, reserve_usd=0)[0]
    barrier = Barrier(2, timeout=10)

    def reserve(amount: float) -> bool:
        with closing(sqlite_cp.connect_cp(tmp_path / "cp.sqlite")) as cp:
            barrier.wait()
            return sqlite_cp.reserve_additional_chunk_budget(
                cp, attempt_id=attempt.attempt_id, execution_plan_id=plan, chunk_reserve_usd=amount
            )[0]

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(reserve, [0.20, 0.20])) == 1
    assert sqlite_cp.get_plan_budget_summary(svc.cp_conn, plan) == (0.30, 0.20, 0.10)


def _timeout(charges: list[int]) -> Mock:
    """Return one receipt per successful call, then time out. Charges are in micro-USD."""
    replies = [replace(REPLY, cost_usd=cost / 1e6) for cost in charges]
    return Mock(side_effect=[*replies, TimeoutError("provider timeout")])


def _production_run(svc: SemanticOpsService) -> dict[str, Any]:
    with svc.dp_conn.cursor() as reader:
        [(run_id,)] = reader.table("production_runs").project("run_id").fetchall()
        return duckdb_dp.get_production_run(reader, run_id)


@settings(max_examples=EXAMPLES, deadline=None)
@given(
    rollback=st.booleans(),
    charges=st.lists(st.integers(0, 1000), max_size=7),
    receipt=st.integers(0, 1000),
)
@example(rollback=True, charges=[590, 590, 590], receipt=0)
@example(rollback=False, charges=[590, 590, 590], receipt=1)
@example(rollback=True, charges=[500] * 6, receipt=300)
def test_timeout_preserves_spend_across_chunks(
    rollback: bool, charges: list[int], receipt: int
) -> None:
    with TemporaryDirectory() as folder, workspace(Path(folder)) as svc:
        release = publish(svc, arrivals=8)
        dp = svc.dp_conn
        provider = _timeout(charges)
        with pytest.raises(TimeoutError):
            if rollback:
                svc.rollback_to_release(
                    ACTORS["bob"],
                    transformation_id=TID,
                    target_release_id=release,
                    expected_generation=1,
                    reason="rollback",
                    classify_fn=provider,
                )
            else:
                run_production_batch(dp, transformation_id=TID, classify_fn=provider)
        assert provider.call_count == len(charges) + 1
        assert duckdb_dp.get_current_generation(dp, TID) == 1
        run = _production_run(svc)
        assert run["status"] == "FAILED" and run["reserved_budget_micros"] == 0
        assert run["confirmed_spend_micros"] == sum(charges)
        uncertain = run["uncertain_spend_micros"]
        assert uncertain > 0
        daily = partial(duckdb_dp.get_daily_production_spend_dp, dp, TID, run["spend_date"])
        assert daily() == (sum(charges) + uncertain) / 1e6

        # Replay the failed chunk, then reconcile it twice. Earlier chunks stay charged.
        run_id = run["run_id"]
        [event] = dp.execute(CHUNK_EVENTS, (run_id,)).fetchall()
        key, kind, reserve, confirmed, held = event
        assert kind == "SETTLED" and held == uncertain
        duckdb_dp.settle_production_chunk_budget(
            dp,
            run_id=run_id,
            settlement_key=key,
            released_reserve_usd=reserve / 1e6,
            actual_chunk_spend_usd=confirmed / 1e6,
            uncertain_spend_usd=uncertain / 1e6,
        )
        assert daily() == (sum(charges) + uncertain) / 1e6
        for _ in range(2):
            duckdb_dp.reconcile_production_uncertain_spend(
                dp,
                run_id=run_id,
                settlement_key=key,
                verified_total_chunk_spend_usd=(confirmed + receipt) / 1e6,
            )
            assert daily() == (sum(charges) + receipt) / 1e6
        assert dp.execute(CHUNK_EVENTS, (run_id,)).fetchall() == [
            event,
            (key, "VERIFIED", reserve, confirmed + receipt, 0),
        ]


@settings(max_examples=EXAMPLES, deadline=None)
@given(charges=st.lists(st.integers(0, 1000), max_size=4))
@example(charges=[590, 590, 590])
def test_materialisation_timeout_holds_budget_until_verified(charges: list[int]) -> None:
    with TemporaryDirectory() as folder, workspace(Path(folder)) as svc:
        intent = approved(svc)
        plan, cp = intent.execution_plan_id, svc.cp_conn
        with pytest.raises(TimeoutError):
            svc.run_materialisation_for_intent(
                ACTORS["exec"],
                intent_id=intent.intent_id,
                classify_fn=_timeout(charges),
                **claim(svc, intent.intent_id),
            )
        attempt = sqlite_cp.get_latest_attempt_for_plan(cp, plan)
        assert attempt and attempt.state == AttemptState.FAILED
        assert attempt.reserved_budget_usd == 0 and attempt.uncertain_spend_usd > 0
        assert attempt.recorded_spend_usd == sum(charges) / 1e6
        total, used, remaining = sqlite_cp.get_plan_budget_summary(cp, plan)
        assert used == pytest.approx(attempt.recorded_spend_usd + attempt.uncertain_spend_usd)
        assert used <= attempt.estimated_cost_usd
        assert remaining == pytest.approx(total - used)
        retry = ExecutionAttempt(
            attempt_id="retry",
            execution_plan_id=plan,
            execution_intent_id=intent.intent_id,
            transformation_id=TID,
            release_id=intent.release_id,
            started_at=utc_now(),
        )
        assert not sqlite_cp.create_attempt_and_reserve_budget(
            cp, retry, reserve_usd=remaining + 0.000001
        )[0]
        [event] = cp.execute(CHUNK_EVENTS, (attempt.attempt_id,)).fetchall()
        key, kind, reserve, confirmed, held = event
        assert kind == "SETTLED" and confirmed == sum(charges)
        assert held / 1e6 == attempt.uncertain_spend_usd
        verified = (sum(charges) + 1) / 1e6
        for _ in range(2):
            sqlite_cp.reconcile_attempt_uncertain_spend(
                cp,
                attempt_id=attempt.attempt_id,
                settlement_key=key,
                verified_total_chunk_spend_usd=verified,
            )
            settled = sqlite_cp.get_execution_attempt(cp, attempt.attempt_id)
            assert settled.uncertain_spend_usd == 0 and settled.recorded_spend_usd == verified
            assert sqlite_cp.get_plan_budget_summary(cp, plan)[1] == verified
        assert cp.execute(CHUNK_EVENTS, (attempt.attempt_id,)).fetchall() == [
            event,
            (key, "VERIFIED", reserve, confirmed + 1, 0),
        ]


def test_production_overrun_blocks_further_calls_that_day(svc: SemanticOpsService) -> None:
    publish(svc, arrivals=3)
    provider = Mock(return_value=OVERPRICED)
    for _ in range(2):
        with pytest.raises(CostBoundViolationError):
            run_production_batch(
                svc.dp_conn,
                transformation_id=TID,
                classify_fn=provider,
                chunk_size=2,
                spend_date="2026-12-12",
            )
        assert provider.call_count == 2
        assert duckdb_dp.get_daily_production_spend_dp(svc.dp_conn, TID, "2026-12-12") == 1


@pytest.mark.parametrize("budget", [0.05, 2.0])  # The $1 charge must halt even with budget left.
def test_materialisation_overrun_requires_new_authorisation(
    svc: SemanticOpsService, budget: float
) -> None:
    intent = approved(svc, budget=budget)
    plan = intent.execution_plan_id

    def run(intent_id: str, **kwargs: Any) -> ExecutionAttempt:
        owner = claim(svc, intent_id)
        return svc.run_materialisation_for_intent(
            ACTORS["exec"], intent_id=intent_id, chunk_size=2, **owner, **kwargs
        )

    retry = partial(svc.retry_materialisation, ACTORS["carol"], plan_id=plan, reason="retry")
    with pytest.raises(CostBoundViolationError, match="exceeded worst-case reservation"):
        run(intent_id=intent.intent_id, classify_fn=Mock(return_value=OVERPRICED))
    assert sqlite_cp.get_plan_budget_summary(svc.cp_conn, plan)[1] == 1
    attempt = sqlite_cp.get_latest_attempt_for_plan(svc.cp_conn, plan)
    assert attempt and attempt.state == AttemptState.FAILED and attempt.cost_bound_violated
    assert attempt.reserved_budget_usd == 0 and attempt.recorded_spend_usd == 1
    assert_invariants(svc.cp_conn, svc.dp_conn, CONTRACT)

    blocked = retry()
    assert blocked.authorisation_id == intent.authorisation_id
    with pytest.raises(CostBoundViolationError, match="unresolved cost-bound violation"):
        run(intent_id=blocked.intent_id)
    extension = svc.authorise_budget_extension(
        ACTORS["bob"], plan_id=plan, additional_budget_usd=2, reason="cover overrun"
    )
    assert extension.budget_amount_usd == 2
    assert run(intent_id=retry().intent_id).state == AttemptState.SUCCEEDED


@pytest.mark.parametrize("table", ["results", "chunk_events"])
def test_failed_writes_cannot_lose_spend(svc: SemanticOpsService, table: str) -> None:
    publish(svc, arrivals=2)
    dp = svc.dp_conn
    # A read-only view lets the real transaction reach the failing INSERT.
    sql = Path(__file__).with_name("read_only.sql").read_text()
    dp.execute(sql.format(table=table))
    provider = Mock(return_value=replace(REPLY, cost_usd=0.001))
    with pytest.raises(duckdb.CatalogException, match=table):
        run_production_batch(dp, transformation_id=TID, classify_fn=provider)
    assert provider.call_count == 2
    run = _production_run(svc)
    assert run["status"] == "FAILED" and run["reserved_budget_micros"] == 0
    committed = len(duckdb_dp.get_committed_result_keys(dp, TID, run["release_id"]))
    if table == "results":
        assert committed == 5 and run["confirmed_spend_micros"] == 2000
    else:
        assert committed == 7 and run["uncertain_spend_micros"] >= 2000


@pytest.mark.parametrize(
    "operation", [sqlite3.SQLITE_READ, sqlite3.SQLITE_INSERT], ids=["baseline", "evidence"]
)
def test_failed_acceptance_io_preserves_charges_and_plan(
    svc: SemanticOpsService, operation: int
) -> None:
    publish(svc)
    cp = svc.cp_conn
    submit = partial(
        svc.submit_manifest_and_plan,
        ACTORS["alice"],
        draft_id=draft(svc, INITIAL_PROMPT),
        authorised_budget_usd=5,
    )

    def authorise(action: int, table: str | None, column: str | None, *_: object) -> int:
        # Allow rate-limit reads. Deny only the baseline metrics read or evidence insert.
        if action == operation and table == "acceptance_evidence":
            if action == sqlite3.SQLITE_INSERT or column == "metrics_json":
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def infer(*_: object) -> InferenceResult:
        assert not cp.in_transaction
        return REPLY

    provider = Mock(side_effect=infer)
    cp.set_authorizer(authorise)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="prohibited|authorized"):
            submit(classify_fn=provider)
    finally:
        cp.set_authorizer(None)
    candidate, _ = sqlite_cp.list_manifests(cp, TID)
    release = candidate.release_id
    plan = sqlite_cp.get_plan_for_release(cp, release)
    assert plan and candidate.state == ManifestState.SUBMITTED
    [failed] = sqlite_cp.list_acceptance_evaluation_intents(cp, release)
    assert failed.status == "FAILED" and failed.uncertain_spend_usd == 0
    assert provider.call_count == (0 if operation == sqlite3.SQLITE_READ else ACCEPTANCE_SIZE)
    assert failed.confirmed_spend_usd == pytest.approx(provider.call_count * REPLY.cost_usd)
    assert sqlite_cp.get_latest_acceptance_evidence(cp, release) is None
    assert sqlite_cp.count_recent_acceptance_runs(
        cp, TID, CONTRACT.acceptance_dataset_version, 24
    ) == 1 + bool(provider.call_count)
    with pytest.raises(ValidationPolicyError, match="Acceptance evidence"):
        svc.approve_manifest(
            ACTORS["bob"],
            release_id=release,
            plan_id=plan.plan_id,
            evidence_id="missing",
            reason="no evidence",
        )

    manifest, evidence, retried = submit()
    assert manifest.release_id == release and retried.plan_id == plan.plan_id
    done, prior = sqlite_cp.list_acceptance_evaluation_intents(cp, release)
    assert (
        prior == failed and done.status == "COMPLETED" and done.evidence_id == evidence.evidence_id
    )
    assert len(sqlite_cp.list_manifests(cp, TID)) == 2


@settings(max_examples=EXAMPLES, deadline=None)
@given(charges=st.lists(st.integers(0, 1000), max_size=ACCEPTANCE_SIZE - 1))
@example(charges=[590, 590, 590])
def test_acceptance_timeout_retries_the_same_plan(charges: list[int]) -> None:
    with TemporaryDirectory() as folder, workspace(Path(folder)) as svc:
        submit = partial(
            svc.submit_manifest_and_plan,
            ACTORS["alice"],
            draft_id=draft(svc),
            authorised_budget_usd=5,
        )
        with pytest.raises(TimeoutError):
            submit(classify_fn=_timeout(charges))
        cp = svc.cp_conn
        [manifest] = sqlite_cp.list_manifests(cp, TID)
        [failed] = sqlite_cp.list_acceptance_evaluation_intents(cp, manifest.release_id)
        assert failed.status == "FAILED" and failed.reserved_budget_usd == 0
        assert failed.confirmed_spend_usd == sum(charges) / 1e6
        assert failed.uncertain_spend_usd > 0
        assert sqlite_cp.get_latest_acceptance_evidence(cp, manifest.release_id) is None
        _, evidence, plan = submit()
        assert evidence.gate_passed and plan.plan_id == failed.execution_plan_id


def test_acceptance_overrun_blocks_approval(svc: SemanticOpsService) -> None:
    with pytest.raises(CostBoundViolationError, match="Acceptance inference spend"):
        svc.submit_manifest_and_plan(
            ACTORS["alice"],
            draft_id=draft(svc),
            authorised_budget_usd=5,
            classify_fn=Mock(return_value=OVERPRICED),
        )
    [manifest] = sqlite_cp.list_manifests(svc.cp_conn, TID)
    [failed] = sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, manifest.release_id)
    assert failed.status == "FAILED" and failed.cost_bound_violated
    assert failed.confirmed_spend_usd == ACCEPTANCE_SIZE * OVERPRICED.cost_usd
    assert failed.execution_plan_id
    assert sqlite_cp.get_latest_acceptance_evidence(svc.cp_conn, manifest.release_id) is None
    with pytest.raises(ValidationPolicyError, match="Acceptance evidence"):
        svc.approve_manifest(
            ACTORS["bob"],
            release_id=manifest.release_id,
            plan_id=failed.execution_plan_id,
            evidence_id="missing",
            reason="overrun",
        )


def test_acceptance_lease_blocks_duplicates_and_fences_old_owner(svc: SemanticOpsService) -> None:
    submit = partial(
        svc.submit_manifest_and_plan, ACTORS["alice"], draft_id=draft(svc), authorised_budget_usd=5
    )
    with pytest.raises(KeyboardInterrupt):
        submit(classify_fn=Mock(side_effect=[REPLY, KeyboardInterrupt]))
    with pytest.raises(StateTransitionError, match="already exists"):
        submit()

    cp = svc.cp_conn
    [manifest] = sqlite_cp.list_manifests(cp, TID)
    [old] = sqlite_cp.list_acceptance_evaluation_intents(cp, manifest.release_id)
    assert old.status == "RUNNING" and old.lease_expires_at
    assert (
        svc.reclaim_expired_acceptance_intents(
            ACTORS["carol"],
            release_id=manifest.release_id,
            now=old.lease_expires_at + timedelta(seconds=1),
        )
        == 1
    )
    with pytest.raises(StaleOwnershipError):
        sqlite_cp.complete_acceptance_evaluation_intent(
            cp,
            old.eval_intent_id,
            evidence_id="stale",
            confirmed_spend_usd=0.001,
            expected_worker_id=old.worker_id,
            expected_claim_generation=old.claim_generation,
        )
    with pytest.raises(StaleOwnershipError):
        sqlite_cp.fail_acceptance_evaluation_intent(
            cp,
            old.eval_intent_id,
            confirmed_spend_usd=0.001,
            uncertain_spend_usd=0,
            error_message="stale",
            expected_worker_id=old.worker_id,
            expected_claim_generation=old.claim_generation,
        )
    assert submit()[1].gate_passed


def test_concurrent_workers_claim_an_intent_once(tmp_path: Path, svc: SemanticOpsService) -> None:
    intent = approved(svc)
    barrier = Barrier(2)

    def claim(worker_id: str) -> str | None:
        with closing(sqlite_cp.connect_cp(tmp_path / "cp.sqlite")) as cp:
            barrier.wait(timeout=10)
            claimed = sqlite_cp.claim_next_execution_intent(
                cp, worker_id=worker_id, lease_seconds=60
            )
            return claimed.intent_id if claimed else None

    with ThreadPoolExecutor(2) as pool:
        assert sorted(map(str, pool.map(claim, ["alpha", "beta"]))) == ["None", intent.intent_id]
    claimed = sqlite_cp.get_execution_intent(svc.cp_conn, intent.intent_id)
    assert (claimed.status, claimed.claim_generation) == ("DISPATCHED", 1)
    # The winner dies before creating an attempt. Only an expired lease can be reclaimed.
    assert claimed.lease_expires_at
    worker = ExecutionWorker(svc)
    assert not worker.process_once(now=claimed.lease_expires_at - timedelta(seconds=1)).claimed
    recovered = worker.process_once(now=claimed.lease_expires_at)
    assert (recovered.intent_id, recovered.claim_generation) == (intent.intent_id, 2)
    assert recovered.attempt_state == AttemptState.SUCCEEDED and not recovered.stale_ownership_lost
    assert recovered.published_generation == 1
    assert sqlite_cp.get_execution_intent(svc.cp_conn, intent.intent_id).status == "COMPLETED"
