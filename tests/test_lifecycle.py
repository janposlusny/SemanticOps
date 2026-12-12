"""Generated, single-threaded lifecycle histories on isolated, restartable stores."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from semanticops.cli import INITIAL_PROMPT, UPDATED_PROMPT
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    AcceptanceEvaluationIntent,
    AttemptState,
    AuthorizationError,
    InferenceConfig,
    StateTransitionError,
    ValidationPolicyError,
)
from semanticops.inference.fake import InferenceResult, classify_text
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.services.worker import ExecutionWorker
from semanticops.services.workflow import Classifier, SemanticOpsService, load_eval_dataset
from tests.support import ACTORS, CONFIG, CONTRACT, REPLY, ROOT, SOURCE

LIMIT = CONTRACT.acceptance_rate_limit.max_runs
ACCEPTANCE_SIZE = len(load_eval_dataset(ROOT / "datasets/acceptance.jsonl"))


class Lifecycle(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.folder = TemporaryDirectory()
        self.svc = self.open_service()
        self.svc.register_contract(ACTORS["carol"], CONTRACT)
        self.svc.seed_source_data(ACTORS["carol"], SOURCE[:4])
        self.live = [row["conversation_id"] for row in SOURCE[:4]]
        self.interrupted: AcceptanceEvaluationIntent | None = None
        self.pending: tuple[str, str, str] | None = None
        self.queued: tuple[str, str] | None = None
        self.abandoned: dict[str, float] = {}
        self.published: list[str] = []
        self.submissions = 0

    def open_service(self) -> SemanticOpsService:
        root = Path(self.folder.name)
        return SemanticOpsService(
            cp_db_path=root / "cp.sqlite",
            dp_db_path=root / "dp.duckdb",
            datasets_dir=ROOT / "datasets",
            acceptance_lease_seconds=0,
        )

    def teardown(self) -> None:
        self.svc.close()
        self.folder.cleanup()

    @precondition(
        lambda self: not self.pending and not self.interrupted and self.submissions < LIMIT
    )
    @rule(
        prompt=st.sampled_from([INITIAL_PROMPT, UPDATED_PROMPT]),
        interrupt_after=st.one_of(st.none(), st.integers(0, ACCEPTANCE_SIZE - 1)),
    )
    def submit(self, prompt: str, interrupt_after: int | None) -> None:
        # A second candidate may be submitted while the worker still has the first.
        self.draft_id = self.svc.create_draft(
            ACTORS["alice"],
            transformation_id=CONTRACT.transformation_id,
            prompt_text=f"{prompt}\n# draft {self.submissions}",
            inference_config=CONFIG,
        ).draft_id
        if interrupt_after is None or self.submissions + 1 == LIMIT:
            self._submit_draft()
            return

        with pytest.raises(SystemExit):
            self._submit_draft(Mock(side_effect=[REPLY] * interrupt_after + [SystemExit]))
        self.restart()
        cp = self.svc.cp_conn
        release = sqlite_cp.list_manifests(cp, CONTRACT.transformation_id)[0].release_id
        [old] = sqlite_cp.list_acceptance_evaluation_intents(cp, release)
        assert old.status == "RUNNING" and old.reserved_budget_usd > 0
        self.interrupted = old

    @precondition(lambda self: self.interrupted is not None)
    @rule()
    def retry_acceptance(self) -> None:
        old = self.interrupted
        assert old and old.execution_plan_id
        cp = self.svc.cp_conn
        plan = sqlite_cp.get_execution_plan(cp, old.execution_plan_id)
        self._submit_draft()
        done, failed = sqlite_cp.list_acceptance_evaluation_intents(cp, old.release_id)
        assert failed.eval_intent_id == old.eval_intent_id and failed.status == "FAILED"
        assert failed.reserved_budget_usd == 0
        assert failed.uncertain_spend_usd == old.reserved_budget_usd
        assert done.status == "COMPLETED"
        assert self.pending == (old.release_id, done.execution_plan_id, done.evidence_id)
        advanced = plan.expected_publication_generation != len(self.published)
        assert (done.execution_plan_id != old.execution_plan_id) == advanced
        self.interrupted = None

    def _submit_draft(self, provider: Classifier | None = None) -> None:
        self.submissions += 1
        manifest, evidence, plan = self.svc.submit_manifest_and_plan(
            ACTORS["alice"], draft_id=self.draft_id, authorised_budget_usd=5, classify_fn=provider
        )
        assert evidence.gate_passed
        assert plan.expected_publication_generation == len(self.published)
        self.pending = manifest.release_id, plan.plan_id, evidence.evidence_id

    @precondition(lambda self: self.pending is not None and not self.queued)
    @rule(self_approve=st.booleans())
    def approve(self, self_approve: bool) -> None:
        assert self.pending
        release, plan, evidence = self.pending

        def review(actor: str) -> None:
            self.svc.approve_manifest(
                ACTORS[actor],
                release_id=release,
                plan_id=plan,
                evidence_id=evidence,
                reason="review",
            )

        if self_approve:
            with pytest.raises(AuthorizationError):
                review("alice_dual")
            return
        review("bob")
        self.pending = None
        self.queued = release, plan

    @precondition(lambda self: self.queued is not None)
    @rule(size=st.integers(1, 5), erase_at=st.one_of(st.none(), st.integers(0, 3)))
    def run_worker(self, size: int, erase_at: int | None) -> None:
        assert self.queued
        calls: list[str] = []

        def erase_mid_run(
            text: str, language: str, prompt_text: str, config: InferenceConfig
        ) -> InferenceResult:
            if len(calls) == erase_at and self.live:
                calls.append(self.live.pop())
                duckdb_dp.erase_source_conversation(self.svc.dp_conn, conversation_id=calls[-1])
            else:
                calls.append("")
            return classify_text(
                text=text, language=language, prompt_text=prompt_text, config=config
            )

        result = ExecutionWorker(self.svc).process_once(chunk_size=size, classify_fn=erase_mid_run)
        assert result.published_generation == len(self.published) + 1, result
        for erased in filter(None, calls):
            for table in ("results", "result_failures"):
                ids = self.svc.dp_conn.table(table).project("input_record_id").fetchall()
                assert (erased,) not in ids, f"{erased} written to {table} after erasure"
        for attempt_id, held in self.abandoned.items():
            attempt = sqlite_cp.get_execution_attempt(self.svc.cp_conn, attempt_id)
            assert attempt.state == AttemptState.FAILED and attempt.reserved_budget_usd == 0
            assert attempt.uncertain_spend_usd == pytest.approx(held)
        self.abandoned.clear()
        self.published.append(self.queued[0])
        self.queued = None
        if self.pending:
            release, plan, _ = self.pending
            with pytest.raises(StateTransitionError, match="Stale plan"):
                self.approve(False)
            if self.submissions < LIMIT:
                self._submit_draft()
                assert self.pending[0] == release and self.pending[1] != plan
            else:
                self.pending = None

    @precondition(lambda self: self.queued is not None and bool(self.live))
    @rule(after=st.integers(0, 3))
    def crash_during_inference(self, after: int) -> None:
        worker = ExecutionWorker(self.svc, lease_seconds=0)
        with pytest.raises(SystemExit):
            replies = [REPLY] * min(after, len(self.live) - 1)
            worker.process_once(classify_fn=Mock(side_effect=[*replies, SystemExit]))
        self.restart()
        assert self.queued
        attempt = sqlite_cp.get_latest_attempt_for_plan(self.svc.cp_conn, self.queued[1])
        assert attempt and attempt.state == AttemptState.RUNNING
        assert attempt.reserved_budget_usd > 0
        self.abandoned[attempt.attempt_id] = attempt.reserved_budget_usd

    @precondition(lambda self: self.submissions >= LIMIT and not self.interrupted)
    @rule()
    def exceed_rate_limit(self) -> None:
        before = sqlite_cp.list_manifests(self.svc.cp_conn, CONTRACT.transformation_id)
        extra = self.svc.create_draft(
            ACTORS["alice"],
            transformation_id=CONTRACT.transformation_id,
            prompt_text=f"{UPDATED_PROMPT}\n# over the limit",
            inference_config=CONFIG,
        )
        with pytest.raises(ValidationPolicyError, match="Acceptance rate limit"):
            self.svc.submit_manifest_and_plan(
                ACTORS["alice"], draft_id=extra.draft_id, authorised_budget_usd=5
            )
        assert sqlite_cp.list_manifests(self.svc.cp_conn, CONTRACT.transformation_id) == before

    @rule()
    def restart(self) -> None:
        self.svc.close()
        self.svc = self.open_service()

    @precondition(lambda self: bool(self.live))
    @rule(index=st.integers(0, 3), text=st.text(max_size=60))
    def correct(self, index: int, text: str) -> None:
        duckdb_dp.update_source_conversation(
            self.svc.dp_conn,
            conversation_id=self.live[index % len(self.live)],
            language="en",
            text=text,
        )

    @precondition(lambda self: bool(self.live))
    @rule(index=st.integers(0, 3))
    def erase(self, index: int) -> None:
        record = self.live.pop(index % len(self.live))
        duckdb_dp.erase_source_conversation(self.svc.dp_conn, conversation_id=record)

    @precondition(lambda self: len(self.published) >= 2 and not self.pending and not self.queued)
    @rule()
    def rollback(self) -> None:
        target = self.published[-2]
        self.svc.rollback_to_release(
            ACTORS["bob"],
            transformation_id=CONTRACT.transformation_id,
            target_release_id=target,
            expected_generation=len(self.published),
            reason="rollback",
        )
        self.published.append(target)

    @precondition(lambda self: bool(self.published and self.live))
    @rule(after=st.integers(0, 3), timeout=st.booleans())
    def crash_during_rollback(self, after: int, timeout: bool) -> None:
        tid = CONTRACT.transformation_id
        count = min(after, len(self.live) - 1)
        for i in range(count + 1):
            self.correct(i, f"Rollback interruption {len(self.published)}")
        error = TimeoutError if timeout else SystemExit
        with pytest.raises(error):
            self.svc.rollback_to_release(
                ACTORS["bob"],
                transformation_id=tid,
                target_release_id=self.published[-2:][0],
                expected_generation=len(self.published),
                reason="interrupted rollback",
                classify_fn=Mock(side_effect=[REPLY] * count + [error]),
            )
        self.restart()
        runs = self.svc.dp_conn.table("production_runs")
        [(run_id,)] = runs.order("started_at DESC").project("run_id").limit(1).fetchall()
        run = duckdb_dp.get_production_run(self.svc.dp_conn, run_id)
        assert run["status"] == "FAILED" and run["reserved_budget_micros"] == 0
        assert run["uncertain_spend_micros"] > 0
        if timeout:
            assert run["recorded_spend_usd"] == pytest.approx(count * REPLY.cost_usd)
        else:
            assert run["uncertain_spend_usd"] >= count * REPLY.cost_usd

    @invariant()
    def guarantees_hold(self) -> None:
        assert_invariants(self.svc.cp_conn, self.svc.dp_conn, CONTRACT)
        pub = duckdb_dp.get_current_publication(self.svc.dp_conn, CONTRACT.transformation_id)
        if self.published:
            assert pub and pub.generation == len(self.published)
            assert pub.release_id == self.published[-1]
        else:
            assert pub is None


TestLifecycle = pytest.mark.slow(Lifecycle.TestCase)
TestLifecycle.settings = settings(
    max_examples=50 if os.getenv("CI") else 8, stateful_step_count=20, deadline=None
)
