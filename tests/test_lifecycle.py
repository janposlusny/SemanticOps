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
    AuthorizationError,
    InferenceConfig,
    TransformationContract,
    local_identities,
)
from semanticops.persistence import duckdb_dp
from semanticops.services.worker import ExecutionWorker
from semanticops.services.workflow import SemanticOpsService, load_source_jsonl

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = TransformationContract.from_yaml(ROOT / "contracts/customer_sentiment.yaml")
ACTORS = local_identities()


class Lifecycle(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.folder = TemporaryDirectory()
        self.svc = self.open_service()
        self.svc.register_contract(ACTORS["carol"], CONTRACT)
        rows = load_source_jsonl(ROOT / "datasets/source_conversations.jsonl")[:4]
        self.svc.seed_source_data(ACTORS["carol"], rows)
        self.live = [row["conversation_id"] for row in rows]
        self.pending: tuple[str, str, str] | None = None
        self.queued: str | None = None
        self.published: list[str] = []
        self.submissions = 0

    def open_service(self) -> SemanticOpsService:
        root = Path(self.folder.name)
        return SemanticOpsService(
            cp_db_path=root / "cp.sqlite",
            dp_db_path=root / "dp.duckdb",
            datasets_dir=ROOT / "datasets",
        )

    def teardown(self) -> None:
        self.svc.close()
        self.folder.cleanup()

    @precondition(
        lambda self: (
            self.pending is None
            and self.queued is None
            and self.submissions < CONTRACT.acceptance_rate_limit.max_runs
        )
    )
    @rule(prompt=st.sampled_from([INITIAL_PROMPT, UPDATED_PROMPT]))
    def submit(self, prompt: str) -> None:
        self.submissions += 1
        draft = self.svc.create_draft(
            ACTORS["alice"],
            transformation_id=CONTRACT.transformation_id,
            prompt_text=f"{prompt}\n# draft {self.submissions}",
            inference_config=InferenceConfig(model_endpoint=CONTRACT.allowed_models[0]),
        )
        manifest, evidence, plan = self.svc.submit_manifest_and_plan(
            ACTORS["alice"], draft_id=draft.draft_id, authorised_budget_usd=5
        )
        assert evidence.gate_passed
        self.pending = manifest.release_id, plan.plan_id, evidence.evidence_id

    @precondition(lambda self: self.pending is not None)
    @rule(self_approve=st.booleans())
    def approve(self, self_approve: bool) -> None:
        assert self.pending
        release, plan, evidence = self.pending
        if self_approve:
            with pytest.raises(AuthorizationError):
                self.svc.approve_manifest(
                    ACTORS["alice_dual"],
                    release_id=release,
                    plan_id=plan,
                    evidence_id=evidence,
                    reason="self",
                )
            return
        self.svc.approve_manifest(
            ACTORS["bob"], release_id=release, plan_id=plan, evidence_id=evidence, reason="reviewed"
        )
        self.pending = None
        self.queued = release

    @precondition(lambda self: self.queued is not None)
    @rule(size=st.integers(1, 5))
    def run_worker(self, size: int) -> None:
        assert self.queued
        result = ExecutionWorker(self.svc).process_once(chunk_size=size)
        assert result.published_generation == len(self.published) + 1, result
        self.published.append(self.queued)
        self.queued = None

    @precondition(lambda self: self.queued is not None and bool(self.live))
    @rule()
    def crash_during_inference(self) -> None:
        worker = ExecutionWorker(self.svc, lease_seconds=0)
        with pytest.raises(SystemExit):
            worker.process_once(classify_fn=Mock(side_effect=SystemExit))
        self.restart()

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

    @precondition(lambda self: len(self.published) >= 2 and bool(self.live))
    @rule()
    def crash_during_rollback(self) -> None:
        tid = CONTRACT.transformation_id
        self.correct(0, f"Rollback interruption {len(self.published)}")
        with pytest.raises(SystemExit):
            self.svc.rollback_to_release(
                ACTORS["bob"],
                transformation_id=tid,
                target_release_id=self.published[-2],
                expected_generation=len(self.published),
                reason="interrupted rollback",
                classify_fn=Mock(side_effect=SystemExit),
            )
        self.restart()
        runs = self.svc.dp_conn.table("production_runs")
        [(run_id,)] = runs.order("started_at DESC").project("run_id").limit(1).fetchall()
        run = duckdb_dp.get_production_run(self.svc.dp_conn, run_id)
        assert run["status"] == "FAILED" and run["reserved_budget_micros"] == 0
        assert run["uncertain_spend_micros"] > 0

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
