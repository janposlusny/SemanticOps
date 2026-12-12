"""Checkpoint B tests for automatic execution worker, lease recovery, and fencing."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from semanticops.cli import INITIAL_PROMPT, UPDATED_PROMPT
from semanticops.cli import main as cli_main
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    AttemptState,
    AuthorisationKind,
    ExecutionAttempt,
    ExecutionIntent,
    InferenceConfig,
    PublicationRecord,
    StaleOwnershipError,
    TransformationContract,
    local_identities,
    utc_now,
)
from semanticops.inference.fake import InferenceResult, classify_text
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.persistence.duckdb_dp import PublicationConflictError
from semanticops.services.worker import (
    ExecutionWorker,
    get_shared_local_runtime,
)
from semanticops.services.workflow import (
    SemanticOpsService,
    load_source_jsonl,
)

ROOT = Path(__file__).resolve().parents[2]


def _seed(svc: SemanticOpsService) -> TransformationContract:
    contract = TransformationContract.from_yaml(ROOT / "contracts" / "customer_sentiment.yaml")
    carol = local_identities()["carol"]
    svc.register_contract(carol, contract)
    svc.seed_source_data(carol, load_source_jsonl(ROOT / "datasets" / "source_conversations.jsonl"))
    return contract


def _approve(
    svc: SemanticOpsService, contract: TransformationContract, prompt: str
) -> ExecutionIntent:
    ids = local_identities()
    draft = svc.create_draft(
        ids["alice"],
        transformation_id=contract.transformation_id,
        prompt_text=prompt,
        inference_config=InferenceConfig(model_endpoint="local-rule-classifier-v1"),
    )
    manifest, evidence, plan = svc.submit_manifest_and_plan(
        ids["alice"], draft_id=draft.draft_id, authorised_budget_usd=5.0
    )
    _, intent = svc.approve_manifest(
        ids["bob"],
        release_id=manifest.release_id,
        plan_id=plan.plan_id,
        evidence_id=evidence.evidence_id,
        reason="Approve for worker execution",
    )
    return intent


def _setup_approved_candidate(
    tmp_path: Path,
) -> tuple[Path, Path, TransformationContract, str, str, str]:
    cp_path = tmp_path / "control_plane.sqlite"
    dp_path = tmp_path / "data_plane.duckdb"
    svc = SemanticOpsService(cp_db_path=cp_path, dp_db_path=dp_path, datasets_dir=ROOT / "datasets")
    with closing(svc):
        contract = _seed(svc)
        intent = _approve(svc, contract, INITIAL_PROMPT)
        return (
            cp_path,
            dp_path,
            contract,
            intent.release_id,
            intent.execution_plan_id,
            intent.intent_id,
        )


def _wait_for_completion(svc: SemanticOpsService, intent_id: str) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = sqlite_cp.get_execution_intent(svc.cp_conn, intent_id).status
        if status == "COMPLETED":
            return
        assert status != "FAILED"
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for intent {intent_id}")


def test_approval_auto_executes_and_publishes_via_shared_local_runtime(tmp_path: Path) -> None:
    """UI SharedLocalRuntime shares one DuckDB + singleton worker and publishes on approve."""
    cp_path = tmp_path / "cp.sqlite"
    dp_path = tmp_path / "dp.duckdb"
    runtime = get_shared_local_runtime(
        cp_db_path=cp_path,
        dp_db_path=dp_path,
        datasets_dir=ROOT / "datasets",
        poll_interval=0.05,
        lease_seconds=30.0,
    )
    try:
        # Singleton guarantee: repeated calls (simulating Streamlit reruns) share same worker.
        runtime2 = get_shared_local_runtime(
            cp_db_path=cp_path,
            dp_db_path=dp_path,
            datasets_dir=ROOT / "datasets",
        )
        assert runtime2 is runtime

        with closing(runtime.open_request_service()) as svc:
            contract = _seed(svc)
            for generation, prompt in enumerate((INITIAL_PROMPT, UPDATED_PROMPT), start=1):
                intent = _approve(svc, contract, prompt)
                runtime.notify_work()
                _wait_for_completion(svc, intent.intent_id)
                pub = duckdb_dp.get_current_publication(svc.dp_conn, contract.transformation_id)
                assert pub is not None and pub.generation == generation
                assert pub.release_id == intent.release_id
                assert_invariants(svc.cp_conn, svc.dp_conn, contract)

            rows = duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)
            assert len(rows) == 20
            assert rows[0]["sentiment"] == "neutral"
    finally:
        runtime.stop()


def test_headless_cli_worker_once_executes_and_publishes(tmp_path: Path) -> None:
    """`semanticops worker --once` headlessly claims, materialises, and publishes."""
    cp_path, dp_path, contract, rel_id, _, intent_id = _setup_approved_candidate(tmp_path)
    rc = cli_main(["worker", "--data-dir", str(tmp_path), "--once", "--no-mlflow"])
    assert rc == 0

    svc = SemanticOpsService(cp_db_path=cp_path, dp_db_path=dp_path, datasets_dir=ROOT / "datasets")
    try:
        pub = duckdb_dp.get_current_publication(svc.dp_conn, contract.transformation_id)
        assert pub is not None and pub.generation == 1 and pub.release_id == rel_id
        assert sqlite_cp.get_execution_intent(svc.cp_conn, intent_id).status == "COMPLETED"
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_two_workers_race_to_claim_same_intent(tmp_path: Path) -> None:
    """Two concurrent workers racing on a PENDING intent result in strictly one claim."""
    cp_path, _, _, _, _, intent_id = _setup_approved_candidate(tmp_path)
    barrier = threading.Barrier(2)

    def _claim(worker_id: str) -> str | None:
        cp_local = sqlite_cp.connect_cp(cp_path)
        try:
            barrier.wait(timeout=10)
            claimed = sqlite_cp.claim_next_execution_intent(
                cp_local, worker_id=worker_id, lease_seconds=60.0
            )
            return claimed.intent_id if claimed is not None else None
        finally:
            cp_local.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_claim, "worker_alpha")
        f2 = pool.submit(_claim, "worker_beta")
        results = [f1.result(), f2.result()]

    assert sorted([r for r in results if r is not None]) == [intent_id]
    assert results.count(None) == 1

    cp_chk = sqlite_cp.connect_cp(cp_path)
    try:
        intent = sqlite_cp.get_execution_intent(cp_chk, intent_id)
        assert intent.status == "DISPATCHED"
        assert intent.claim_generation == 1
        assert intent.claimed_by in ("worker_alpha", "worker_beta")
    finally:
        cp_chk.close()


def test_worker_crash_after_claiming_recovers_after_lease_expiry(tmp_path: Path) -> None:
    """Crash right after claiming leaves intent DISPATCHED; recovery claims gen=2 after expiry."""
    cp_path, dp_path, contract, rel_id, _, intent_id = _setup_approved_candidate(tmp_path)
    svc = SemanticOpsService(cp_db_path=cp_path, dp_db_path=dp_path, datasets_dir=ROOT / "datasets")
    try:
        w1 = ExecutionWorker(svc, worker_id="wrk_crash_claim", lease_seconds=30.0)
        t0 = utc_now()
        with (
            patch.object(svc, "run_materialisation_for_intent", side_effect=SystemExit),
            pytest.raises(SystemExit),
        ):
            w1.process_once(now=t0)

        stuck = sqlite_cp.get_execution_intent(svc.cp_conn, intent_id)
        assert stuck.status == "DISPATCHED"
        assert stuck.claimed_by == "wrk_crash_claim"
        assert stuck.claim_generation == 1

        # Active lease prevents premature reclaim by another worker.
        w2 = ExecutionWorker(svc, worker_id="wrk_recover", lease_seconds=60.0)
        early = w2.process_once(now=t0 + timedelta(seconds=5))
        assert early.claimed is False

        # Once lease expires, Worker 2 reclaims cleanly at claim_generation=2 and publishes.
        recovered = w2.process_once(now=t0 + timedelta(seconds=60))
        assert recovered.claimed and not recovered.stale_ownership_lost
        assert recovered.attempt_state == AttemptState.SUCCEEDED
        assert recovered.claim_generation == 2
        assert recovered.published_generation == 1
        assert sqlite_cp.get_execution_intent(svc.cp_conn, intent_id).status == "COMPLETED"
        pub = duckdb_dp.get_current_publication(svc.dp_conn, contract.transformation_id)
        assert pub is not None and pub.release_id == rel_id
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_worker_crash_mid_materialisation_recovers_and_accounts_uncertain_spend(
    tmp_path: Path,
) -> None:
    """Hard kill mid-materialisation preserves committed chunks & recovers uncertain reserve."""
    cp_path, dp_path, contract, rel_id, plan_id, intent_id = _setup_approved_candidate(tmp_path)
    svc = SemanticOpsService(cp_db_path=cp_path, dp_db_path=dp_path, datasets_dir=ROOT / "datasets")
    try:
        w1 = ExecutionWorker(svc, worker_id="wrk_mid_kill", lease_seconds=30.0)
        t0 = utc_now()
        calls = {"n": 0}

        def kill_in_chunk_2(
            text: str, language: str, prompt_text: str, config: InferenceConfig
        ) -> InferenceResult:
            calls["n"] += 1
            if calls["n"] == 7:
                raise SystemExit(1)
            return classify_text(
                text=text, language=language, prompt_text=prompt_text, config=config
            )

        with pytest.raises(SystemExit):
            w1.process_once(chunk_size=5, classify_fn=kill_in_chunk_2, now=t0)

        # Chunk 1 (5 results) committed in DP; attempt remains RUNNING holding chunk 2 reserve.
        committed_before = duckdb_dp.get_committed_result_keys(
            svc.dp_conn, contract.transformation_id, rel_id
        )
        assert len(committed_before) == 5
        att1 = sqlite_cp.get_latest_attempt_for_plan(svc.cp_conn, plan_id)
        assert att1 is not None and att1.state == AttemptState.RUNNING
        held_reserve = att1.reserved_budget_usd
        assert held_reserve > 0.0

        # Worker 2 reclaims after lease expiry: abandoned attempt finalized FAILED w/ uncertain.
        w2 = ExecutionWorker(svc, worker_id="wrk_resume", lease_seconds=60.0)
        res2 = w2.process_once(chunk_size=5, now=t0 + timedelta(seconds=120))
        assert res2.claimed is True
        assert res2.claim_generation == 2
        assert res2.published_generation == 1

        att1_after = sqlite_cp.get_execution_attempt(svc.cp_conn, att1.attempt_id)
        assert att1_after.state == AttemptState.FAILED
        assert att1_after.reserved_budget_usd == 0.0
        assert att1_after.uncertain_spend_usd == pytest.approx(held_reserve)

        assert res2.attempt_id is not None and res2.attempt_id != att1.attempt_id
        assert len(duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)) == 20
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_stale_worker_fenced_across_cp_mutations_and_addendum_c_publication(
    tmp_path: Path,
) -> None:
    """Stale worker whose lease expired cannot mutate new owner's attempt, budget, or publish."""
    cp_path, dp_path, contract, rel_id, plan_id, intent_id = _setup_approved_candidate(tmp_path)
    svc_a = SemanticOpsService(
        cp_db_path=cp_path, dp_db_path=dp_path, datasets_dir=ROOT / "datasets"
    )
    try:
        # Worker A claims at t0 with short 0.05s lease and creates Attempt 1 + chunk 1 reserve.
        t0 = utc_now()
        claimed_a = sqlite_cp.claim_next_execution_intent(
            svc_a.cp_conn, worker_id="wrk_stale_a", lease_seconds=0.05, now=t0
        )
        assert claimed_a is not None and claimed_a.claim_generation == 1

        att_a = ExecutionAttempt(
            attempt_id="att_stale_a",
            execution_plan_id=plan_id,
            execution_intent_id=intent_id,
            transformation_id=contract.transformation_id,
            release_id=rel_id,
            source_snapshot_ref="source_version:1",
            estimated_cost_usd=0.05,
            started_at=t0,
        )
        ok_a, _ = sqlite_cp.create_attempt_and_reserve_budget(
            svc_a.cp_conn,
            att_a,
            reserve_usd=0.02,
            expected_worker_id="wrk_stale_a",
            expected_claim_generation=1,
        )
        assert ok_a is True

        # Worker B reclaims after lease expiry (t0 + 60s), finishes materialisation & publishes!
        w_b = ExecutionWorker(svc_a, worker_id="wrk_fresh_b", lease_seconds=60.0)
        res_b = w_b.process_once(now=t0 + timedelta(seconds=60))
        assert res_b.claimed is True
        assert res_b.claim_generation == 2
        assert res_b.published_generation == 1
        assert res_b.attempt_id is not None

        # Every fenced operation must reject stale Worker A.
        with pytest.raises(StaleOwnershipError):
            sqlite_cp.renew_execution_intent_lease(
                svc_a.cp_conn, intent_id, worker_id="wrk_stale_a", claim_generation=1
            )
        with pytest.raises(StaleOwnershipError):
            sqlite_cp.reserve_additional_chunk_budget(
                svc_a.cp_conn,
                attempt_id=res_b.attempt_id,
                execution_plan_id=plan_id,
                chunk_reserve_usd=0.01,
                expected_worker_id="wrk_stale_a",
                expected_claim_generation=1,
            )
        with pytest.raises(StaleOwnershipError):
            sqlite_cp.settle_chunk_budget(
                svc_a.cp_conn,
                attempt_id=att_a.attempt_id,
                released_reserve_usd=0.02,
                actual_chunk_spend_usd=0.001,
                expected_worker_id="wrk_stale_a",
                expected_claim_generation=1,
            )
        with pytest.raises(StaleOwnershipError):
            sqlite_cp.finalize_execution_attempt(
                svc_a.cp_conn,
                att_a.attempt_id,
                state=AttemptState.SUCCEEDED,
                expected_worker_id="wrk_stale_a",
                expected_claim_generation=1,
            )
        with pytest.raises(StaleOwnershipError):
            sqlite_cp.update_execution_intent_status(
                svc_a.cp_conn,
                intent_id,
                "FAILED",
                expected_worker_id="wrk_stale_a",
                expected_claim_generation=1,
            )

        # Even if Worker A previously finished an attempt row, fenced publish_attempt blocks it.
        ids = local_identities()
        with pytest.raises(StaleOwnershipError):
            svc_a.publish_attempt(
                ids["exec"],
                attempt_id=res_b.attempt_id,
                worker_id="wrk_stale_a",
                claim_generation=1,
            )

        # Addendum C boundary: even direct DP commit from a stale publisher fails gen check.
        manifest = sqlite_cp.get_manifest(svc_a.cp_conn, rel_id)
        auth = sqlite_cp.get_authorisation_for_plan(svc_a.cp_conn, plan_id)
        assert auth is not None
        stale_pub = PublicationRecord(
            publication_id="pub_stale_bypass",
            transformation_id=contract.transformation_id,
            generation=1,
            previous_generation=0,
            release_id=rel_id,
            manifest_json=manifest.model_dump_json(),
            authorisation_id=auth.authorisation_id,
            authorisation_kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
            execution_plan_id=plan_id,
            execution_attempt_id=att_a.attempt_id,
            source_snapshot_ref="source_version:1",
            published_by="wrk_stale_a",
            published_at=utc_now(),
        )
        with pytest.raises(PublicationConflictError, match="Expected generation 0"):
            duckdb_dp.commit_publication(svc_a.dp_conn, stale_pub)

        # Confirm Worker B's COMPLETED intent and Generation 1 state remain intact.
        assert sqlite_cp.get_execution_intent(svc_a.cp_conn, intent_id).status == "COMPLETED"
        assert duckdb_dp.get_current_generation(svc_a.dp_conn, contract.transformation_id) == 1
        assert_invariants(svc_a.cp_conn, svc_a.dp_conn, contract)
    finally:
        svc_a.close()


def test_worker_crash_after_publication_commit_reconciles_cleanly(tmp_path: Path) -> None:
    """Crash after DP publication commit before CP confirmation reconciles without re-inference."""
    cp_path, dp_path, contract, rel_id, plan_id, intent_id = _setup_approved_candidate(tmp_path)
    svc = SemanticOpsService(cp_db_path=cp_path, dp_db_path=dp_path, datasets_dir=ROOT / "datasets")
    try:
        t0 = utc_now()
        w1 = ExecutionWorker(svc, worker_id="wrk_pub_crash", lease_seconds=30.0)
        with (
            patch.object(sqlite_cp, "update_publication_intent_status", side_effect=SystemExit),
            pytest.raises(SystemExit),
        ):
            w1.process_once(now=t0)
        assert duckdb_dp.get_current_generation(svc.dp_conn, contract.transformation_id) == 1
        assert sqlite_cp.get_execution_intent(svc.cp_conn, intent_id).status == "DISPATCHED"
        assert len(sqlite_cp.list_pending_publication_intents(svc.cp_conn)) == 1
        att_before = sqlite_cp.get_latest_attempt_for_plan(svc.cp_conn, plan_id)
        assert att_before is not None

        # Worker 2 runs after lease expiry: reconciles pub_intent & completes intent with 0 extra
        # inference calls!
        w2 = ExecutionWorker(svc, worker_id="wrk_reconciler", lease_seconds=60.0)

        def _must_not_call(*args: object, **kwargs: object) -> InferenceResult:
            raise AssertionError("Inference must NOT re-run for already-published plan!")

        res2 = w2.process_once(classify_fn=_must_not_call, now=t0 + timedelta(seconds=120))
        assert res2.claimed is True
        assert res2.claim_generation == 2
        assert res2.attempt_id == att_before.attempt_id
        assert res2.reconciled_existing_publication is True
        assert res2.published_generation == 1
        assert sqlite_cp.get_execution_intent(svc.cp_conn, intent_id).status == "COMPLETED"
        assert sqlite_cp.list_pending_publication_intents(svc.cp_conn) == []
        assert duckdb_dp.get_current_generation(svc.dp_conn, contract.transformation_id) == 1
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()
