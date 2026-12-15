"""End-to-end scenarios that the lifecycle machine cannot express: entry points, roles,
governance rechecks, storage faults and fencing of stale workers."""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import duckdb
import mlflow
import pytest

import semanticops.domain.evaluation as evaluation_domain
from examples.onboarding import after_pipeline, before_pipeline
from semanticops.cli import DEMO_DATA, INITIAL_PROMPT, UPDATED_PROMPT
from semanticops.cli import main as cli_main
from semanticops.domain.models import (
    AcceptanceEvidence,
    AttemptState,
    AuthorizationError,
    ExecutionAttempt,
    FieldSpec,
    ProductionExecutionPolicy,
    StakeholderAcceptanceView,
    StaleOwnershipError,
    StateTransitionError,
    ValidationPolicyError,
    utc_now,
)
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.persistence.duckdb_dp import PublicationConflictError
from semanticops.pipeline import (
    pending_records_from_view,
    resolve_published_release,
    run_production_batch,
)
from semanticops.services.worker import ExecutionWorker, get_shared_local_runtime
from semanticops.services.workflow import SemanticOpsService
from tests.support import (
    ACTORS,
    CONTRACT,
    REPLY,
    SOURCE,
    TID,
    approved,
    claim,
    draft,
    frozen_publication_status,
    publish,
    read_only_history,
    workspace,
)

# Wrong on mixed sentiment and third-party complaints, but still above the 0.70 gate.
PARTLY_RIGHT = INITIAL_PROMPT.replace(
    "complaints about other companies as negative", "complaints about other companies as neutral"
).replace("mixed sentiment as neutral", "mixed sentiment as negative")


def _open_demo(folder: Path) -> SemanticOpsService:
    return SemanticOpsService(
        cp_db_path=folder / "control_plane.sqlite",
        dp_db_path=folder / "data_plane.duckdb",
        datasets_dir=DEMO_DATA,
    )


@pytest.mark.slow
def test_cli_demos_onboarding_and_headless_worker(tmp_path: Path) -> None:
    folder = tmp_path / "demo"
    assert cli_main(["demo", "--data-dir", str(folder)]) == 0
    dp = folder / "data_plane.duckdb"
    before_pipeline.run_pipeline(dp)
    old = {r["conversation_id"]: r["sentiment"] for r in before_pipeline.read_legacy_outputs(dp)}
    with closing(_open_demo(folder)) as svc:
        updated, original = sqlite_cp.list_drafts(svc.cp_conn, TID)
        runs = sqlite_cp.list_evaluation_runs(svc.cp_conn, updated.draft_id)
        assert [r.dataset_kind for r in runs] == ["validation", "exploration"]
        assert all(r.executed_by == updated.created_by and r.mlflow_run_id for r in runs)
        assert updated.created_by == ACTORS["alice"].user_id
        first, second = duckdb_dp.list_publications(svc.dp_conn, TID)
        evidence = svc.get_acceptance_evidence_summary(ACTORS["bob"], second.release_id)
        assert isinstance(evidence, AcceptanceEvidence) and evidence.metrics.accuracy == 1
        metrics = evidence.metrics
        assert metrics.valid_outputs == metrics.total_examples
        matrix = metrics.confusion_matrix
        assert sum(n for row in matrix.values() for n in row.values()) == metrics.valid_outputs
        baseline = svc.get_acceptance_evidence_summary(ACTORS["bob"], first.release_id)
        assert baseline and baseline.gate_passed
        failures = svc.get_acceptance_failure_details(ACTORS["dana"], baseline.evidence_id)
        assert failures and all(f.predicted_sentiment != f.expected_sentiment for f in failures)

        # Editing a draft never changes a frozen release.
        svc.update_draft(
            ACTORS["alice"],
            draft_id=original.draft_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=original.inference_config,
        )
        assert sqlite_cp.get_draft(svc.cp_conn, original.draft_id).prompt_text == UPDATED_PROMPT
        frozen = sqlite_cp.get_manifest(svc.cp_conn, first.release_id)
        assert frozen.prompt_text == INITIAL_PROMPT
        later = sqlite_cp.get_manifest(svc.cp_conn, second.release_id)
        assert frozen.prompt_version != later.prompt_version

        # The legacy pipeline and the first release agree on every label.
        results = svc.dp_conn.table("results").project("release_id, input_record_id, result_json")
        assert old == {
            key: json.loads(value)["sentiment"]
            for release, key, value in results.fetchall()
            if release == first.release_id
        }
        late = [{**row, "conversation_id": f"late_{i}"} for i, row in enumerate(SOURCE[5:7])]
        late[1]["language"] = None
        svc.seed_source_data(ACTORS["carol"], late)

    # The onboarded pipeline fills gaps and changes only third-party complaints.
    pending = after_pipeline.read_published_outputs(dp)
    assert {r["input_record_id"] for r in pending if r["result_status"] == "PENDING"} == {
        "late_0",
        "late_1",
    }
    assert after_pipeline.run_pipeline(dp) == 2
    outputs = after_pipeline.read_published_outputs(dp)
    assert all(r["result_status"] == "READY" for r in outputs)
    current = {r["input_record_id"]: r["sentiment"] for r in outputs}
    assert current["late_0"] == current["late_1"] == "positive"
    changed = {key for key, label in old.items() if current[key] != label}
    assert changed == {f"conv_{i:03}" for i in range(1, 6)}
    assert all(old[key] == "negative" and current[key] == "neutral" for key in changed)

    with closing(_open_demo(folder)) as svc:
        intent = approved(svc, f"{UPDATED_PROMPT}\n# headless")
    assert cli_main(["worker", "--data-dir", str(folder), "--once", "--no-mlflow"]) == 0
    with closing(_open_demo(folder)) as svc:
        assert sqlite_cp.get_execution_intent(svc.cp_conn, intent.intent_id).status == "COMPLETED"
        assert duckdb_dp.get_current_generation(svc.dp_conn, TID) == 3

    assert cli_main(["demo", "--failures", "--no-mlflow", "--data-dir", str(tmp_path / "b")]) == 0


@pytest.mark.slow
def test_shared_runtime_executes_each_approval(tmp_path: Path) -> None:
    def runtime_for_ui() -> Any:
        return get_shared_local_runtime(
            cp_db_path=tmp_path / "cp.sqlite",
            dp_db_path=tmp_path / "dp.duckdb",
            datasets_dir=DEMO_DATA,
            poll_interval=0.05,
            lease_seconds=30.0,
        )

    runtime = runtime_for_ui()
    try:
        assert runtime_for_ui() is runtime  # Streamlit reruns share one worker.
        with closing(runtime.open_request_service()) as svc:
            svc.register_contract(ACTORS["carol"], CONTRACT)
            svc.seed_source_data(ACTORS["carol"], SOURCE)
            for generation, prompt in enumerate((INITIAL_PROMPT, UPDATED_PROMPT), start=1):
                intent = approved(svc, prompt)
                runtime.notify_work()
                deadline = time.monotonic() + 10
                while sqlite_cp.get_execution_intent(svc.cp_conn, intent.intent_id).status in (
                    "PENDING",
                    "DISPATCHED",
                ):
                    assert time.monotonic() < deadline, "worker did not finish"
                    time.sleep(0.05)
                pub = duckdb_dp.get_current_publication(svc.dp_conn, TID)
                assert pub and (pub.generation, pub.release_id) == (generation, intent.release_id)
            assert len(duckdb_dp.query_current_results(svc.dp_conn, TID)) == len(SOURCE)
    finally:
        runtime.stop()


def test_roles_isolation_and_contract_changes(tmp_path: Path) -> None:
    with workspace(tmp_path, rows=20, mlflow_dir=tmp_path / "mlruns") as svc:
        draft_id = draft(svc)  # Stakeholders explore before anything is published.
        exploration = svc.run_draft_evaluation(
            ACTORS["alice"], draft_id=draft_id, dataset_kind="exploration"
        )
        baseline = publish(svc, INITIAL_PROMPT)
        manifest, view, plan = svc.submit_manifest_and_plan(
            ACTORS["alice"], draft_id=draft_id, authorised_budget_usd=5
        )
        assert isinstance(view, StakeholderAcceptanceView) and not hasattr(view, "metrics")
        with pytest.raises(StateTransitionError):
            svc.submit_manifest_and_plan(
                ACTORS["alice"], draft_id=draft_id, authorised_budget_usd=5
            )

        alice = ACTORS["alice"]
        assert svc.get_acceptance_evidence_summary(alice, manifest.release_id) == view
        denied: list[Callable[[], object]] = [
            partial(svc.register_contract, alice, CONTRACT),
            partial(svc.seed_source_data, alice, []),
            partial(svc.get_acceptance_failure_details, alice, view.evidence_id),
            partial(svc.run_acceptance_evaluation, alice, release_id=manifest.release_id),
            partial(
                svc.rollback_to_release,
                alice,
                transformation_id=TID,
                target_release_id=baseline,
                expected_generation=1,
                reason="unauthorised",
            ),
            *(
                partial(
                    svc.approve_manifest,
                    ACTORS[name],
                    release_id=manifest.release_id,
                    plan_id=plan.plan_id,
                    evidence_id=view.evidence_id,
                    reason="self or unauthorised approval",
                )
                for name in ("alice", "alice_dual", "dana")
            ),
        ]
        for call in denied:
            with pytest.raises(AuthorizationError):
                call()

        # Reviewers see aggregate metrics, logged apart from the stakeholder's exploration.
        evidence = svc.get_acceptance_evidence_summary(ACTORS["bob"], manifest.release_id)
        assert isinstance(evidence, AcceptanceEvidence) and evidence.mlflow_run_id
        assert evidence.acceptance_dataset_hash and evidence.evaluation_policy_hash
        assert exploration.mlflow_run_id
        mlflow.set_tracking_uri((tmp_path / "mlruns").resolve().as_uri())
        restricted = mlflow.get_run(evidence.mlflow_run_id).info.experiment_id
        assert restricted != mlflow.get_run(exploration.mlflow_run_id).info.experiment_id
        experiment = mlflow.get_experiment(restricted)
        assert experiment and experiment.name.endswith("-acceptance-restricted")

        # Changing the input binding needs a new transformation; governance edits keep results.
        fields = [*CONTRACT.input_fields, FieldSpec(name="channel", type="string")]
        with pytest.raises(ValidationPolicyError, match="requires a new transformation_id"):
            svc.register_contract(
                ACTORS["carol"],
                CONTRACT.model_copy(update={"contract_version": "2.0.0", "input_fields": fields}),
            )
        policy = ProductionExecutionPolicy(max_cost_per_run=10.0, max_daily_cost=40.0)
        svc.register_contract(
            ACTORS["carol"],
            CONTRACT.model_copy(
                update={"contract_version": "2.0.0", "production_execution_policy": policy}
            ),
        )
        rows = duckdb_dp.query_current_results(svc.dp_conn, TID)
        assert len(rows) == 20 and all(r["result_status"] == "READY" for r in rows)


def test_approval_rechecks_evidence_against_current_governance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    shutil.copytree(DEMO_DATA, datasets)
    with workspace(tmp_path, rows=20, datasets_dir=datasets) as svc:
        submit = partial(svc.submit_manifest_and_plan, ACTORS["alice"], authorised_budget_usd=5)
        with pytest.raises(ValidationPolicyError, match="not found"):
            submit(draft_id=draft(svc, INITIAL_PROMPT), acceptance_dataset_version="acc_missing")
        baseline = publish(svc, INITIAL_PROMPT)
        manifest, view, plan = submit(draft_id=draft(svc, PARTLY_RIGHT))
        stored = svc.get_acceptance_evidence_summary(ACTORS["bob"], manifest.release_id)
        assert view.gate_passed and isinstance(stored, AcceptanceEvidence)
        assert 0.70 <= stored.metrics.accuracy < 0.98
        approve = partial(
            svc.approve_manifest,
            ACTORS["bob"],
            release_id=manifest.release_id,
            plan_id=plan.plan_id,
            reason="review",
        )

        def register(version: str, **update: object) -> None:
            svc.register_contract(
                ACTORS["carol"],
                CONTRACT.model_copy(update={"contract_version": version, **update}),
            )

        # Each change after acceptance invalidates the stored evidence without re-inference.
        monkeypatch.setattr(evaluation_domain, "EVALUATION_IMPL_VERSION", "eval_v2")
        with pytest.raises(ValidationPolicyError, match="Evaluation implementation version"):
            approve(evidence_id=view.evidence_id)
        monkeypatch.undo()

        acceptance = datasets / "acceptance.jsonl"
        original = acceptance.read_text(encoding="utf-8")
        acceptance.write_text(original.replace("dopravce PPL", "dopravce DPD", 1), "utf-8")
        with pytest.raises(ValidationPolicyError, match="Acceptance dataset content changed"):
            approve(evidence_id=view.evidence_id)
        acceptance.write_text(original, encoding="utf-8")

        shutil.copy2(acceptance, datasets / "acceptance_acc_v2.jsonl")
        register("1.1.0", acceptance_dataset_version="acc_v2")
        with pytest.raises(ValidationPolicyError, match="Acceptance dataset version mismatch"):
            approve(evidence_id=view.evidence_id)

        evaluate = partial(
            svc.run_acceptance_evaluation, ACTORS["exec"], acceptance_dataset_version="acc_v2"
        )
        alone = evaluate(release_id=manifest.release_id)
        assert alone.baseline_evidence_id is None
        with pytest.raises(ValidationPolicyError, match="Comparable baseline acceptance evidence"):
            approve(evidence_id=alone.evidence_id)

        reference = evaluate(release_id=baseline)
        comparable = evaluate(release_id=manifest.release_id)
        assert comparable.baseline_evidence_id == reference.evidence_id

        # A threshold change reuses the same evidence, including at the exact boundary.
        evaluations = sqlite_cp.list_acceptance_evaluation_intents
        before = evaluations(svc.cp_conn, manifest.release_id)
        strict = CONTRACT.evaluation_thresholds.model_copy(update={"min_accuracy": 0.98})
        register("1.2.0", acceptance_dataset_version="acc_v2", evaluation_thresholds=strict)
        with pytest.raises(ValidationPolicyError, match="current contract governance gates"):
            approve(evidence_id=comparable.evidence_id)
        relaxed = strict.model_copy(update={"min_accuracy": comparable.metrics.accuracy})
        register("1.3.0", acceptance_dataset_version="acc_v2", evaluation_thresholds=relaxed)
        approve(evidence_id=comparable.evidence_id)
        assert evaluations(svc.cp_conn, manifest.release_id) == before
        assert ExecutionWorker(svc).process_once().published_generation == 2


def test_publication_faults_reconcile_after_later_publication(tmp_path: Path) -> None:
    with workspace(tmp_path) as svc:
        baseline = publish(svc, INITIAL_PROMPT)
        intent = approved(svc)
        owner = claim(svc, intent.intent_id)
        attempt = svc.run_materialisation_for_intent(
            ACTORS["exec"], intent_id=intent.intent_id, **owner
        )
        publish_attempt = partial(
            svc.publish_attempt, ACTORS["carol"], attempt_id=attempt.attempt_id, **owner
        )
        reconcile = partial(svc.reconcile_publication_intent, ACTORS["carol"])

        # A crash before the data-plane commit leaves the generation free for a retry.
        with read_only_history(svc.dp_conn), frozen_publication_status(svc.cp_conn):
            crash = pytest.raises(sqlite3.IntegrityError, publish_attempt)
        assert isinstance(crash.value.__context__, duckdb.CatalogException)
        [pending] = sqlite_cp.list_pending_publication_intents(svc.cp_conn)
        assert reconcile(publication_id=pending.publication_id).status == "FAILED"

        # The retry commits, then crashes before the control plane confirms it.
        with frozen_publication_status(svc.cp_conn):
            pytest.raises(sqlite3.IntegrityError, publish_attempt)
        committed = duckdb_dp.get_current_publication(svc.dp_conn, TID)
        assert committed and committed.generation == 2

        rollback = partial(
            svc.rollback_to_release,
            ACTORS["bob"],
            transformation_id=TID,
            target_release_id=baseline,
            expected_generation=2,
        )
        with pytest.raises(ValidationPolicyError, match="Rollback window expired"):
            rollback(reason="too late", now_override=utc_now() + timedelta(days=45))
        assert rollback(reason="publish generation 3 first").generation == 3

        # Reconciliation finds generation 2 in history; a stale writer of it loses.
        assert reconcile(publication_id=committed.publication_id).status == "CONFIRMED"
        loser = committed.model_copy(update={"publication_id": "pub_race_loser"})
        with pytest.raises(PublicationConflictError):
            duckdb_dp.commit_publication(svc.dp_conn, loser)


@pytest.mark.parametrize("cap", ["max_cost_per_run", "max_daily_cost"])
def test_rollback_reserves_before_any_inference(tmp_path: Path, cap: str) -> None:
    limits = {"max_cost_per_run": 5.0, "max_daily_cost": 20.0, cap: 0.000001}
    policy = ProductionExecutionPolicy(**limits)
    with workspace(
        tmp_path, CONTRACT.model_copy(update={"production_execution_policy": policy})
    ) as svc:
        release = publish(svc)
        duckdb_dp.update_source_conversation(
            svc.dp_conn, conversation_id="conv_001", language="en", text="Changed"
        )
        provider = Mock(side_effect=AssertionError("Inference without a reservation"))
        with pytest.raises(ValidationPolicyError, match="cap"):
            svc.rollback_to_release(
                ACTORS["bob"],
                transformation_id=TID,
                target_release_id=release,
                expected_generation=1,
                reason="cap",
                classify_fn=provider,
            )
        provider.assert_not_called()
        today = utc_now().date().isoformat()
        assert duckdb_dp.get_daily_production_spend_dp(svc.dp_conn, TID, today) == 0
        resolved = resolve_published_release(svc.dp_conn, TID)
        assert resolved.release_id == release
        assert len(pending_records_from_view(svc.dp_conn, resolved)) == 1


def test_invalid_output_fails_after_retries(tmp_path: Path) -> None:
    with workspace(tmp_path) as svc:
        publish(svc)
        duckdb_dp.insert_late_arrival(
            svc.dp_conn, conversation_id="conv_bad", language="en", text="__INVALID_JSON__"
        )
        for _ in range(CONTRACT.max_result_retries):
            svc.run_production_convergence(ACTORS["exec"], transformation_id=TID)
        rows = {r["input_record_id"]: r for r in duckdb_dp.query_current_results(svc.dp_conn, TID)}
        assert rows["conv_bad"]["result_status"] == "FAILED"
        assert rows["conv_bad"]["failure_error_code"] == "SCHEMA_VIOLATION"


def test_stale_worker_is_fenced_everywhere(tmp_path: Path) -> None:
    with workspace(tmp_path) as svc:
        cp = svc.cp_conn
        intent = approved(svc)
        plan, start = intent.execution_plan_id, utc_now()
        assert sqlite_cp.claim_next_execution_intent(
            cp, worker_id="stale", lease_seconds=0.05, now=start
        )
        old = ExecutionAttempt(
            attempt_id="att_stale",
            execution_plan_id=plan,
            execution_intent_id=intent.intent_id,
            transformation_id=TID,
            release_id=intent.release_id,
            source_snapshot_ref="source_version:1",
            estimated_cost_usd=0.05,
            started_at=start,
        )
        stale: dict[str, Any] = {"expected_worker_id": "stale", "expected_claim_generation": 1}
        assert sqlite_cp.create_attempt_and_reserve_budget(cp, old, reserve_usd=0.02, **stale)[0]

        fresh = ExecutionWorker(svc, worker_id="fresh", lease_seconds=60)
        assert not fresh.process_once(now=start).claimed  # The stale lease is still active.
        result = fresh.process_once(now=start + timedelta(seconds=60))
        assert (result.claim_generation, result.published_generation) == (2, 1)
        assert result.attempt_id

        fenced: list[Callable[[], object]] = [
            partial(
                sqlite_cp.renew_execution_intent_lease,
                cp,
                intent.intent_id,
                worker_id="stale",
                claim_generation=1,
            ),
            partial(
                sqlite_cp.reserve_additional_chunk_budget,
                cp,
                attempt_id=result.attempt_id,
                execution_plan_id=plan,
                chunk_reserve_usd=0.01,
                **stale,
            ),
            partial(
                sqlite_cp.settle_chunk_budget,
                cp,
                attempt_id=old.attempt_id,
                released_reserve_usd=0.02,
                actual_chunk_spend_usd=0.001,
                **stale,
            ),
            partial(
                sqlite_cp.finalize_execution_attempt,
                cp,
                old.attempt_id,
                state=AttemptState.SUCCEEDED,
                **stale,
            ),
            partial(
                sqlite_cp.update_execution_intent_status, cp, intent.intent_id, "FAILED", **stale
            ),
            partial(
                svc.publish_attempt,
                ACTORS["exec"],
                attempt_id=result.attempt_id,
                worker_id="stale",
                claim_generation=1,
            ),
        ]
        for call in fenced:
            with pytest.raises(StaleOwnershipError):
                call()

        # Even a direct data-plane commit by the stale publisher fails the generation check.
        current = duckdb_dp.get_current_publication(svc.dp_conn, TID)
        assert current
        bypass = current.model_copy(
            update={
                "publication_id": "pub_stale",
                "execution_attempt_id": old.attempt_id,
                "published_by": "stale",
            }
        )
        with pytest.raises(PublicationConflictError, match="Expected generation 0"):
            duckdb_dp.commit_publication(svc.dp_conn, bypass)
        assert sqlite_cp.get_execution_intent(cp, intent.intent_id).status == "COMPLETED"


def test_worker_reconciles_a_publication_without_repeating_inference(tmp_path: Path) -> None:
    with workspace(tmp_path) as svc:
        intent, start = approved(svc), utc_now()
        with frozen_publication_status(svc.cp_conn):
            pytest.raises(
                sqlite3.IntegrityError,
                ExecutionWorker(svc, lease_seconds=30).process_once,
                now=start,
            )
        assert duckdb_dp.get_current_generation(svc.dp_conn, TID) == 1
        attempt = sqlite_cp.get_latest_attempt_for_plan(svc.cp_conn, intent.execution_plan_id)

        provider = Mock(side_effect=AssertionError("Already published"))
        result = ExecutionWorker(svc).process_once(
            classify_fn=provider, now=start + timedelta(seconds=120)
        )
        provider.assert_not_called()
        assert attempt and result.attempt_id == attempt.attempt_id
        assert result.reconciled_existing_publication and result.published_generation == 1
        assert sqlite_cp.get_execution_intent(svc.cp_conn, intent.intent_id).status == "COMPLETED"
        assert sqlite_cp.list_pending_publication_intents(svc.cp_conn) == []


def test_standing_production_stops_at_the_daily_cap(tmp_path: Path) -> None:
    policy = ProductionExecutionPolicy(max_cost_per_run=0.012, max_daily_cost=0.013)
    with workspace(
        tmp_path, CONTRACT.model_copy(update={"production_execution_policy": policy})
    ) as svc:
        publish(svc, arrivals=8)
        provider = Mock(return_value=replace(REPLY, cost_usd=0.0012))
        run = partial(
            run_production_batch,
            svc.dp_conn,
            transformation_id=TID,
            classify_fn=provider,
            chunk_size=2,
        )
        run()
        assert run().stopped_by_cap
        assert pending_records_from_view(svc.dp_conn, resolve_published_release(svc.dp_conn, TID))
