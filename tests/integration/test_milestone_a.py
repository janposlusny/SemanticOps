"""Milestone A end-to-end tests: 8-step lifecycle, invariants, acceptance isolation, onboarding."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.onboarding import after_pipeline, before_pipeline
from semanticops.cli import INITIAL_PROMPT, UPDATED_PROMPT
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    AcceptanceEvidence,
    AuthorizationError,
    InferenceConfig,
    StakeholderAcceptanceView,
    TransformationContract,
    local_identities,
)
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.services.workflow import SemanticOpsService, load_source_jsonl


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_milestone_a_end_to_end_lifecycle_and_invariants(tmp_path: Path) -> None:  # noqa: PLR0915
    root = _repo_root()
    contract = TransformationContract.from_yaml(root / "contracts" / "customer_sentiment.yaml")
    ids = local_identities()
    alice = ids["alice"]
    bob = ids["bob"]
    carol = ids["carol"]
    dana = ids["dana"]
    exec_sp = ids["exec"]
    alice_dual = ids["alice_dual"]

    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=root / "datasets",
        mlflow_dir=tmp_path / "mlruns",
    )
    try:
        # Step 1: Seed Czech and English conversations.
        svc.register_contract(carol, contract)
        source_rows = load_source_jsonl(root / "datasets" / "source_conversations.jsonl")
        svc.seed_source_data(carol, source_rows)
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Step 2: Materialise and publish initial release (generation 1).
        cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
        d1 = svc.create_draft(
            alice,
            transformation_id=contract.transformation_id,
            prompt_text=INITIAL_PROMPT,
            inference_config=cfg,
            notes="Initial release",
        )
        m1, ev1, p1 = svc.submit_manifest_and_plan(
            alice, draft_id=d1.draft_id, authorised_budget_usd=5.0
        )
        assert ev1.gate_passed is True
        _, i1 = svc.approve_manifest(
            bob,
            release_id=m1.release_id,
            plan_id=p1.plan_id,
            evidence_id=ev1.evidence_id,
            reason="Initial release",
        )
        att1 = svc.run_materialisation_for_intent(exec_sp, intent_id=i1.intent_id)
        pub1 = svc.publish_attempt(carol, attempt_id=att1.attempt_id)
        assert pub1.generation == 1
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        gen1_rows = {
            r["input_record_id"]: r
            for r in duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)
        }
        assert len(gen1_rows) == 20
        assert gen1_rows["conv_001"]["sentiment"] == "negative"
        assert gen1_rows["conv_002"]["sentiment"] == "negative"

        # Step 3: Draft, change directive, evaluate exploration & validation.
        d2 = svc.create_draft(
            alice,
            transformation_id=contract.transformation_id,
            prompt_text=INITIAL_PROMPT,
            inference_config=cfg,
        )
        d2 = svc.update_draft(
            alice,
            draft_id=d2.draft_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
            notes="Third-party complaints -> neutral",
        )
        exp_run = svc.run_draft_evaluation(alice, draft_id=d2.draft_id, dataset_kind="exploration")
        val_run = svc.run_draft_evaluation(alice, draft_id=d2.draft_id, dataset_kind="validation")
        assert sqlite_cp.list_drafts(svc.cp_conn, contract.transformation_id) == [d2, d1]
        assert sqlite_cp.list_evaluation_runs(svc.cp_conn, d2.draft_id) == [val_run, exp_run]
        assert exp_run.executed_by == d2.created_by == alice.user_id
        assert exp_run.metrics.accuracy == 1.0
        assert val_run.metrics.accuracy == 1.0
        assert exp_run.mlflow_run_id is not None
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Step 4: Freeze & submit manifest and execution plan; acceptance runs.
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            alice, draft_id=d2.draft_id, authorised_budget_usd=5.0
        )
        assert m2.prompt_version != m1.prompt_version
        assert isinstance(ev2, StakeholderAcceptanceView)
        assert not hasattr(ev2, "metrics")
        assert ev2.gate_passed is True
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Invariant 10: stakeholder sees pass/fail only (no metrics) & cannot read failure details.
        sh_view = svc.get_acceptance_evidence_summary(alice, m2.release_id)
        assert isinstance(sh_view, StakeholderAcceptanceView)
        assert not hasattr(sh_view, "metrics")
        rev_view = svc.get_acceptance_evidence_summary(bob, m2.release_id)
        assert isinstance(rev_view, AcceptanceEvidence)
        assert rev_view.metrics.valid_outputs == rev_view.metrics.total_examples
        assert rev_view.metrics.accuracy == 1.0
        with pytest.raises(AuthorizationError):
            svc.get_acceptance_failure_details(alice, ev2.evidence_id)
        # Governance can inspect acceptance failure details.
        failures = svc.get_acceptance_failure_details(dana, ev1.evidence_id)
        assert failures and all(f.predicted_sentiment != f.expected_sentiment for f in failures)

        # Step 5: Self-approval refused, then approved by Bob.
        with pytest.raises(AuthorizationError):
            svc.approve_manifest(
                alice_dual,
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2.evidence_id,
                reason="Self-approval must fail",
            )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        _, i2 = svc.approve_manifest(
            bob,
            release_id=m2.release_id,
            plan_id=p2.plan_id,
            evidence_id=ev2.evidence_id,
            reason="Verified improved accuracy and gates",
        )
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Step 6: Materialisation via durable intent.
        att2 = svc.run_materialisation_for_intent(exec_sp, intent_id=i2.intent_id)
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Step 7: Publish generation 2.
        pub2 = svc.publish_attempt(carol, attempt_id=att2.attempt_id)
        assert pub2.generation == 2
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)

        # Step 8: Verify changed classifications in published read model.
        gen2_rows = {
            r["input_record_id"]: r
            for r in duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)
        }
        assert gen2_rows["conv_001"]["sentiment"] == "neutral"
        assert gen2_rows["conv_002"]["sentiment"] == "neutral"
        assert gen2_rows["conv_003"]["sentiment"] == "neutral"
        assert gen2_rows["conv_004"]["sentiment"] == "neutral"
        assert gen2_rows["conv_005"]["sentiment"] == "neutral"
        # Non-third-party records remain consistent (e.g. prompt injection still negative).
        assert gen2_rows["conv_013"]["sentiment"] == "negative"
        assert gen2_rows["conv_014"]["sentiment"] == "negative"
        assert_invariants(svc.cp_conn, svc.dp_conn, contract)
    finally:
        svc.close()


def test_onboarding_after_pipeline_converges_new_record(tmp_path: Path) -> None:
    root = _repo_root()
    contract = TransformationContract.from_yaml(root / "contracts" / "customer_sentiment.yaml")
    ids = local_identities()
    dp_path = tmp_path / "dp.duckdb"

    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=dp_path,
        datasets_dir=root / "datasets",
        mlflow_dir=None,
    )
    try:
        svc.register_contract(ids["carol"], contract)
        source_rows = load_source_jsonl(root / "datasets" / "source_conversations.jsonl")
        svc.seed_source_data(ids["carol"], source_rows)
        cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
        d = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        m, ev, p = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d.draft_id, authorised_budget_usd=5.0
        )
        _, intent = svc.approve_manifest(
            ids["bob"],
            release_id=m.release_id,
            plan_id=p.plan_id,
            evidence_id=ev.evidence_id,
            reason="Approve for onboarding test",
        )
        att = svc.run_materialisation_for_intent(ids["exec"], intent_id=intent.intent_id)
        svc.publish_attempt(ids["carol"], attempt_id=att.attempt_id)

        # Insert a brand-new conversation (including NULL language) -> shows as PENDING in view.
        svc.seed_source_data(
            ids["carol"],
            [
                {
                    "conversation_id": "conv_021",
                    "language": "cs",
                    "text": "Skvělý nákup, vše proběhlo na jedničku!",
                    "updated_at": "2026-12-02T08:00:00Z",
                },
                {
                    "conversation_id": "conv_022",
                    "language": None,
                    "text": "Everything worked smoothly, super helpful!",
                    "updated_at": "2026-12-02T08:05:00Z",
                },
            ],
        )
        pending_view = {
            r["input_record_id"]: r
            for r in duckdb_dp.query_current_results(svc.dp_conn, contract.transformation_id)
        }
        assert pending_view["conv_021"]["result_status"] == "PENDING"
        assert pending_view["conv_022"]["result_status"] == "PENDING"
    finally:
        svc.close()

    before_pipeline.run_pipeline(dp_path)
    old = {
        r["conversation_id"]: r["sentiment"] for r in before_pipeline.read_legacy_outputs(dp_path)
    }
    inserted = after_pipeline.run_pipeline(dp_path)
    assert inserted == 2
    rows = {r["input_record_id"]: r for r in after_pipeline.read_published_outputs(dp_path)}
    assert old["conv_001"] == "negative" and rows["conv_001"]["sentiment"] == "neutral"
    assert rows["conv_021"]["result_status"] == "READY"
    assert rows["conv_021"]["sentiment"] == "positive"
    assert rows["conv_022"]["result_status"] == "READY"
    assert rows["conv_022"]["sentiment"] == "positive"

    # Verify all invariants (including Invariant 9 producer attribution) after onboarding run.
    svc_check = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=dp_path,
        datasets_dir=root / "datasets",
        mlflow_dir=None,
    )
    try:
        assert_invariants(svc_check.cp_conn, svc_check.dp_conn, contract)
    finally:
        svc_check.close()
