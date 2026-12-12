"""Checkpoint B tests for acceptance evidence & governance binding (docs §6)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import semanticops.domain.evaluation as evaluation_domain
from semanticops.cli import INITIAL_PROMPT, UPDATED_PROMPT
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    AcceptanceEvidence,
    AuthorizationError,
    EvaluationThresholds,
    InferenceConfig,
    StakeholderAcceptanceView,
    TransformationContract,
    ValidationPolicyError,
    local_identities,
)
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.services.workflow import SemanticOpsService, load_source_jsonl

ROOT = Path(__file__).resolve().parents[2]


def _setup_workspace(
    tmp_path: Path, *, enable_mlflow: bool = False
) -> tuple[SemanticOpsService, TransformationContract, Path]:
    datasets_copy = tmp_path / "datasets"
    shutil.copytree(ROOT / "datasets", datasets_copy)
    contract = TransformationContract.from_yaml(ROOT / "contracts" / "customer_sentiment.yaml")
    ids = local_identities()
    svc = SemanticOpsService(
        cp_db_path=tmp_path / "cp.sqlite",
        dp_db_path=tmp_path / "dp.duckdb",
        datasets_dir=datasets_copy,
        mlflow_dir=(tmp_path / "mlruns") if enable_mlflow else None,
    )
    svc.register_contract(ids["carol"], contract)
    svc.seed_source_data(
        ids["carol"], load_source_jsonl(datasets_copy / "source_conversations.jsonl")
    )
    return svc, contract, datasets_copy


def test_threshold_change_between_acceptance_and_approval_without_reinference(
    tmp_path: Path,
) -> None:
    """Tightened contract thresholds block previously passing evidence with zero re-inference."""
    svc, contract, _ = _setup_workspace(tmp_path)
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        # Publish baseline gen 1 so baseline accuracy on acc_v1 is ~71.4% (passing 0.70 gate).
        d1 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=INITIAL_PROMPT,
            inference_config=cfg,
        )
        m1, ev1, p1 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d1.draft_id, authorised_budget_usd=5.0
        )
        assert ev1.gate_passed is True
        _, i1 = svc.approve_manifest(
            ids["bob"],
            release_id=m1.release_id,
            plan_id=p1.plan_id,
            evidence_id=ev1.evidence_id,
            reason="Publish gen 1",
        )
        att1 = svc.run_materialisation_for_intent(ids["exec"], intent_id=i1.intent_id)
        svc.publish_attempt(ids["carol"], attempt_id=att1.attempt_id)

        # Tighten accuracy threshold to 0.90 AFTER acceptance already ran on d1? Submit a
        # candidate with mixed sentiment wrong (accuracy < 1.0 but >= 0.70) so we test tightening.
        semi_prompt = INITIAL_PROMPT.replace(
            "Classify complaints about other companies as negative.",
            "Classify complaints about other companies as neutral.",
        ).replace(
            "Classify mixed sentiment as neutral.",
            "Classify mixed sentiment as negative.",
        )
        d2 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=semi_prompt,
            inference_config=cfg,
        )
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=5.0
        )
        assert ev2.gate_passed is True
        rev_ev2 = svc.get_acceptance_evidence_summary(ids["bob"], m2.release_id)
        assert isinstance(rev_ev2, AcceptanceEvidence)
        acc_val = rev_ev2.metrics.accuracy
        assert 0.70 <= acc_val < 0.98

        # Governance tightens min_accuracy above candidate's measured accuracy AFTER acceptance.
        strict_contract = contract.model_copy(
            update={
                "contract_version": "1.1.0",
                "evaluation_thresholds": EvaluationThresholds(
                    min_accuracy=0.98,
                    min_macro_f1=0.75,
                    min_structured_validity=0.99,
                    max_slice_regression=contract.evaluation_thresholds.max_slice_regression,
                ),
            }
        )
        svc.register_contract(ids["carol"], strict_contract)

        # Approval MUST re-evaluate stored metrics live and reject despite stored gate_passed=True.
        with pytest.raises(ValidationPolicyError, match="current contract governance gates"):
            svc.approve_manifest(
                ids["bob"],
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2.evidence_id,
                reason="Should fail tightened threshold",
            )

        # Relaxing threshold back below candidate's stored accuracy succeeds WITHOUT re-inference.
        intent_count_before = len(
            sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, m2.release_id)
        )
        relaxed_contract = strict_contract.model_copy(
            update={
                "contract_version": "1.2.0",
                "evaluation_thresholds": EvaluationThresholds(
                    min_accuracy=acc_val,
                    min_macro_f1=0.70,
                    min_structured_validity=0.99,
                    max_slice_regression=contract.evaluation_thresholds.max_slice_regression,
                ),
            }
        )
        svc.register_contract(ids["carol"], relaxed_contract)
        _, intent2 = svc.approve_manifest(
            ids["bob"],
            release_id=m2.release_id,
            plan_id=p2.plan_id,
            evidence_id=ev2.evidence_id,
            reason="Passes relaxed contract threshold without re-inference",
        )
        intent_count_after = len(
            sqlite_cp.list_acceptance_evaluation_intents(svc.cp_conn, m2.release_id)
        )
        assert intent_count_after == intent_count_before
        assert intent2.release_id == m2.release_id
        assert_invariants(svc.cp_conn, svc.dp_conn, relaxed_contract)
    finally:
        svc.close()


def test_dataset_version_content_impl_and_baseline_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dataset content mutation, version change, impl version bump, and stale baseline block."""
    svc, contract, datasets_copy = _setup_workspace(tmp_path)
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        # Unknown dataset version is rejected explicitly instead of silently falling back.
        d_bad = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=INITIAL_PROMPT,
            inference_config=cfg,
        )
        with pytest.raises(ValidationPolicyError, match="not found"):
            svc.submit_manifest_and_plan(
                ids["alice"],
                draft_id=d_bad.draft_id,
                authorised_budget_usd=5.0,
                acceptance_dataset_version="acc_nonexistent",
            )

        # Publish gen 1 on acc_v1.
        m1, ev1, p1 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d_bad.draft_id, authorised_budget_usd=5.0
        )
        _, i1 = svc.approve_manifest(
            ids["bob"],
            release_id=m1.release_id,
            plan_id=p1.plan_id,
            evidence_id=ev1.evidence_id,
            reason="Baseline gen 1",
        )
        att1 = svc.run_materialisation_for_intent(ids["exec"], intent_id=i1.intent_id)
        svc.publish_attempt(ids["carol"], attempt_id=att1.attempt_id)

        # Submit candidate gen 2 on acc_v1.
        d2 = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=cfg,
        )
        m2, ev2, p2 = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=d2.draft_id, authorised_budget_usd=5.0
        )

        # 1. Changed evaluation implementation version blocks approval until re-evaluated.
        monkeypatch.setattr(evaluation_domain, "EVALUATION_IMPL_VERSION", "eval_v2")
        with pytest.raises(ValidationPolicyError, match="Evaluation implementation version"):
            svc.approve_manifest(
                ids["bob"],
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2.evidence_id,
                reason="Stale eval impl",
            )
        monkeypatch.setattr(evaluation_domain, "EVALUATION_IMPL_VERSION", "eval_v1")

        # 2. Mutating acceptance.jsonl content under the same label acc_v1 invalidates evidence.
        acc_file = datasets_copy / "acceptance.jsonl"
        original_acc = acc_file.read_text(encoding="utf-8")
        mutated_acc = original_acc.replace("dopravce PPL", "dopravce DPD", 1)
        acc_file.write_text(mutated_acc, encoding="utf-8")
        with pytest.raises(ValidationPolicyError, match="Acceptance dataset content changed"):
            svc.approve_manifest(
                ids["bob"],
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2.evidence_id,
                reason="Mutated dataset content",
            )
        # Restore original acc_v1 content.
        acc_file.write_text(original_acc, encoding="utf-8")

        # 3. Switching contract to acc_v2 creates version mismatch AND tests incompatible baseline:
        shutil.copy2(acc_file, datasets_copy / "acceptance_acc_v2.jsonl")
        c_v2 = contract.model_copy(
            update={"contract_version": "1.1.0", "acceptance_dataset_version": "acc_v2"}
        )
        svc.register_contract(ids["carol"], c_v2)

        # Approving ev2 (which evaluated acc_v1) against acc_v2 contract is rejected.
        with pytest.raises(ValidationPolicyError, match="Acceptance dataset version mismatch"):
            svc.approve_manifest(
                ids["bob"],
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2.evidence_id,
                reason="Wrong dataset version",
            )

        # Evaluating ONLY candidate on acc_v2 without baseline acc_v2 evidence fails comparable
        # baseline check when slice regression thresholds exist.
        ev2_v2 = svc.run_acceptance_evaluation(
            ids["exec"], release_id=m2.release_id, acceptance_dataset_version="acc_v2"
        )
        assert ev2_v2.baseline_evidence_id is None
        with pytest.raises(ValidationPolicyError, match="Comparable baseline acceptance evidence"):
            svc.approve_manifest(
                ids["bob"],
                release_id=m2.release_id,
                plan_id=p2.plan_id,
                evidence_id=ev2_v2.evidence_id,
                reason="Missing baseline evidence on acc_v2",
            )

        # Re-evaluating BOTH baseline m1 and candidate m2 on acc_v2 makes them comparable -> OK!
        ev1_v2 = svc.run_acceptance_evaluation(
            ids["exec"], release_id=m1.release_id, acceptance_dataset_version="acc_v2"
        )
        ev2_v2_comp = svc.run_acceptance_evaluation(
            ids["exec"], release_id=m2.release_id, acceptance_dataset_version="acc_v2"
        )
        assert ev2_v2_comp.baseline_release_id == m1.release_id
        assert ev2_v2_comp.baseline_evidence_id == ev1_v2.evidence_id
        _, i2 = svc.approve_manifest(
            ids["bob"],
            release_id=m2.release_id,
            plan_id=p2.plan_id,
            evidence_id=ev2_v2_comp.evidence_id,
            reason="Comparable acc_v2 baseline + candidate evidence",
        )
        att2 = svc.run_materialisation_for_intent(ids["exec"], intent_id=i2.intent_id)
        pub2 = svc.publish_attempt(ids["carol"], attempt_id=att2.attempt_id)
        assert pub2.generation == 2
        assert_invariants(svc.cp_conn, svc.dp_conn, c_v2)
        assert duckdb_dp.get_current_generation(svc.dp_conn, c_v2.transformation_id) == 2
    finally:
        svc.close()


def test_stakeholder_cannot_access_acceptance_metrics_on_submit_or_mlflow(
    tmp_path: Path,
) -> None:
    """Stakeholder receives StakeholderAcceptanceView on submit and restricted MLflow separation."""
    svc, contract, _ = _setup_workspace(tmp_path, enable_mlflow=True)
    ids = local_identities()
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    try:
        draft = svc.create_draft(
            ids["alice"],
            transformation_id=contract.transformation_id,
            prompt_text=INITIAL_PROMPT,
            inference_config=cfg,
        )
        exp_run = svc.run_draft_evaluation(
            ids["alice"], draft_id=draft.draft_id, dataset_kind="exploration"
        )
        m1, ev_view, _ = svc.submit_manifest_and_plan(
            ids["alice"], draft_id=draft.draft_id, authorised_budget_usd=5.0
        )
        assert isinstance(ev_view, StakeholderAcceptanceView)
        assert not hasattr(ev_view, "metrics")
        assert not hasattr(ev_view, "confusion_matrix")

        # Stakeholder still cannot access detailed acceptance failure rows.
        with pytest.raises(AuthorizationError):
            svc.get_acceptance_failure_details(ids["alice"], ev_view.evidence_id)

        # Reviewer sees aggregate AcceptanceEvidence; acceptance MLflow logged to separate exp.
        rev_ev = svc.get_acceptance_evidence_summary(ids["bob"], m1.release_id)
        assert isinstance(rev_ev, AcceptanceEvidence)
        assert rev_ev.acceptance_dataset_hash
        assert rev_ev.evaluation_policy_hash
        assert rev_ev.evaluation_impl_version == "eval_v1"
        assert rev_ev.mlflow_run_id is not None
        assert exp_run.mlflow_run_id is not None

        # Verify MLflow keeps exploration and restricted acceptance in distinct experiments.
        import mlflow

        mlflow.set_tracking_uri((tmp_path / "mlruns").resolve().as_uri())
        acc_run = mlflow.get_run(rev_ev.mlflow_run_id)
        draft_run = mlflow.get_run(exp_run.mlflow_run_id)
        assert acc_run.info.experiment_id != draft_run.info.experiment_id
        acc_exp = mlflow.get_experiment(acc_run.info.experiment_id)
        assert acc_exp is not None
        assert acc_exp.name.endswith("-acceptance-restricted")
    finally:
        svc.close()
