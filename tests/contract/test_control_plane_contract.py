"""Shared behavioural contract tests for control-plane persistence (ADR-0003, ADR-0006).

Future Phase 2 Lakebase (PostgreSQL) adapters must satisfy this exact contract suite
in addition to workspace OAuth/scale-to-zero integration tests.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from semanticops.domain.models import (
    AttemptState,
    Authorisation,
    AuthorisationKind,
    ExecutionAttempt,
    ExecutionIntent,
    ExecutionPlan,
    InferenceConfig,
    ManifestState,
    PublicationIntent,
    TransformationContract,
    TransformationManifest,
    utc_now,
)
from semanticops.persistence import sqlite_cp


def _sample_manifest(contract: TransformationContract, release_id: str) -> TransformationManifest:
    cfg = InferenceConfig(model_endpoint="local-rule-classifier-v1")
    return TransformationManifest(
        release_id=release_id,
        transformation_id=contract.transformation_id,
        contract_version=contract.contract_version,
        prompt_version=f"pv_{release_id}",
        prompt_text=(
            "Classify customer conversation sentiment.\nClassify mixed sentiment as neutral."
        ),
        model_endpoint=cfg.model_endpoint,
        model_revision=cfg.model_revision,
        inference_config=cfg,
        pre_processing_version=contract.pre_processing_version,
        post_processing_version=contract.post_processing_version,
        source_table=contract.source_table,
        source_record_id=contract.source_record_id,
        input_fields=contract.input_fields,
        deletion_semantics=contract.deletion_semantics,
        allowed_models=contract.allowed_models,
        inference_param_ranges=contract.inference_param_ranges,
        coverage_tolerance=contract.coverage_tolerance,
        non_published_retention_days=contract.non_published_retention_days,
        rollback_policy=contract.rollback_policy,
        max_result_retries=contract.max_result_retries,
        production_execution_policy=contract.production_execution_policy,
        base_release_id=None,
        submitted_by="user_alice",
        submitted_at=utc_now(),
        state=ManifestState.SUBMITTED,
    )


def test_cp_contract_partial_unique_publication_intents_and_retry(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    contract = TransformationContract.from_yaml(root / "contracts" / "customer_sentiment.yaml")
    cp = sqlite_cp.connect_cp(tmp_path / "cp.sqlite")
    sqlite_cp.init_cp_schema(cp)

    manifest = _sample_manifest(contract, "rel_cp_1")
    sqlite_cp.insert_manifest(cp, manifest)
    auth = Authorisation(
        authorisation_id="auth_cp_1",
        transformation_id=contract.transformation_id,
        kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
        actor_id="user_bob",
        actor_email="bob@company.example",
        reason="Approve",
        release_id="rel_cp_1",
        expected_generation=0,
        created_at=utc_now(),
    )
    sqlite_cp.save_authorisation(cp, auth)

    # Active PENDING intent blocks a second concurrent active intent at expected_generation=0.
    i1 = PublicationIntent(
        publication_id="pub_cp_1",
        transformation_id=contract.transformation_id,
        release_id="rel_cp_1",
        authorisation_id="auth_cp_1",
        authorisation_kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
        expected_generation=0,
        status="PENDING",
        created_by="user_carol",
        created_at=utc_now(),
    )
    sqlite_cp.create_publication_intent(cp, i1)

    i2 = i1.model_copy(update={"publication_id": "pub_cp_2"})
    with pytest.raises(sqlite3.IntegrityError):
        sqlite_cp.create_publication_intent(cp, i2)

    # Once reconciled to FAILED, a legitimate retry at expected_generation=0 is unblocked.
    sqlite_cp.update_publication_intent_status(cp, "pub_cp_1", "FAILED")
    sqlite_cp.create_publication_intent(cp, i2)
    assert sqlite_cp.get_publication_intent(cp, "pub_cp_2").status == "PENDING"
    cp.close()


def test_cp_contract_cumulative_budget_reservation_across_attempts(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    contract = TransformationContract.from_yaml(root / "contracts" / "customer_sentiment.yaml")
    cp = sqlite_cp.connect_cp(tmp_path / "cp.sqlite")
    sqlite_cp.init_cp_schema(cp)

    sqlite_cp.insert_manifest(cp, _sample_manifest(contract, "rel_cp_2"))
    plan = ExecutionPlan(
        plan_id="plan_cp_1",
        transformation_id=contract.transformation_id,
        release_id="rel_cp_2",
        snapshot_policy="latest",
        authorised_budget_usd=0.05,
        coverage_tolerance=0.0,
        expected_publication_generation=0,
        created_by="user_alice",
        created_at=utc_now(),
    )
    sqlite_cp.save_execution_plan(cp, plan)
    auth = Authorisation(
        authorisation_id="auth_cp_2",
        transformation_id=contract.transformation_id,
        kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
        actor_id="user_bob",
        actor_email="bob@company.example",
        reason="Approve",
        release_id="rel_cp_2",
        execution_plan_id="plan_cp_1",
        expected_generation=0,
        created_at=utc_now(),
    )
    sqlite_cp.save_authorisation(cp, auth)
    intent = ExecutionIntent(
        intent_id="xint_cp_1",
        transformation_id=contract.transformation_id,
        execution_plan_id="plan_cp_1",
        release_id="rel_cp_2",
        authorisation_id="auth_cp_2",
        idempotency_token="tok_cp_1",
        created_by="user_bob",
        created_at=utc_now(),
    )
    sqlite_cp.create_execution_intent(cp, intent)

    att1 = ExecutionAttempt(
        attempt_id="att_cp_1",
        execution_plan_id="plan_cp_1",
        execution_intent_id="xint_cp_1",
        transformation_id=contract.transformation_id,
        release_id="rel_cp_2",
        started_at=utc_now(),
    )
    ok, _ = sqlite_cp.create_attempt_and_reserve_budget(cp, att1, reserve_usd=0.03)
    assert ok is True
    sqlite_cp.finalize_execution_attempt(
        cp, "att_cp_1", state=AttemptState.FAILED, recorded_spend_usd=0.03
    )

    # Attempt 2 trying to reserve 0.03 exceeds cumulative 0.05 -> BUDGET_EXHAUSTED.
    att2 = att1.model_copy(update={"attempt_id": "att_cp_2"})
    ok2, rem = sqlite_cp.create_attempt_and_reserve_budget(cp, att2, reserve_usd=0.03)
    assert ok2 is False
    assert rem == pytest.approx(0.02)
    assert sqlite_cp.get_execution_attempt(cp, "att_cp_2").state == AttemptState.BUDGET_EXHAUSTED
    cp.close()
