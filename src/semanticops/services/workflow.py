"""Domain services enforcing RBAC, governance, chunked budgets, reconciliation & rollback."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import duckdb

import semanticops.domain.evaluation as evaluation_domain
from semanticops.domain.evaluation import (
    EvalPrediction,
    compute_dataset_content_hash,
    compute_evaluation_metrics,
    compute_evaluation_policy_hash,
    evaluate_gates,
    resolve_acceptance_dataset_path,
)
from semanticops.domain.hashing import (
    compute_input_revision,
    estimate_worst_case_record_cost_usd,
)
from semanticops.domain.models import (
    AcceptanceEvaluationIntent,
    AcceptanceEvidence,
    AcceptanceFailureDetail,
    ActorContext,
    AttemptState,
    AuditEvent,
    Authorisation,
    AuthorisationKind,
    AuthorizationError,
    CostBoundViolationError,
    Draft,
    EvaluationMetrics,
    EvaluationRun,
    ExecutionAttempt,
    ExecutionIntent,
    ExecutionPlan,
    InferenceConfig,
    InferenceOutcome,
    ManifestState,
    PublicationIntent,
    PublicationRecord,
    Role,
    StakeholderAcceptanceView,
    StaleOwnershipError,
    StateTransitionError,
    TransformationContract,
    TransformationManifest,
    ValidationPolicyError,
    utc_now,
)
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil, usd_to_micros_floor
from semanticops.inference.fake import (
    InferenceResult,
    UnsupportedConfigurationError,
    classify_text,
)
from semanticops.persistence import duckdb_dp, mlflow_local, sqlite_cp
from semanticops.persistence.duckdb_dp import WriteSummary
from semanticops.pipeline import (
    ResolvedRelease,
    begin_production_run,
    records_missing_results,
    resolve_plan_release,
    resolve_published_release,
    run_production_batch,
    write_results,
)


class SimulatedCrashError(RuntimeError):
    """Raised by FaultInjector to simulate a process crash at a cross-store boundary."""


@dataclass
class FaultInjector:
    """Explicit fault-injection hooks for Milestone B cross-store failure testing."""

    crash_after_claim: bool = False
    crash_after_chunks: int | None = None
    fail_before_publication_write: bool = False
    crash_after_publication_write: bool = False
    on_after_chunk: Callable[[int], None] | None = None
    on_before_write_results: Callable[[int], None] | None = None


@dataclass(frozen=True)
class EvalDatasetRow:
    record_id: str
    language: str
    text: str
    expected_sentiment: str
    slice_name: str


def load_eval_dataset(path: Path) -> list[EvalDatasetRow]:
    rows: list[EvalDatasetRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        rows.append(
            EvalDatasetRow(
                record_id=str(raw["record_id"]),
                language=str(raw["language"]),
                text=str(raw["text"]),
                expected_sentiment=str(raw["expected_sentiment"]),
                slice_name=str(raw.get("slice", "standard")),
            )
        )
    return rows


def load_source_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _require_role(actor: ActorContext, allowed: set[Role], action: str) -> None:
    if actor.roles.isdisjoint(allowed):
        raise AuthorizationError(
            f"Actor {actor.email} ({sorted(r.value for r in actor.roles)}) "
            f"is not authorised for '{action}'"
        )


def _filter_acceptance_evidence_for_actor(
    actor: ActorContext, ev: AcceptanceEvidence
) -> StakeholderAcceptanceView | AcceptanceEvidence:
    """Restrict acceptance metrics, confusion matrix, and slice scores from stakeholders."""
    privileged = {Role.REVIEWER, Role.OPERATOR, Role.GOVERNANCE, Role.EXECUTION}
    if actor.roles.isdisjoint(privileged):
        return StakeholderAcceptanceView(
            evidence_id=ev.evidence_id,
            transformation_id=ev.transformation_id,
            release_id=ev.release_id,
            acceptance_dataset_version=ev.acceptance_dataset_version,
            gate_passed=ev.gate_passed,
            gate_outcomes=ev.gate_outcomes,
            created_at=ev.created_at,
        )
    return ev


def _validate_config_against_spec(
    config: InferenceConfig, spec: TransformationContract | TransformationManifest
) -> None:
    if config.model_endpoint not in spec.allowed_models:
        raise UnsupportedConfigurationError(
            f"Model {config.model_endpoint!r} not in allowed_models {spec.allowed_models}"
        )
    temp_range = spec.inference_param_ranges.temperature
    if not (temp_range.min <= config.temperature <= temp_range.max):
        raise UnsupportedConfigurationError(
            f"Temperature {config.temperature} outside [{temp_range.min}, {temp_range.max}]"
        )
    tok_range = spec.inference_param_ranges.max_tokens
    if not (tok_range.min <= config.max_tokens <= tok_range.max):
        raise UnsupportedConfigurationError(
            f"max_tokens {config.max_tokens} outside [{tok_range.min}, {tok_range.max}]"
        )


class SemanticOpsService:
    """Application domain services coordinating SQLite CP, DuckDB DP, and local MLflow."""

    def __init__(
        self,
        *,
        cp_db_path: Path,
        dp_db_path: Path,
        datasets_dir: Path,
        mlflow_dir: Path | None = None,
        acceptance_lease_seconds: float = 300.0,
        dp_conn: duckdb.DuckDBPyConnection | None = None,
        owns_dp_conn: bool | None = None,
    ) -> None:
        self.cp_conn = sqlite_cp.connect_cp(cp_db_path)
        sqlite_cp.init_cp_schema(self.cp_conn)
        self._owns_dp_conn = (dp_conn is None) if owns_dp_conn is None else owns_dp_conn
        if dp_conn is None:
            self.dp_conn = duckdb_dp.connect_dp(dp_db_path)
            duckdb_dp.init_dp_schema(self.dp_conn)
        else:
            self.dp_conn = dp_conn
            self.dp_conn.execute("SET TimeZone = 'UTC'")
        self.datasets_dir = datasets_dir
        self.mlflow_dir = mlflow_dir
        self.acceptance_lease_seconds = acceptance_lease_seconds

    def close(self) -> None:
        self.cp_conn.close()
        if getattr(self, "_owns_dp_conn", True):
            self.dp_conn.close()

    def _audit(
        self,
        *,
        transformation_id: str,
        event_type: str,
        actor: ActorContext,
        object_id: str,
        details: dict[str, Any],
        acting_principal: str = "semanticops-app-sp",
    ) -> None:
        # Never log raw conversation text in audit events (ADR-0005).
        sqlite_cp.record_audit_event(
            self.cp_conn,
            AuditEvent(
                event_id=f"evt_{uuid.uuid4().hex[:12]}",
                transformation_id=transformation_id,
                event_type=event_type,
                actor_user_id=actor.user_id,
                actor_email=actor.email,
                acting_principal=acting_principal,
                object_id=object_id,
                details_json=json.dumps(details, sort_keys=True),
                created_at=utc_now(),
            ),
        )

    def register_contract(
        self, actor: ActorContext, contract: TransformationContract
    ) -> TransformationContract:
        _require_role(actor, {Role.OPERATOR, Role.GOVERNANCE}, "register_contract")
        try:
            prev = sqlite_cp.get_latest_contract(self.cp_conn, contract.transformation_id)
        except KeyError:
            prev = None
        if prev is not None and (
            prev.source_table != contract.source_table
            or prev.source_record_id != contract.source_record_id
            or prev.input_fields != contract.input_fields
            or prev.deletion_semantics != contract.deletion_semantics
        ):
            raise ValidationPolicyError(
                "Changing source_table, source_record_id, input_fields, or deletion_semantics "
                "requires a new transformation_id (ADR-0009)"
            )
        sqlite_cp.save_contract(self.cp_conn, contract)
        if duckdb_dp.get_current_publication(self.dp_conn, contract.transformation_id) is None:
            duckdb_dp.ensure_current_results_view(self.dp_conn, contract)
        self._audit(
            transformation_id=contract.transformation_id,
            event_type="CONTRACT_REGISTERED",
            actor=actor,
            object_id=contract.contract_version,
            details={"source_table": contract.source_table},
        )
        return contract

    def seed_source_data(self, actor: ActorContext, rows: list[dict[str, Any]]) -> int:
        _require_role(actor, {Role.OPERATOR, Role.EXECUTION}, "seed_source_data")
        return duckdb_dp.seed_source_conversations(self.dp_conn, rows)

    def create_draft(
        self,
        actor: ActorContext,
        *,
        transformation_id: str,
        prompt_text: str,
        inference_config: InferenceConfig,
        notes: str = "",
    ) -> Draft:
        _require_role(actor, {Role.STAKEHOLDER, Role.OPERATOR}, "create_draft")
        contract = sqlite_cp.get_latest_contract(self.cp_conn, transformation_id)
        _validate_config_against_spec(inference_config, contract)
        now = utc_now()
        draft = Draft(
            draft_id=f"drf_{uuid.uuid4().hex[:12]}",
            transformation_id=transformation_id,
            prompt_text=prompt_text,
            inference_config=inference_config,
            notes=notes,
            created_by=actor.user_id,
            created_at=now,
            updated_at=now,
        )
        sqlite_cp.save_draft(self.cp_conn, draft)
        self._audit(
            transformation_id=transformation_id,
            event_type="DRAFT_CREATED",
            actor=actor,
            object_id=draft.draft_id,
            details={"model_endpoint": inference_config.model_endpoint},
        )
        return draft

    def update_draft(
        self,
        actor: ActorContext,
        *,
        draft_id: str,
        prompt_text: str,
        inference_config: InferenceConfig,
        notes: str = "",
    ) -> Draft:
        _require_role(actor, {Role.STAKEHOLDER, Role.OPERATOR}, "update_draft")
        draft = sqlite_cp.get_draft(self.cp_conn, draft_id)
        contract = sqlite_cp.get_latest_contract(self.cp_conn, draft.transformation_id)
        _validate_config_against_spec(inference_config, contract)
        updated = draft.model_copy(
            update={
                "prompt_text": prompt_text,
                "inference_config": inference_config,
                "notes": notes,
                "updated_at": utc_now(),
            }
        )
        sqlite_cp.save_draft(self.cp_conn, updated)
        self._audit(
            transformation_id=draft.transformation_id,
            event_type="DRAFT_UPDATED",
            actor=actor,
            object_id=draft.draft_id,
            details={"model_endpoint": inference_config.model_endpoint},
        )
        return updated

    def _reserve_eval_cost_micros(
        self,
        *,
        dataset_rows: list[EvalDatasetRow],
        prompt_text: str,
        inference_config: InferenceConfig,
        contract: TransformationContract,
    ) -> tuple[list[int], int]:
        _validate_config_against_spec(inference_config, contract)
        item_reserves = [
            usd_to_micros_ceil(
                estimate_worst_case_record_cost_usd(
                    {"language": row.language, "text": row.text},
                    prompt_text,
                    inference_config,
                    contract.cost_limits.max_cost_per_token_usd,
                    per_request_overhead_tokens=contract.cost_limits.per_request_overhead_tokens,
                    bound_safety_multiplier=contract.cost_limits.bound_safety_multiplier,
                )
            )
            for row in dataset_rows
        ]
        total_reserve = sum(item_reserves)
        max_eval_micros = usd_to_micros_floor(contract.cost_limits.max_eval_cost)
        if total_reserve > max_eval_micros:
            raise ValidationPolicyError(
                f"Estimated acceptance reserve ${micros_to_usd(total_reserve):.4f} exceeds "
                f"contract limit ${contract.cost_limits.max_eval_cost:.4f}"
            )
        return item_reserves, total_reserve

    def _run_dataset_inference(
        self,
        *,
        dataset_rows: list[EvalDatasetRow],
        prompt_text: str,
        inference_config: InferenceConfig,
        spec: TransformationContract | TransformationManifest,
        classify_fn: Callable[[str, str, str, InferenceConfig], InferenceResult] | None = None,
    ) -> list[EvalPrediction]:
        _validate_config_against_spec(inference_config, spec)
        infer = classify_fn or (
            lambda text, language, prompt_text, config: classify_text(
                text=text, language=language, prompt_text=prompt_text, config=config
            )
        )
        predictions: list[EvalPrediction] = []
        for row in dataset_rows:
            res = infer(
                row.text,
                row.language,
                prompt_text,
                inference_config,
            )
            predictions.append(
                EvalPrediction(
                    record_id=row.record_id,
                    expected_sentiment=row.expected_sentiment,
                    slice_name=row.slice_name,
                    output=res.output,
                    error_code=res.error_code,
                    tokens=res.prompt_tokens + res.completion_tokens,
                    cost_usd=res.cost_usd,
                    latency_ms=res.latency_ms,
                )
            )
        return predictions

    def _current_published_distribution(self, transformation_id: str) -> dict[str, float] | None:
        pub = duckdb_dp.get_current_publication(self.dp_conn, transformation_id)
        if pub is None:
            return None
        rows = duckdb_dp.query_current_results(self.dp_conn, transformation_id)
        ready = [r["sentiment"] for r in rows if r["result_status"] == "READY" and r["sentiment"]]
        if not ready:
            return None
        total = len(ready)
        return {
            lbl: round(sum(1 for s in ready if s == lbl) / total, 4)
            for lbl in ("positive", "neutral", "negative")
        }

    def run_draft_evaluation(
        self,
        actor: ActorContext,
        *,
        draft_id: str,
        dataset_kind: Literal["exploration", "validation"],
        dataset_version: str = "v1",
    ) -> EvaluationRun:
        _require_role(actor, {Role.STAKEHOLDER, Role.OPERATOR}, "run_draft_evaluation")
        draft = sqlite_cp.get_draft(self.cp_conn, draft_id)
        contract = sqlite_cp.get_latest_contract(self.cp_conn, draft.transformation_id)
        dataset_rows = load_eval_dataset(self.datasets_dir / f"{dataset_kind}.jsonl")
        predictions = self._run_dataset_inference(
            dataset_rows=dataset_rows,
            prompt_text=draft.prompt_text,
            inference_config=draft.inference_config,
            spec=contract,
        )
        baseline_dist = self._current_published_distribution(draft.transformation_id)
        metrics, _ = compute_evaluation_metrics(predictions, baseline_distribution=baseline_dist)
        if metrics.total_cost_usd > contract.cost_limits.max_eval_cost:
            raise ValidationPolicyError(
                f"Evaluation cost ${metrics.total_cost_usd:.4f} exceeds contract limit "
                f"${contract.cost_limits.max_eval_cost:.4f}"
            )

        mlflow_run_id: str | None = None
        if self.mlflow_dir is not None:
            mlflow_run_id = mlflow_local.log_evaluation_to_mlflow(
                tracking_dir=self.mlflow_dir,
                experiment_name=f"semanticops-{draft.transformation_id}",
                run_name=f"{dataset_kind}-{draft.draft_id}",
                params={
                    "dataset_kind": dataset_kind,
                    "dataset_version": dataset_version,
                    "draft_id": draft.draft_id,
                    "model_endpoint": draft.inference_config.model_endpoint,
                },
                metrics=metrics,
                tags={"semanticops.actor_email": actor.email},
            )

        run = EvaluationRun(
            eval_run_id=f"eval_{uuid.uuid4().hex[:12]}",
            transformation_id=draft.transformation_id,
            draft_id=draft.draft_id,
            dataset_kind=dataset_kind,
            dataset_version=dataset_version,
            prompt_text=draft.prompt_text,
            inference_config=draft.inference_config,
            metrics=metrics,
            mlflow_run_id=mlflow_run_id,
            executed_by=actor.user_id,
            created_at=utc_now(),
        )
        sqlite_cp.save_evaluation_run(self.cp_conn, run)
        self._audit(
            transformation_id=draft.transformation_id,
            event_type="DRAFT_EVALUATED",
            actor=actor,
            object_id=run.eval_run_id,
            details={
                "dataset_kind": dataset_kind,
                "accuracy": metrics.accuracy,
                "macro_f1": metrics.macro_f1,
            },
        )
        return run

    def reclaim_expired_acceptance_intents(
        self,
        actor: ActorContext,
        *,
        transformation_id: str | None = None,
        release_id: str | None = None,
        now: datetime | None = None,
    ) -> int:
        """Reclaim expired acceptance evaluation leases (converting reserves to uncertain spend)."""
        _require_role(
            actor,
            {Role.OPERATOR, Role.EXECUTION, Role.GOVERNANCE},
            "reclaim_expired_acceptance_intents",
        )
        return sqlite_cp.reclaim_expired_acceptance_intents(
            self.cp_conn,
            transformation_id=transformation_id,
            release_id=release_id,
            now=now,
        )

    def _execute_acceptance_evaluation(
        self,
        *,
        manifest: TransformationManifest,
        contract: TransformationContract,
        eval_intent: AcceptanceEvaluationIntent,
        acc_rows: list[EvalDatasetRow],
        dataset_hash: str,
        item_reserves_micros: list[int],
        eval_reserve_micros: int,
        audit_actor: ActorContext,
        audit_event_type: str,
        audit_details_base: dict[str, Any],
        classify_fn: Callable[[str, str, str, InferenceConfig], InferenceResult] | None = None,
    ) -> AcceptanceEvidence:
        """Run acceptance inference outside DB txns, then persist evidence in Transaction 2."""
        assert not self.cp_conn.in_transaction, "Inference must run outside control-plane tx"
        eval_impl_version = evaluation_domain.EVALUATION_IMPL_VERSION
        eval_policy_hash = compute_evaluation_policy_hash(contract)
        infer = classify_fn or (
            lambda text, language, prompt_text, config: classify_text(
                text=text, language=language, prompt_text=prompt_text, config=config
            )
        )
        predictions: list[EvalPrediction] = []
        confirmed_micros = 0
        in_flight_idx: int | None = None
        max_eval_micros = usd_to_micros_floor(contract.cost_limits.max_eval_cost)

        try:
            baseline_release_id: str | None = manifest.base_release_id
            baseline_evidence_id: str | None = None
            baseline_metrics: EvaluationMetrics | None = None
            baseline_dist: dict[str, float] | None = None
            if manifest.base_release_id:
                prev_ev = sqlite_cp.get_comparable_acceptance_evidence(
                    self.cp_conn,
                    release_id=manifest.base_release_id,
                    acceptance_dataset_version=eval_intent.acceptance_dataset_version,
                    acceptance_dataset_hash=dataset_hash,
                    evaluation_impl_version=eval_impl_version,
                )
                if prev_ev is not None:
                    baseline_evidence_id = prev_ev.evidence_id
                    baseline_metrics = prev_ev.metrics
                    baseline_dist = prev_ev.metrics.distribution

            for idx, row in enumerate(acc_rows):
                assert not self.cp_conn.in_transaction
                in_flight_idx = idx
                res = infer(
                    row.text,
                    row.language,
                    manifest.prompt_text,
                    manifest.inference_config,
                )
                in_flight_idx = None
                confirmed_micros += usd_to_micros_ceil(res.cost_usd)
                predictions.append(
                    EvalPrediction(
                        record_id=row.record_id,
                        expected_sentiment=row.expected_sentiment,
                        slice_name=row.slice_name,
                        output=res.output,
                        error_code=res.error_code,
                        tokens=res.prompt_tokens + res.completion_tokens,
                        cost_usd=res.cost_usd,
                        latency_ms=res.latency_ms,
                    )
                )
        except Exception as exc:
            uncertain_micros = (
                item_reserves_micros[in_flight_idx] if in_flight_idx is not None else 0
            )
            sqlite_cp.fail_acceptance_evaluation_intent(
                self.cp_conn,
                eval_intent.eval_intent_id,
                confirmed_spend_usd=micros_to_usd(confirmed_micros),
                uncertain_spend_usd=micros_to_usd(uncertain_micros),
                error_message=str(exc),
                cost_bound_violated=False,
                expected_worker_id=eval_intent.worker_id,
                expected_claim_generation=eval_intent.claim_generation,
            )
            raise

        if confirmed_micros > eval_reserve_micros or confirmed_micros > max_eval_micros:
            bound_limit = micros_to_usd(min(eval_reserve_micros, max_eval_micros))
            msg = (
                f"Acceptance inference spend ${micros_to_usd(confirmed_micros):.6f} exceeded "
                f"reserved/allowed bound ${bound_limit:.6f}"
            )
            sqlite_cp.fail_acceptance_evaluation_intent(
                self.cp_conn,
                eval_intent.eval_intent_id,
                confirmed_spend_usd=micros_to_usd(confirmed_micros),
                uncertain_spend_usd=0.0,
                error_message=msg,
                cost_bound_violated=True,
                expected_worker_id=eval_intent.worker_id,
                expected_claim_generation=eval_intent.claim_generation,
            )
            self._audit(
                transformation_id=manifest.transformation_id,
                event_type="ACCEPTANCE_COST_BOUND_VIOLATED",
                actor=audit_actor,
                object_id=manifest.release_id,
                details={
                    "eval_intent_id": eval_intent.eval_intent_id,
                    "confirmed_spend_usd": micros_to_usd(confirmed_micros),
                },
            )
            raise CostBoundViolationError(msg)

        metrics, details = compute_evaluation_metrics(
            predictions, baseline_distribution=baseline_dist
        )
        gate_outcomes, gate_passed = evaluate_gates(
            metrics, contract, baseline_metrics=baseline_metrics
        )

        mlflow_run_id: str | None = None
        if self.mlflow_dir is not None:
            mlflow_run_id = mlflow_local.log_evaluation_to_mlflow(
                tracking_dir=self.mlflow_dir,
                experiment_name=f"semanticops-{manifest.transformation_id}-acceptance-restricted",
                run_name=f"acceptance-{manifest.release_id}",
                params={
                    "dataset_kind": "acceptance",
                    "dataset_version": eval_intent.acceptance_dataset_version,
                    "dataset_hash": dataset_hash,
                    "evaluation_policy_hash": eval_policy_hash,
                    "evaluation_impl_version": eval_impl_version,
                    "baseline_release_id": baseline_release_id or "",
                    "baseline_evidence_id": baseline_evidence_id or "",
                    "release_id": manifest.release_id,
                },
                metrics=metrics,
                tags={"semanticops.gate_passed": str(gate_passed)},
            )

        evidence = AcceptanceEvidence(
            evidence_id=f"ev_{uuid.uuid4().hex[:12]}",
            transformation_id=manifest.transformation_id,
            release_id=manifest.release_id,
            acceptance_dataset_version=eval_intent.acceptance_dataset_version,
            acceptance_dataset_hash=dataset_hash,
            evaluation_policy_hash=eval_policy_hash,
            evaluation_impl_version=eval_impl_version,
            baseline_release_id=baseline_release_id,
            baseline_evidence_id=baseline_evidence_id,
            metrics=metrics,
            gate_outcomes=gate_outcomes,
            gate_passed=gate_passed,
            mlflow_run_id=mlflow_run_id,
            created_at=utc_now(),
        )

        # Transaction 2: atomically persist evidence, complete intent, and record audit event.
        try:
            with sqlite_cp.transaction(self.cp_conn, immediate=True):
                sqlite_cp.save_acceptance_evidence(self.cp_conn, evidence, details)
                sqlite_cp.complete_acceptance_evaluation_intent(
                    self.cp_conn,
                    eval_intent.eval_intent_id,
                    evidence_id=evidence.evidence_id,
                    confirmed_spend_usd=micros_to_usd(confirmed_micros),
                    expected_worker_id=eval_intent.worker_id,
                    expected_claim_generation=eval_intent.claim_generation,
                )
                self._audit(
                    transformation_id=manifest.transformation_id,
                    event_type=audit_event_type,
                    actor=audit_actor,
                    object_id=manifest.release_id,
                    details={
                        **audit_details_base,
                        "eval_intent_id": eval_intent.eval_intent_id,
                        "evidence_id": evidence.evidence_id,
                        "gate_passed": evidence.gate_passed,
                    },
                )
        except StaleOwnershipError:
            raise
        except Exception as exc:
            sqlite_cp.fail_acceptance_evaluation_intent(
                self.cp_conn,
                eval_intent.eval_intent_id,
                confirmed_spend_usd=micros_to_usd(confirmed_micros),
                uncertain_spend_usd=0.0,
                error_message=str(exc),
                cost_bound_violated=False,
                expected_worker_id=eval_intent.worker_id,
                expected_claim_generation=eval_intent.claim_generation,
            )
            raise

        return evidence

    def submit_manifest_and_plan(
        self,
        actor: ActorContext,
        *,
        draft_id: str,
        authorised_budget_usd: float,
        acceptance_dataset_version: str | None = None,
        snapshot_policy: str = "latest_at_attempt_start_retained_7d",
        classify_fn: Callable[[str, str, str, InferenceConfig], InferenceResult] | None = None,
    ) -> tuple[
        TransformationManifest, StakeholderAcceptanceView | AcceptanceEvidence, ExecutionPlan
    ]:
        """Two-transaction submission: reserve/freeze in Tx1, infer outside, persist in Tx2."""
        _require_role(actor, {Role.STAKEHOLDER, Role.OPERATOR}, "submit_manifest_and_plan")
        draft = sqlite_cp.get_draft(self.cp_conn, draft_id)
        contract = sqlite_cp.get_latest_contract(self.cp_conn, draft.transformation_id)
        _validate_config_against_spec(draft.inference_config, contract)
        resolved_dataset_version = acceptance_dataset_version or contract.acceptance_dataset_version

        if authorised_budget_usd > contract.cost_limits.max_reprocessing_cost:
            raise ValidationPolicyError(
                f"Requested budget ${authorised_budget_usd:.2f} exceeds contract limit "
                f"${contract.cost_limits.max_reprocessing_cost:.2f}"
            )

        release_id = TransformationManifest.compute_release_id(
            transformation_id=contract.transformation_id,
            contract_version=contract.contract_version,
            prompt_text=draft.prompt_text,
            inference_config=draft.inference_config,
            pre_processing_version=contract.pre_processing_version,
            post_processing_version=contract.post_processing_version,
        )

        acc_path = resolve_acceptance_dataset_path(self.datasets_dir, resolved_dataset_version)
        acc_rows = load_eval_dataset(acc_path)
        dataset_hash = compute_dataset_content_hash(acc_rows)
        item_reserves_micros, eval_reserve_micros = self._reserve_eval_cost_micros(
            dataset_rows=acc_rows,
            prompt_text=draft.prompt_text,
            inference_config=draft.inference_config,
            contract=contract,
        )

        # Read data-plane publication state outside SQLite write transaction.
        current_pub = duckdb_dp.get_current_publication(self.dp_conn, draft.transformation_id)
        is_published = duckdb_dp.is_release_published(self.dp_conn, release_id)
        base_release_id = current_pub.release_id if current_pub else None
        expected_gen = current_pub.generation if current_pub else 0

        # Transaction 1: validate submission state & rate limit, freeze/resubmit, create intent.
        with sqlite_cp.transaction(self.cp_conn, immediate=True):
            try:
                existing = sqlite_cp.get_manifest(self.cp_conn, release_id)
            except KeyError:
                existing = None

            now = utc_now()
            sqlite_cp.reclaim_expired_acceptance_intents(
                self.cp_conn, release_id=release_id, now=now
            )
            is_recovery_or_new = False
            if existing is None:
                is_recovery_or_new = True
                manifest_candidate: TransformationManifest | None = TransformationManifest(
                    release_id=release_id,
                    transformation_id=contract.transformation_id,
                    contract_version=contract.contract_version,
                    prompt_version=f"pv_{release_id[:8]}",
                    prompt_text=draft.prompt_text,
                    model_endpoint=draft.inference_config.model_endpoint,
                    model_revision=draft.inference_config.model_revision,
                    inference_config=draft.inference_config,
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
                    max_cost_per_token_usd=contract.cost_limits.max_cost_per_token_usd,
                    per_request_overhead_tokens=contract.cost_limits.per_request_overhead_tokens,
                    bound_safety_multiplier=contract.cost_limits.bound_safety_multiplier,
                    bound_guarantee=contract.cost_limits.bound_guarantee,
                    production_execution_policy=contract.production_execution_policy,
                    base_release_id=base_release_id,
                    submitted_by=actor.user_id,
                    submitted_at=now,
                    state=ManifestState.SUBMITTED,
                )
            else:
                latest_plan = sqlite_cp.get_plan_for_release(self.cp_conn, release_id)
                same_gen_submitted = (
                    existing.state == ManifestState.SUBMITTED
                    and latest_plan is not None
                    and latest_plan.expected_publication_generation == expected_gen
                )
                if same_gen_submitted:
                    assert latest_plan is not None
                    has_ev = sqlite_cp.has_comparable_acceptance_evidence(
                        self.cp_conn,
                        release_id=release_id,
                        acceptance_dataset_version=resolved_dataset_version,
                        acceptance_dataset_hash=dataset_hash,
                        evaluation_impl_version=evaluation_domain.EVALUATION_IMPL_VERSION,
                        baseline_release_id=base_release_id,
                    )
                    has_active = sqlite_cp.has_active_acceptance_intent(
                        self.cp_conn, release_id, resolved_dataset_version
                    )
                    if has_ev or has_active:
                        raise StateTransitionError(
                            f"Manifest {release_id} already exists in state {existing.state.value}"
                        )
                    manifest_candidate = None
                elif not is_published and (
                    latest_plan is None
                    or latest_plan.expected_publication_generation != expected_gen
                    or existing.state
                    in (
                        ManifestState.REJECTED,
                        ManifestState.WITHDRAWN,
                        ManifestState.SUPERSEDED,
                    )
                ):
                    manifest_candidate = None
                else:
                    raise StateTransitionError(
                        f"Manifest {release_id} already exists in state {existing.state.value}"
                    )

            recent_runs = sqlite_cp.count_recent_acceptance_runs(
                self.cp_conn,
                contract.transformation_id,
                resolved_dataset_version,
                contract.acceptance_rate_limit.window_hours,
            )
            if recent_runs >= contract.acceptance_rate_limit.max_runs:
                raise ValidationPolicyError(
                    f"Acceptance rate limit reached ({recent_runs}/"
                    f"{contract.acceptance_rate_limit.max_runs} runs in "
                    f"{contract.acceptance_rate_limit.window_hours}h)"
                )

            if is_recovery_or_new:
                assert manifest_candidate is not None
                manifest = manifest_candidate
                sqlite_cp.insert_manifest(self.cp_conn, manifest)
                plan = ExecutionPlan(
                    plan_id=f"plan_{uuid.uuid4().hex[:12]}",
                    transformation_id=contract.transformation_id,
                    release_id=manifest.release_id,
                    scope="full_history",
                    snapshot_policy=snapshot_policy,
                    authorised_budget_usd=authorised_budget_usd,
                    coverage_tolerance=contract.coverage_tolerance,
                    expected_publication_generation=expected_gen,
                    created_by=actor.user_id,
                    created_at=now,
                )
                sqlite_cp.save_execution_plan(self.cp_conn, plan)
            elif existing is not None and (
                existing.state == ManifestState.SUBMITTED
                and latest_plan is not None
                and latest_plan.expected_publication_generation == expected_gen
            ):
                # Recover previous failed submission without orphaned manifest or plan.
                manifest = existing
                plan = latest_plan
            else:
                sqlite_cp.resubmit_manifest_state(
                    self.cp_conn,
                    release_id,
                    submitted_by=actor.user_id,
                    submitted_at=now,
                    base_release_id=base_release_id,
                )
                manifest = sqlite_cp.get_manifest(self.cp_conn, release_id)
                plan = ExecutionPlan(
                    plan_id=f"plan_{uuid.uuid4().hex[:12]}",
                    transformation_id=contract.transformation_id,
                    release_id=manifest.release_id,
                    scope="full_history",
                    snapshot_policy=snapshot_policy,
                    authorised_budget_usd=authorised_budget_usd,
                    coverage_tolerance=contract.coverage_tolerance,
                    expected_publication_generation=expected_gen,
                    created_by=actor.user_id,
                    created_at=now,
                )
                sqlite_cp.save_execution_plan(self.cp_conn, plan)

            lease_secs = float(getattr(self, "acceptance_lease_seconds", 300.0))
            eval_intent = AcceptanceEvaluationIntent(
                eval_intent_id=f"evint_{uuid.uuid4().hex[:12]}",
                transformation_id=contract.transformation_id,
                release_id=manifest.release_id,
                execution_plan_id=plan.plan_id,
                acceptance_dataset_version=resolved_dataset_version,
                status="RUNNING",
                reserved_budget_usd=micros_to_usd(eval_reserve_micros),
                worker_id=f"acc_{uuid.uuid4().hex[:8]}",
                lease_expires_at=now + timedelta(seconds=lease_secs),
                claim_generation=1,
                created_by=actor.user_id,
                created_at=now,
            )
            sqlite_cp.create_acceptance_evaluation_intent(self.cp_conn, eval_intent)

        evidence = self._execute_acceptance_evaluation(
            manifest=manifest,
            contract=contract,
            eval_intent=eval_intent,
            acc_rows=acc_rows,
            dataset_hash=dataset_hash,
            item_reserves_micros=item_reserves_micros,
            eval_reserve_micros=eval_reserve_micros,
            audit_actor=actor,
            audit_event_type="MANIFEST_SUBMITTED",
            audit_details_base={
                "plan_id": plan.plan_id,
                "acceptance_dataset_version": resolved_dataset_version,
                "acceptance_dataset_hash": dataset_hash,
            },
            classify_fn=classify_fn,
        )
        return manifest, _filter_acceptance_evidence_for_actor(actor, evidence), plan

    def run_acceptance_evaluation(
        self,
        actor: ActorContext,
        *,
        release_id: str,
        acceptance_dataset_version: str | None = None,
        classify_fn: Callable[[str, str, str, InferenceConfig], InferenceResult] | None = None,
    ) -> AcceptanceEvidence:
        _require_role(actor, {Role.EXECUTION, Role.GOVERNANCE}, "run_acceptance_evaluation")
        manifest = sqlite_cp.get_manifest(self.cp_conn, release_id)
        contract = sqlite_cp.get_latest_contract(self.cp_conn, manifest.transformation_id)
        resolved_dataset_version = acceptance_dataset_version or contract.acceptance_dataset_version
        acc_path = resolve_acceptance_dataset_path(self.datasets_dir, resolved_dataset_version)
        acc_rows = load_eval_dataset(acc_path)
        dataset_hash = compute_dataset_content_hash(acc_rows)
        item_reserves_micros, eval_reserve_micros = self._reserve_eval_cost_micros(
            dataset_rows=acc_rows,
            prompt_text=manifest.prompt_text,
            inference_config=manifest.inference_config,
            contract=contract,
        )

        # Transaction 1: reclaim expired leases, reserve rate-limit slot + evaluation intent.
        with sqlite_cp.transaction(self.cp_conn, immediate=True):
            now = utc_now()
            sqlite_cp.reclaim_expired_acceptance_intents(
                self.cp_conn, release_id=manifest.release_id, now=now
            )
            recent_runs = sqlite_cp.count_recent_acceptance_runs(
                self.cp_conn,
                manifest.transformation_id,
                resolved_dataset_version,
                contract.acceptance_rate_limit.window_hours,
            )
            if recent_runs >= contract.acceptance_rate_limit.max_runs:
                raise ValidationPolicyError(
                    f"Acceptance rate limit reached ({recent_runs}/"
                    f"{contract.acceptance_rate_limit.max_runs} runs in "
                    f"{contract.acceptance_rate_limit.window_hours}h)"
                )
            lease_secs = float(getattr(self, "acceptance_lease_seconds", 300.0))
            eval_intent = AcceptanceEvaluationIntent(
                eval_intent_id=f"evint_{uuid.uuid4().hex[:12]}",
                transformation_id=manifest.transformation_id,
                release_id=manifest.release_id,
                execution_plan_id=None,
                acceptance_dataset_version=resolved_dataset_version,
                status="RUNNING",
                reserved_budget_usd=micros_to_usd(eval_reserve_micros),
                worker_id=f"acc_{uuid.uuid4().hex[:8]}",
                lease_expires_at=now + timedelta(seconds=lease_secs),
                claim_generation=1,
                created_by=actor.user_id,
                created_at=now,
            )
            sqlite_cp.create_acceptance_evaluation_intent(self.cp_conn, eval_intent)

        return self._execute_acceptance_evaluation(
            manifest=manifest,
            contract=contract,
            eval_intent=eval_intent,
            acc_rows=acc_rows,
            dataset_hash=dataset_hash,
            item_reserves_micros=item_reserves_micros,
            eval_reserve_micros=eval_reserve_micros,
            audit_actor=actor,
            audit_event_type="ACCEPTANCE_EVALUATED",
            audit_details_base={
                "acceptance_dataset_version": resolved_dataset_version,
                "acceptance_dataset_hash": dataset_hash,
            },
            classify_fn=classify_fn,
        )

    def get_acceptance_evidence_summary(
        self, actor: ActorContext, release_id: str
    ) -> StakeholderAcceptanceView | AcceptanceEvidence | None:
        """Stakeholders get pass/fail only; reviewers/operators/governance get aggregate metrics."""
        _require_role(
            actor,
            {Role.STAKEHOLDER, Role.REVIEWER, Role.OPERATOR, Role.GOVERNANCE},
            "get_acceptance_evidence_summary",
        )
        ev = sqlite_cp.get_latest_acceptance_evidence(self.cp_conn, release_id)
        if ev is None:
            return None
        return _filter_acceptance_evidence_for_actor(actor, ev)

    def get_acceptance_failure_details(
        self, actor: ActorContext, evidence_id: str
    ) -> list[AcceptanceFailureDetail]:
        """Restricted strictly to governance identities (Invariant 10)."""
        _require_role(actor, {Role.GOVERNANCE}, "get_acceptance_failure_details")
        return sqlite_cp.get_acceptance_details_raw(self.cp_conn, evidence_id)

    def approve_manifest(
        self,
        actor: ActorContext,
        *,
        release_id: str,
        plan_id: str,
        evidence_id: str,
        reason: str,
    ) -> tuple[Authorisation, ExecutionIntent]:
        """Atomically approve a submitted manifest, enforce non-self-approval, and emit intent."""
        manifest_pre = sqlite_cp.get_manifest(self.cp_conn, release_id)
        contract = sqlite_cp.get_latest_contract(self.cp_conn, manifest_pre.transformation_id)
        _require_role(actor, set(contract.approval_policy.required_roles), "approve_manifest")

        # Read data-plane publication & current dataset hash before acquiring SQLite write lock.
        current_pub = duckdb_dp.get_current_publication(
            self.dp_conn, manifest_pre.transformation_id
        )
        current_gen = current_pub.generation if current_pub else 0
        acc_path = resolve_acceptance_dataset_path(
            self.datasets_dir, contract.acceptance_dataset_version
        )
        current_dataset_hash = compute_dataset_content_hash(load_eval_dataset(acc_path))
        expected_impl_version = evaluation_domain.EVALUATION_IMPL_VERSION
        token = f"mat_{plan_id}_{release_id}"[:64]

        with sqlite_cp.transaction(self.cp_conn, immediate=True):
            manifest = sqlite_cp.get_manifest(self.cp_conn, release_id)
            existing_auth = sqlite_cp.get_authorisation_for_plan(self.cp_conn, plan_id)
            if (
                manifest.state == ManifestState.APPROVED
                and existing_auth is not None
                and existing_auth.actor_id == actor.user_id
                and existing_auth.release_id == release_id
                and existing_auth.acceptance_evidence_id == evidence_id
            ):
                existing_intent = sqlite_cp.get_execution_intent_by_token(self.cp_conn, token)
                if existing_intent is not None:
                    return existing_auth, existing_intent

            if manifest.state != ManifestState.SUBMITTED:
                raise StateTransitionError(
                    f"Cannot approve manifest {release_id} in state {manifest.state.value}"
                )
            if (
                contract.approval_policy.forbid_self_approval
                and actor.user_id == manifest.submitted_by
            ):
                raise AuthorizationError(
                    f"Self-approval forbidden by contract: {actor.user_id} submitted {release_id}"
                )

            plan = sqlite_cp.get_execution_plan(self.cp_conn, plan_id)
            if plan.release_id != release_id:
                raise ValidationPolicyError("ExecutionPlan does not match release_id")
            if plan.expected_publication_generation != current_gen:
                raise StateTransitionError(
                    f"Stale plan expected generation {plan.expected_publication_generation}, "
                    f"current is {current_gen}"
                )

            evidence = sqlite_cp.get_acceptance_evidence_by_id(self.cp_conn, evidence_id)
            if evidence is None or evidence.release_id != release_id:
                raise ValidationPolicyError(
                    f"Acceptance evidence {evidence_id} not bound to {release_id}"
                )
            if evidence.acceptance_dataset_version != contract.acceptance_dataset_version:
                raise ValidationPolicyError(
                    f"Acceptance dataset version mismatch: evidence used "
                    f"'{evidence.acceptance_dataset_version}', contract requires "
                    f"'{contract.acceptance_dataset_version}'; new acceptance evaluation required"
                )
            if evidence.acceptance_dataset_hash != current_dataset_hash:
                raise ValidationPolicyError(
                    "Acceptance dataset content changed since evaluation "
                    f"(evidence={evidence.acceptance_dataset_hash}, "
                    f"current={current_dataset_hash}); new acceptance evaluation required"
                )
            if evidence.evaluation_impl_version != expected_impl_version:
                raise ValidationPolicyError(
                    f"Evaluation implementation version mismatch: evidence used "
                    f"'{evidence.evaluation_impl_version}', current is '{expected_impl_version}'; "
                    "new acceptance evaluation required"
                )

            baseline_ev: AcceptanceEvidence | None = None
            if current_pub is not None:
                if (
                    manifest.base_release_id != current_pub.release_id
                    or evidence.baseline_release_id != current_pub.release_id
                ):
                    raise ValidationPolicyError(
                        "Acceptance evidence baseline does not match published release "
                        f"{current_pub.release_id}; new acceptance evaluation required"
                    )
                if (
                    contract.evaluation_thresholds.max_slice_regression
                    or evidence.baseline_evidence_id is not None
                ):
                    if evidence.baseline_evidence_id is None:
                        raise ValidationPolicyError(
                            "Comparable baseline acceptance evidence required for published "
                            f"release {current_pub.release_id}; re-evaluate baseline and candidate"
                        )
                    baseline_ev = sqlite_cp.get_acceptance_evidence_by_id(
                        self.cp_conn, evidence.baseline_evidence_id
                    )
                    if (
                        baseline_ev is None
                        or baseline_ev.release_id != current_pub.release_id
                        or baseline_ev.acceptance_dataset_version
                        != evidence.acceptance_dataset_version
                        or baseline_ev.acceptance_dataset_hash != current_dataset_hash
                        or baseline_ev.evaluation_impl_version != expected_impl_version
                    ):
                        raise ValidationPolicyError(
                            "Baseline acceptance evidence is missing or incompatible with current "
                            "dataset/implementation; re-evaluate baseline and candidate"
                        )

            # Re-evaluate stored aggregate metrics against current governance thresholds without
            # re-running inference (never blindly trust stored gate_passed).
            live_outcomes, live_passed = evaluate_gates(
                evidence.metrics,
                contract,
                baseline_metrics=baseline_ev.metrics if baseline_ev else None,
            )
            if not live_passed:
                raise ValidationPolicyError(
                    f"Acceptance evidence fails current contract governance gates: {live_outcomes}"
                )

            sqlite_cp.update_manifest_state(
                self.cp_conn, release_id, ManifestState.SUBMITTED, ManifestState.APPROVED
            )
            auth = Authorisation(
                authorisation_id=f"auth_{uuid.uuid4().hex[:12]}",
                transformation_id=contract.transformation_id,
                kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
                actor_id=actor.user_id,
                actor_email=actor.email,
                reason=reason,
                release_id=release_id,
                acceptance_evidence_id=evidence_id,
                execution_plan_id=plan_id,
                expected_generation=plan.expected_publication_generation,
                created_at=utc_now(),
            )
            sqlite_cp.save_authorisation(self.cp_conn, auth)

            exec_intent = ExecutionIntent(
                intent_id=f"xint_{uuid.uuid4().hex[:12]}",
                transformation_id=contract.transformation_id,
                execution_plan_id=plan_id,
                release_id=release_id,
                authorisation_id=auth.authorisation_id,
                idempotency_token=token,
                status="PENDING",
                created_by=actor.user_id,
                created_at=utc_now(),
            )
            sqlite_cp.create_execution_intent(self.cp_conn, exec_intent)
            self._audit(
                transformation_id=contract.transformation_id,
                event_type="MANIFEST_APPROVED",
                actor=actor,
                object_id=release_id,
                details={
                    "authorisation_id": auth.authorisation_id,
                    "intent_id": exec_intent.intent_id,
                },
            )
        return auth, exec_intent

    def reject_manifest(
        self, actor: ActorContext, *, release_id: str, reason: str
    ) -> TransformationManifest:
        manifest = sqlite_cp.get_manifest(self.cp_conn, release_id)
        contract = sqlite_cp.get_latest_contract(self.cp_conn, manifest.transformation_id)
        _require_role(actor, set(contract.approval_policy.required_roles), "reject_manifest")
        with sqlite_cp.transaction(self.cp_conn, immediate=True):
            sqlite_cp.update_manifest_state(
                self.cp_conn, release_id, ManifestState.SUBMITTED, ManifestState.REJECTED
            )
            self._audit(
                transformation_id=contract.transformation_id,
                event_type="MANIFEST_REJECTED",
                actor=actor,
                object_id=release_id,
                details={"reason": reason},
            )
        return sqlite_cp.get_manifest(self.cp_conn, release_id)

    def withdraw_manifest(
        self, actor: ActorContext, *, release_id: str, reason: str
    ) -> TransformationManifest:
        _require_role(actor, {Role.STAKEHOLDER, Role.OPERATOR}, "withdraw_manifest")
        manifest = sqlite_cp.get_manifest(self.cp_conn, release_id)
        with sqlite_cp.transaction(self.cp_conn, immediate=True):
            sqlite_cp.update_manifest_state(
                self.cp_conn, release_id, ManifestState.SUBMITTED, ManifestState.WITHDRAWN
            )
            self._audit(
                transformation_id=manifest.transformation_id,
                event_type="MANIFEST_WITHDRAWN",
                actor=actor,
                object_id=release_id,
                details={"reason": reason},
            )
        return sqlite_cp.get_manifest(self.cp_conn, release_id)

    def authorise_budget_extension(
        self,
        actor: ActorContext,
        *,
        plan_id: str,
        additional_budget_usd: float,
        reason: str,
    ) -> Authorisation:
        _require_role(actor, {Role.REVIEWER, Role.OPERATOR}, "authorise_budget_extension")
        if additional_budget_usd <= 0:
            raise ValidationPolicyError("additional_budget_usd must be > 0")
        plan = sqlite_cp.get_execution_plan(self.cp_conn, plan_id)
        auth = Authorisation(
            authorisation_id=f"auth_{uuid.uuid4().hex[:12]}",
            transformation_id=plan.transformation_id,
            kind=AuthorisationKind.CONTINUE_AFTER_BUDGET_EXHAUSTION,
            actor_id=actor.user_id,
            actor_email=actor.email,
            reason=reason,
            release_id=plan.release_id,
            execution_plan_id=plan_id,
            budget_amount_usd=additional_budget_usd,
            created_at=utc_now(),
        )
        with sqlite_cp.transaction(self.cp_conn, immediate=True):
            sqlite_cp.save_authorisation(self.cp_conn, auth)
            self._audit(
                transformation_id=plan.transformation_id,
                event_type="BUDGET_EXTENSION_AUTHORISED",
                actor=actor,
                object_id=plan_id,
                details={"additional_budget_usd": additional_budget_usd},
            )
        return auth

    def retry_materialisation(
        self, actor: ActorContext, *, plan_id: str, reason: str
    ) -> ExecutionIntent:
        _require_role(actor, {Role.OPERATOR, Role.EXECUTION}, "retry_materialisation")
        with sqlite_cp.transaction(self.cp_conn, immediate=True):
            plan = sqlite_cp.get_execution_plan(self.cp_conn, plan_id)
            manifest = sqlite_cp.get_manifest(self.cp_conn, plan.release_id)
            if manifest.state != ManifestState.APPROVED:
                raise StateTransitionError(f"Manifest {plan.release_id} is not APPROVED")
            existing_auth = sqlite_cp.get_authorisation_for_plan(self.cp_conn, plan_id)
            if existing_auth is None:
                raise StateTransitionError(f"Missing approval authorisation for plan {plan_id}")

            retry_auth = Authorisation(
                authorisation_id=f"auth_{uuid.uuid4().hex[:12]}",
                transformation_id=plan.transformation_id,
                kind=AuthorisationKind.RETRY_MATERIALISATION,
                actor_id=actor.user_id,
                actor_email=actor.email,
                reason=reason,
                release_id=plan.release_id,
                execution_plan_id=plan_id,
                expected_generation=existing_auth.expected_generation,
                created_at=utc_now(),
            )
            sqlite_cp.save_authorisation(self.cp_conn, retry_auth)
            intent = ExecutionIntent(
                intent_id=f"xint_{uuid.uuid4().hex[:12]}",
                transformation_id=plan.transformation_id,
                execution_plan_id=plan_id,
                release_id=plan.release_id,
                authorisation_id=existing_auth.authorisation_id,
                idempotency_token=f"ret_{plan_id}_{uuid.uuid4().hex[:10]}"[:64],
                status="PENDING",
                created_by=actor.user_id,
                created_at=utc_now(),
            )
            sqlite_cp.create_execution_intent(self.cp_conn, intent)
            self._audit(
                transformation_id=plan.transformation_id,
                event_type="MATERIALISATION_RETRY_QUEUED",
                actor=actor,
                object_id=intent.intent_id,
                details={"plan_id": plan_id, "reason": reason},
            )
        return intent

    def run_materialisation_for_intent(
        self,
        actor: ActorContext,
        *,
        intent_id: str,
        chunk_size: int = 5,
        faults: FaultInjector | None = None,
        classify_fn: Callable[[str, str, str, InferenceConfig], InferenceResult] | None = None,
        worker_id: str | None = None,
        claim_generation: int | None = None,
        lease_seconds: float = 60.0,
    ) -> ExecutionAttempt:
        """Execute chunked materialisation from durable intent using frozen manifest fields."""
        _require_role(actor, {Role.EXECUTION, Role.OPERATOR}, "run_materialisation_for_intent")
        intent = sqlite_cp.get_execution_intent(self.cp_conn, intent_id)
        fenced = worker_id is not None and claim_generation is not None
        if fenced:
            assert worker_id is not None and claim_generation is not None
            sqlite_cp.assert_execution_intent_ownership(
                self.cp_conn,
                intent.intent_id,
                worker_id=worker_id,
                claim_generation=claim_generation,
            )
            if faults is not None and faults.crash_after_claim:
                raise SystemExit(f"Simulated hard crash right after claiming {intent.intent_id}")

        resolved, plan = resolve_plan_release(self.cp_conn, intent.execution_plan_id)
        manifest = sqlite_cp.get_manifest(self.cp_conn, resolved.release_id)
        infer = classify_fn or (
            lambda text, language, prompt_text, config: classify_text(
                text=text, language=language, prompt_text=prompt_text, config=config
            )
        )

        if manifest.state != ManifestState.APPROVED:
            raise StateTransitionError(
                f"Cannot materialise unapproved manifest {manifest.release_id} "
                f"(state={manifest.state.value})"
            )

        if not fenced:
            sqlite_cp.update_execution_intent_status(self.cp_conn, intent.intent_id, "DISPATCHED")
        source_ver = duckdb_dp.get_latest_source_version(self.dp_conn)
        snapshot_ref = f"source_version:{source_ver}"
        snapshot_rows = duckdb_dp.load_snapshot_source_rows(
            self.dp_conn,
            source_table=manifest.source_table,
            source_record_id=manifest.source_record_id,
            input_fields=manifest.input_fields,
            source_version=source_ver,
        )
        pending_snapshot = records_missing_results(self.dp_conn, snapshot_rows, resolved)
        estimated_cost_micros = sum(
            usd_to_micros_ceil(
                estimate_worst_case_record_cost_usd(
                    p.payload,
                    resolved.prompt_text,
                    resolved.inference_config,
                    resolved.max_cost_per_token_usd,
                    per_request_overhead_tokens=resolved.per_request_overhead_tokens,
                    bound_safety_multiplier=resolved.bound_safety_multiplier,
                )
            )
            for p in pending_snapshot
        )
        estimated_cost = micros_to_usd(estimated_cost_micros)

        attempt = ExecutionAttempt(
            attempt_id=f"att_{uuid.uuid4().hex[:12]}",
            execution_plan_id=plan.plan_id,
            execution_intent_id=intent.intent_id,
            transformation_id=resolved.transformation_id,
            release_id=resolved.release_id,
            source_snapshot_ref=snapshot_ref,
            estimated_cost_usd=estimated_cost,
            worker_id=worker_id,
            claim_generation=claim_generation if claim_generation is not None else 0,
            started_at=utc_now(),
        )
        # Initialize RUNNING attempt with 0 reserved; each chunk reserves atomically.
        ok_init, _ = sqlite_cp.create_attempt_and_reserve_budget(
            self.cp_conn,
            attempt,
            reserve_usd=0.0,
            expected_worker_id=worker_id,
            expected_claim_generation=claim_generation,
        )
        if not ok_init:
            sqlite_cp.update_execution_intent_status(
                self.cp_conn,
                intent.intent_id,
                "FAILED",
                expected_worker_id=worker_id,
                expected_claim_generation=claim_generation,
            )
            return sqlite_cp.get_execution_attempt(self.cp_conn, attempt.attempt_id)

        def _process_pending_chunks(items: list[Any], *, start_chunk_idx: int) -> tuple[bool, int]:
            chunk_idx = start_chunk_idx
            for i in range(0, len(items), chunk_size):
                if fenced:
                    assert worker_id is not None and claim_generation is not None
                    sqlite_cp.renew_execution_intent_lease(
                        self.cp_conn,
                        intent.intent_id,
                        worker_id=worker_id,
                        claim_generation=claim_generation,
                        lease_seconds=lease_seconds,
                    )
                chunk = items[i : i + chunk_size]
                item_reserves_micros = [
                    usd_to_micros_ceil(
                        estimate_worst_case_record_cost_usd(
                            p.payload,
                            resolved.prompt_text,
                            resolved.inference_config,
                            resolved.max_cost_per_token_usd,
                            per_request_overhead_tokens=resolved.per_request_overhead_tokens,
                            bound_safety_multiplier=resolved.bound_safety_multiplier,
                        )
                    )
                    for p in chunk
                ]
                chunk_reserve_micros = sum(item_reserves_micros)
                chunk_reserve = micros_to_usd(chunk_reserve_micros)
                reserved_ok, remaining = sqlite_cp.reserve_additional_chunk_budget(
                    self.cp_conn,
                    attempt_id=attempt.attempt_id,
                    execution_plan_id=plan.plan_id,
                    chunk_reserve_usd=chunk_reserve,
                    expected_worker_id=worker_id,
                    expected_claim_generation=claim_generation,
                )
                if not reserved_ok:
                    sqlite_cp.finalize_execution_attempt(
                        self.cp_conn,
                        attempt.attempt_id,
                        state=AttemptState.BUDGET_EXHAUSTED,
                        error_message=(
                            f"Chunk budget ${chunk_reserve:.6f} exceeds remaining ${remaining:.6f}"
                        ),
                        expected_worker_id=worker_id,
                        expected_claim_generation=claim_generation,
                    )
                    sqlite_cp.update_execution_intent_status(
                        self.cp_conn,
                        intent.intent_id,
                        "FAILED",
                        expected_worker_id=worker_id,
                        expected_claim_generation=claim_generation,
                    )
                    return False, chunk_idx

                settlement_key = f"mat_chunk_{chunk_idx}"
                outcomes: list[InferenceOutcome] = []
                confirmed_chunk_micros = 0
                in_flight_idx: int | None = None
                chunk_settled = False
                try:
                    for item_i, p in enumerate(chunk):
                        in_flight_idx = item_i
                        res = infer(
                            str(p.payload.get("text") or ""),
                            str(p.payload.get("language") or "en"),
                            resolved.prompt_text,
                            resolved.inference_config,
                        )
                        in_flight_idx = None
                        confirmed_chunk_micros += usd_to_micros_ceil(res.cost_usd)
                        outcomes.append(
                            InferenceOutcome(
                                input_record_id=p.record_id,
                                input_revision=p.input_revision,
                                output=res.output,
                                error_code=res.error_code,
                                cost_usd=res.cost_usd,
                                tokens=res.prompt_tokens + res.completion_tokens,
                            )
                        )
                    if faults is not None and faults.on_before_write_results is not None:
                        faults.on_before_write_results(chunk_idx)
                    if fenced:
                        assert worker_id is not None and claim_generation is not None
                        sqlite_cp.assert_execution_intent_ownership(
                            self.cp_conn,
                            intent.intent_id,
                            worker_id=worker_id,
                            claim_generation=claim_generation,
                        )
                    write_results(
                        self.dp_conn,
                        outcomes,
                        release=resolved,
                        execution_attempt_id=attempt.attempt_id,
                    )
                    sqlite_cp.settle_chunk_budget(
                        self.cp_conn,
                        attempt_id=attempt.attempt_id,
                        released_reserve_usd=chunk_reserve,
                        actual_chunk_spend_usd=micros_to_usd(confirmed_chunk_micros),
                        uncertain_spend_usd=0.0,
                        settlement_key=settlement_key,
                        expected_worker_id=worker_id,
                        expected_claim_generation=claim_generation,
                    )
                    chunk_settled = True
                except StaleOwnershipError:
                    raise
                except CostBoundViolationError:
                    raise
                except Exception:
                    if not chunk_settled:
                        uncertain_micros = (
                            item_reserves_micros[in_flight_idx] if in_flight_idx is not None else 0
                        )
                        try:
                            sqlite_cp.settle_chunk_budget(
                                self.cp_conn,
                                attempt_id=attempt.attempt_id,
                                released_reserve_usd=chunk_reserve,
                                actual_chunk_spend_usd=micros_to_usd(confirmed_chunk_micros),
                                uncertain_spend_usd=micros_to_usd(uncertain_micros),
                                settlement_key=settlement_key,
                                expected_worker_id=worker_id,
                                expected_claim_generation=claim_generation,
                            )
                        except (CostBoundViolationError, StaleOwnershipError):
                            pass
                    raise

                chunk_idx += 1
                if faults is not None and faults.on_after_chunk is not None:
                    faults.on_after_chunk(chunk_idx)
                if (
                    faults is not None
                    and faults.crash_after_chunks is not None
                    and chunk_idx >= faults.crash_after_chunks
                ):
                    raise SimulatedCrashError(
                        f"Simulated crash after chunk {chunk_idx} during {attempt.attempt_id}"
                    )
            return True, chunk_idx

        try:
            # 1. Chunked materialisation over pinned snapshot.
            ok_snap, next_chunk = _process_pending_chunks(pending_snapshot, start_chunk_idx=0)
            if not ok_snap:
                return sqlite_cp.get_execution_attempt(self.cp_conn, attempt.attempt_id)

            # 2. Chunked pre-publication catch-up pass over live source rows (also budgeted).
            live_rows = duckdb_dp.load_live_source_rows(
                self.dp_conn,
                source_table=manifest.source_table,
                source_record_id=manifest.source_record_id,
                input_fields=manifest.input_fields,
                deletion_semantics=manifest.deletion_semantics,
            )
            pending_catchup = records_missing_results(self.dp_conn, live_rows, resolved)
            if pending_catchup:
                ok_catchup, _ = _process_pending_chunks(pending_catchup, start_chunk_idx=next_chunk)
                if not ok_catchup:
                    return sqlite_cp.get_execution_attempt(self.cp_conn, attempt.attempt_id)

            # 3. Post-attempt erasure sweep & coverage verification using frozen manifest fields.
            duckdb_dp.sweep_erased_results(self.dp_conn)
            live_after = duckdb_dp.load_live_source_rows(
                self.dp_conn,
                source_table=manifest.source_table,
                source_record_id=manifest.source_record_id,
                input_fields=manifest.input_fields,
                deletion_semantics=manifest.deletion_semantics,
            )
            committed_keys = duckdb_dp.get_committed_result_keys(
                self.dp_conn, resolved.transformation_id, resolved.release_id
            )
            covered = sum(
                1
                for r in live_after
                if (r.record_id, compute_input_revision(r.payload, manifest.input_fields))
                in committed_keys
            )
            total_live = len(live_after)
            missing_ratio = ((total_live - covered) / total_live) if total_live > 0 else 0.0
            if missing_ratio > plan.coverage_tolerance:
                raise ValidationPolicyError(
                    f"Coverage check failed: missing ratio {missing_ratio:.4f} > "
                    f"tolerance {plan.coverage_tolerance:.4f}"
                )

            sqlite_cp.finalize_execution_attempt(
                self.cp_conn,
                attempt.attempt_id,
                state=AttemptState.SUCCEEDED,
                expected_worker_id=worker_id,
                expected_claim_generation=claim_generation,
            )
            if fenced:
                assert worker_id is not None and claim_generation is not None
                sqlite_cp.renew_execution_intent_lease(
                    self.cp_conn,
                    intent.intent_id,
                    worker_id=worker_id,
                    claim_generation=claim_generation,
                    lease_seconds=lease_seconds,
                )
            else:
                sqlite_cp.update_execution_intent_status(
                    self.cp_conn, intent.intent_id, "COMPLETED"
                )
            self._audit(
                transformation_id=resolved.transformation_id,
                event_type="MATERIALISATION_SUCCEEDED",
                actor=actor,
                object_id=attempt.attempt_id,
                details={
                    "release_id": resolved.release_id,
                    "snapshot_ref": snapshot_ref,
                    "covered": covered,
                    "total_live": total_live,
                },
            )
        except StaleOwnershipError:
            raise
        except Exception as exc:
            try:
                sqlite_cp.finalize_execution_attempt(
                    self.cp_conn,
                    attempt.attempt_id,
                    state=AttemptState.FAILED,
                    error_message=str(exc),
                    expected_worker_id=worker_id,
                    expected_claim_generation=claim_generation,
                )
                sqlite_cp.update_execution_intent_status(
                    self.cp_conn,
                    intent.intent_id,
                    "FAILED",
                    expected_worker_id=worker_id,
                    expected_claim_generation=claim_generation,
                )
            except StaleOwnershipError:
                pass
            raise

        return sqlite_cp.get_execution_attempt(self.cp_conn, attempt.attempt_id)

    def publish_attempt(
        self,
        actor: ActorContext,
        *,
        attempt_id: str,
        faults: FaultInjector | None = None,
        worker_id: str | None = None,
        claim_generation: int | None = None,
    ) -> PublicationRecord:
        """Create durable publication_intent, commit conditionally to DP, and regenerate view."""
        _require_role(actor, {Role.OPERATOR, Role.REVIEWER, Role.EXECUTION}, "publish_attempt")
        attempt = sqlite_cp.get_execution_attempt(self.cp_conn, attempt_id)
        fenced = worker_id is not None and claim_generation is not None
        if fenced:
            assert worker_id is not None and claim_generation is not None
            sqlite_cp.assert_execution_intent_ownership(
                self.cp_conn,
                attempt.execution_intent_id,
                worker_id=worker_id,
                claim_generation=claim_generation,
            )
        if attempt.state != AttemptState.SUCCEEDED:
            raise StateTransitionError(
                f"Cannot publish attempt {attempt_id} in state {attempt.state.value}"
            )
        manifest = sqlite_cp.get_manifest(self.cp_conn, attempt.release_id)
        if manifest.state != ManifestState.APPROVED:
            raise StateTransitionError(
                f"Cannot publish manifest {manifest.release_id} in state {manifest.state.value}"
            )
        plan = sqlite_cp.get_execution_plan(self.cp_conn, attempt.execution_plan_id)
        auth = sqlite_cp.get_authorisation_for_plan(self.cp_conn, plan.plan_id)
        if auth is None or auth.expected_generation is None:
            raise StateTransitionError(
                f"Missing PUBLISH_NEW_RELEASE authorisation for {plan.plan_id}"
            )

        current_gen = duckdb_dp.get_current_generation(self.dp_conn, manifest.transformation_id)
        if current_gen != auth.expected_generation:
            raise StateTransitionError(
                f"Publication blocked: expected generation {auth.expected_generation}, "
                f"but data plane is at {current_gen}"
            )

        if fenced:
            assert worker_id is not None and claim_generation is not None
            sqlite_cp.assert_execution_intent_ownership(
                self.cp_conn,
                attempt.execution_intent_id,
                worker_id=worker_id,
                claim_generation=claim_generation,
            )

        publication_id = f"pub_{uuid.uuid4().hex[:12]}"
        pub_intent = PublicationIntent(
            publication_id=publication_id,
            transformation_id=manifest.transformation_id,
            release_id=manifest.release_id,
            authorisation_id=auth.authorisation_id,
            authorisation_kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
            execution_plan_id=plan.plan_id,
            execution_attempt_id=attempt.attempt_id,
            expected_generation=current_gen,
            status="PENDING",
            created_by=actor.user_id,
            created_at=utc_now(),
        )
        sqlite_cp.create_publication_intent(self.cp_conn, pub_intent)

        pub_record = PublicationRecord(
            publication_id=publication_id,
            transformation_id=manifest.transformation_id,
            generation=current_gen + 1,
            previous_generation=current_gen,
            release_id=manifest.release_id,
            manifest_json=manifest.model_dump_json(),
            authorisation_id=auth.authorisation_id,
            authorisation_kind=AuthorisationKind.PUBLISH_NEW_RELEASE,
            execution_plan_id=plan.plan_id,
            execution_attempt_id=attempt.attempt_id,
            source_snapshot_ref=attempt.source_snapshot_ref or "source_version:0",
            published_by=actor.user_id,
            published_at=utc_now(),
        )
        try:
            if faults is not None and faults.fail_before_publication_write:
                raise SimulatedCrashError("Simulated transient failure before publication write")
            if fenced:
                assert worker_id is not None and claim_generation is not None
                sqlite_cp.assert_execution_intent_ownership(
                    self.cp_conn,
                    attempt.execution_intent_id,
                    worker_id=worker_id,
                    claim_generation=claim_generation,
                )
            committed = duckdb_dp.commit_publication(self.dp_conn, pub_record)
            # Regenerate view from the newly published frozen manifest.
            duckdb_dp.ensure_current_results_view(self.dp_conn, manifest)
            if faults is not None and faults.crash_after_publication_write:
                raise SimulatedCrashError(
                    f"Simulated crash after DP commit before CP confirmation ({publication_id})"
                )
        except StaleOwnershipError:
            sqlite_cp.update_publication_intent_status(self.cp_conn, publication_id, "FAILED")
            raise
        except SimulatedCrashError:
            raise
        except Exception:
            found = duckdb_dp.lookup_publication_by_id(self.dp_conn, publication_id)
            if found is not None:
                sqlite_cp.update_publication_intent_status(
                    self.cp_conn, publication_id, "CONFIRMED"
                )
                return found
            sqlite_cp.update_publication_intent_status(self.cp_conn, publication_id, "FAILED")
            raise

        sqlite_cp.update_publication_intent_status(self.cp_conn, publication_id, "CONFIRMED")
        self._audit(
            transformation_id=manifest.transformation_id,
            event_type="RELEASE_PUBLISHED",
            actor=actor,
            object_id=publication_id,
            details={
                "generation": committed.generation,
                "release_id": committed.release_id,
                "attempt_id": attempt.attempt_id,
            },
        )
        return committed

    def reconcile_publication_intent(
        self, actor: ActorContext, *, publication_id: str
    ) -> PublicationIntent:
        """Reconcile a crashed/uncertain publication_intent by querying publication_history."""
        _require_role(
            actor, {Role.OPERATOR, Role.EXECUTION, Role.REVIEWER}, "reconcile_publication_intent"
        )
        intent = sqlite_cp.get_publication_intent(self.cp_conn, publication_id)
        found = duckdb_dp.lookup_publication_by_id(self.dp_conn, publication_id)
        if found is not None:
            latest_pub = duckdb_dp.get_current_publication(self.dp_conn, intent.transformation_id)
            if latest_pub is not None:
                latest_manifest = TransformationManifest.model_validate_json(
                    latest_pub.manifest_json
                )
                duckdb_dp.ensure_current_results_view(self.dp_conn, latest_manifest)
            sqlite_cp.update_publication_intent_status(self.cp_conn, publication_id, "CONFIRMED")
            self._audit(
                transformation_id=intent.transformation_id,
                event_type="PUBLICATION_RECONCILED_CONFIRMED",
                actor=actor,
                object_id=publication_id,
                details={"committed_generation": found.generation},
            )
            return sqlite_cp.get_publication_intent(self.cp_conn, publication_id)

        current_gen = duckdb_dp.get_current_generation(self.dp_conn, intent.transformation_id)
        new_status = "FAILED" if current_gen == intent.expected_generation else "SUPERSEDED_STALE"
        sqlite_cp.update_publication_intent_status(self.cp_conn, publication_id, new_status)
        self._audit(
            transformation_id=intent.transformation_id,
            event_type=f"PUBLICATION_RECONCILED_{new_status}",
            actor=actor,
            object_id=publication_id,
            details={"current_generation": current_gen},
        )
        return sqlite_cp.get_publication_intent(self.cp_conn, publication_id)

    def rollback_to_release(
        self,
        actor: ActorContext,
        *,
        transformation_id: str,
        target_release_id: str,
        expected_generation: int,
        reason: str,
        now_override: datetime | None = None,
    ) -> PublicationRecord:
        """Roll back to an earlier published release as a new generation after catch-up."""
        pubs = duckdb_dp.list_publications(self.dp_conn, transformation_id)
        if not pubs:
            raise StateTransitionError(f"No publications exist for {transformation_id}")
        current_pub = pubs[-1]
        if current_pub.generation != expected_generation:
            raise StateTransitionError(
                f"Rollback expected generation {expected_generation}, "
                f"but current is {current_pub.generation}"
            )

        target_pubs = [p for p in pubs if p.release_id == target_release_id]
        if not target_pubs:
            raise StateTransitionError(
                f"Target release {target_release_id} was never published for {transformation_id}"
            )
        target_pub = target_pubs[-1]
        target_manifest = TransformationManifest.model_validate_json(target_pub.manifest_json)
        _require_role(
            actor, set(target_manifest.rollback_policy.allowed_roles), "rollback_to_release"
        )

        effective_now = now_override or utc_now()
        pub_time = (
            target_pub.published_at.astimezone(UTC)
            if target_pub.published_at.tzinfo
            else target_pub.published_at.replace(tzinfo=UTC)
        )
        age_days = (effective_now - pub_time).total_seconds() / 86400.0
        max_window = min(
            target_manifest.rollback_policy.window_days,
            target_manifest.non_published_retention_days,
        )
        if age_days > max_window:
            raise ValidationPolicyError(
                f"Rollback window expired: release age {age_days:.1f}d exceeds "
                f"retention/rollback limit {max_window}d"
            )

        auth = Authorisation(
            authorisation_id=f"auth_{uuid.uuid4().hex[:12]}",
            transformation_id=transformation_id,
            kind=AuthorisationKind.ROLLBACK,
            actor_id=actor.user_id,
            actor_email=actor.email,
            reason=reason,
            release_id=target_release_id,
            expected_generation=expected_generation,
            created_at=utc_now(),
        )
        sqlite_cp.save_authorisation(self.cp_conn, auth)

        # Catch up any live revisions modified since target release using a tracked production run.
        resolved = resolve_published_release(self.dp_conn, transformation_id).model_copy(
            update={
                "release_id": target_manifest.release_id,
                "prompt_text": target_manifest.prompt_text,
                "inference_config": target_manifest.inference_config,
                "source_table": target_manifest.source_table,
                "source_record_id": target_manifest.source_record_id,
                "input_fields": target_manifest.input_fields,
                "deletion_semantics": target_manifest.deletion_semantics,
                "max_result_retries": target_manifest.max_result_retries,
                "production_execution_policy": target_manifest.production_execution_policy,
            }
        )
        live_rows = duckdb_dp.load_live_source_rows(
            self.dp_conn,
            source_table=target_manifest.source_table,
            source_record_id=target_manifest.source_record_id,
            input_fields=target_manifest.input_fields,
            deletion_semantics=target_manifest.deletion_semantics,
        )
        missing = records_missing_results(self.dp_conn, live_rows, resolved)
        if missing:
            guard = begin_production_run(self.dp_conn, resolved)
            outcomes: list[InferenceOutcome] = []
            for item in missing:
                res = classify_text(
                    text=str(item.payload.get("text") or ""),
                    language=str(item.payload.get("language") or "en"),
                    prompt_text=target_manifest.prompt_text,
                    config=target_manifest.inference_config,
                )
                guard.record_spend(res.cost_usd)
                outcomes.append(
                    InferenceOutcome(
                        input_record_id=item.record_id,
                        input_revision=item.input_revision,
                        output=res.output,
                        error_code=res.error_code,
                        cost_usd=res.cost_usd,
                        tokens=res.prompt_tokens + res.completion_tokens,
                    )
                )
            write_results(
                self.dp_conn, outcomes, release=resolved, execution_attempt_id=guard.run_id
            )
            guard.finish()

        duckdb_dp.sweep_erased_results(self.dp_conn)
        committed_keys = duckdb_dp.get_committed_result_keys(
            self.dp_conn, transformation_id, target_release_id
        )
        covered = sum(
            1
            for r in live_rows
            if (r.record_id, compute_input_revision(r.payload, target_manifest.input_fields))
            in committed_keys
        )
        missing_ratio = ((len(live_rows) - covered) / len(live_rows)) if len(live_rows) > 0 else 0.0
        if missing_ratio > target_manifest.coverage_tolerance:
            raise ValidationPolicyError(
                f"Rollback coverage check failed: missing ratio {missing_ratio:.4f} > "
                f"tolerance {target_manifest.coverage_tolerance:.4f}"
            )

        publication_id = f"pub_{uuid.uuid4().hex[:12]}"
        sqlite_cp.create_publication_intent(
            self.cp_conn,
            PublicationIntent(
                publication_id=publication_id,
                transformation_id=transformation_id,
                release_id=target_release_id,
                authorisation_id=auth.authorisation_id,
                authorisation_kind=AuthorisationKind.ROLLBACK,
                expected_generation=expected_generation,
                status="PENDING",
                created_by=actor.user_id,
                created_at=utc_now(),
            ),
        )
        source_ver = duckdb_dp.get_latest_source_version(self.dp_conn)
        pub_record = PublicationRecord(
            publication_id=publication_id,
            transformation_id=transformation_id,
            generation=expected_generation + 1,
            previous_generation=expected_generation,
            release_id=target_release_id,
            manifest_json=target_manifest.model_dump_json(),
            authorisation_id=auth.authorisation_id,
            authorisation_kind=AuthorisationKind.ROLLBACK,
            execution_plan_id=None,
            execution_attempt_id=None,
            source_snapshot_ref=f"source_version:{source_ver}",
            published_by=actor.user_id,
            published_at=utc_now(),
        )
        committed = duckdb_dp.commit_publication(self.dp_conn, pub_record)
        duckdb_dp.ensure_current_results_view(self.dp_conn, target_manifest)
        sqlite_cp.update_publication_intent_status(self.cp_conn, publication_id, "CONFIRMED")
        self._audit(
            transformation_id=transformation_id,
            event_type="RELEASE_ROLLED_BACK",
            actor=actor,
            object_id=publication_id,
            details={
                "generation": committed.generation,
                "target_release_id": target_release_id,
                "reason": reason,
            },
        )
        return committed

    def run_production_convergence(
        self,
        actor: ActorContext,
        *,
        transformation_id: str,
    ) -> WriteSummary:
        """Incremental production entry point using library-owned chunked loop & spend caps."""
        _require_role(actor, {Role.EXECUTION, Role.OPERATOR}, "run_production_convergence")

        def _classify(payload: dict[str, Any], release: ResolvedRelease) -> InferenceResult:
            return classify_text(
                text=str(payload.get("text") or ""),
                language=str(payload.get("language") or "en"),
                prompt_text=release.prompt_text,
                config=release.inference_config,
            )

        res = run_production_batch(
            self.dp_conn,
            transformation_id=transformation_id,
            classify_fn=_classify,
        )
        return WriteSummary(
            valid_inserted=res.valid_inserted,
            valid_skipped_existing=res.valid_skipped_existing,
            skipped_erased=res.skipped_erased,
            failures_recorded=res.failures_recorded,
        )
