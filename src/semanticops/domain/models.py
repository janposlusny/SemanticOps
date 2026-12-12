"""Domain models, contract schemas, state machines, and RBAC identities."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Role(StrEnum):
    STAKEHOLDER = "stakeholder"
    REVIEWER = "reviewer"
    OPERATOR = "operator"
    GOVERNANCE = "governance"
    EXECUTION = "execution"


class ActorContext(BaseModel):
    """Authenticated caller context passed into domain services."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    email: str
    roles: frozenset[Role]


def local_identities() -> dict[str, ActorContext]:
    """Deterministic local identity fixture separating all governance roles."""
    return {
        "alice": ActorContext(
            user_id="user_alice",
            email="alice@company.example",
            roles=frozenset({Role.STAKEHOLDER}),
        ),
        "bob": ActorContext(
            user_id="user_bob",
            email="bob@company.example",
            roles=frozenset({Role.REVIEWER}),
        ),
        "carol": ActorContext(
            user_id="user_carol",
            email="carol@company.example",
            roles=frozenset({Role.OPERATOR}),
        ),
        "dana": ActorContext(
            user_id="user_dana",
            email="dana@company.example",
            roles=frozenset({Role.GOVERNANCE}),
        ),
        "exec": ActorContext(
            user_id="sp_execution",
            email="exec-sp@company.example",
            roles=frozenset({Role.EXECUTION}),
        ),
        "alice_dual": ActorContext(
            user_id="user_alice",
            email="alice@company.example",
            roles=frozenset({Role.STAKEHOLDER, Role.REVIEWER}),
        ),
    }


class AuthorizationError(PermissionError):
    """Raised when an actor lacks permission or violates separation-of-duties."""


class StateTransitionError(ValueError):
    """Raised when a domain object cannot transition to a requested state."""


class ValidationPolicyError(ValueError):
    """Raised when an action violates contract limits or validation gates."""


class CostBoundViolationError(ValidationPolicyError):
    """Raised when provider expenditure exceeds its reserved worst-case bound."""


class StaleOwnershipError(RuntimeError):
    """Raised when a worker or acceptance runner attempts a mutation after losing its lease."""


class FieldSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    type: Literal["string", "int", "bool", "timestamp"]


class DeletionSemantics(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: Literal["hard_delete", "soft_delete"] = "hard_delete"
    column: str | None = Field(default=None, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    active_when: Literal["is_null", "is_false"] | None = None

    @model_validator(mode="after")
    def _validate_soft_delete(self) -> DeletionSemantics:
        if self.mode == "soft_delete" and (self.column is None or self.active_when is None):
            raise ValueError("soft_delete requires both 'column' and 'active_when'")
        return self


class FloatRange(BaseModel):
    model_config = ConfigDict(frozen=True)
    min: float
    max: float


class IntRange(BaseModel):
    model_config = ConfigDict(frozen=True)
    min: int
    max: int


class InferenceParamRanges(BaseModel):
    model_config = ConfigDict(frozen=True)
    temperature: FloatRange
    max_tokens: IntRange


class EvaluationThresholds(BaseModel):
    model_config = ConfigDict(frozen=True)
    min_accuracy: float
    min_macro_f1: float
    min_structured_validity: float
    max_slice_regression: dict[str, float] = Field(default_factory=dict)


class ApprovalPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)
    required_roles: list[Role]
    forbid_self_approval: bool = True


class RollbackPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)
    allowed_roles: list[Role]
    window_days: int = Field(ge=1)


class CostLimits(BaseModel):
    model_config = ConfigDict(frozen=True)
    max_eval_cost: float = Field(gt=0)
    max_reprocessing_cost: float = Field(gt=0)
    max_cost_per_token_usd: float = Field(gt=0, default=0.00001)
    per_request_overhead_tokens: int = Field(ge=0, default=16)
    bound_safety_multiplier: float = Field(ge=1.0, default=1.0)
    bound_guarantee: Literal["estimated_conservative", "verified_provider_bound"] = (
        "estimated_conservative"
    )
    cost_bound_assumptions: str = (  # noqa: V107 - serialized contract field
        "Assumes >=1 UTF-8 byte per input token plus per-request chat/JSON framing overhead "
        "and configured max_tokens, without hidden SDK retries exceeding the chunk limit. "
        "Represents a conservative estimate unless bound_guarantee='verified_provider_bound'. "
        "If actual provider cost exceeds a reservation, actual spend is recorded and "
        "execution halts until re-authorised."
    )


class ProductionExecutionPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)
    max_cost_per_run: float = Field(gt=0)
    max_daily_cost: float = Field(gt=0)


class AcceptanceRateLimit(BaseModel):
    model_config = ConfigDict(frozen=True)
    max_runs: int = Field(ge=1)
    window_hours: int = Field(ge=1)


class TransformationContract(BaseModel):
    """Engineer-owned contract bounding stakeholder changes."""

    model_config = ConfigDict(frozen=True)

    transformation_id: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    contract_version: str
    source_table: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    source_record_id: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    input_fields: list[FieldSpec] = Field(min_length=1)
    deletion_semantics: DeletionSemantics = Field(default_factory=DeletionSemantics)
    output_schema_version: str  # noqa: V107 - serialized contract field
    allowed_models: list[str] = Field(min_length=1)
    inference_param_ranges: InferenceParamRanges
    evaluation_thresholds: EvaluationThresholds
    approval_policy: ApprovalPolicy
    rollback_policy: RollbackPolicy
    cost_limits: CostLimits
    production_execution_policy: ProductionExecutionPolicy
    max_result_retries: int = Field(ge=1, default=3)
    non_published_retention_days: int = Field(ge=1)
    snapshot_retention_days: int = Field(ge=1, default=7)  # noqa: V107 - serialized contract field
    coverage_tolerance: float = Field(ge=0.0, le=1.0, default=0.0)
    acceptance_dataset_version: str = "acc_v1"
    acceptance_rate_limit: AcceptanceRateLimit
    pre_processing_version: str = "1.0.0"
    post_processing_version: str = "1.0.0"

    @classmethod
    def from_yaml(cls, path: Path) -> TransformationContract:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


class InferenceConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_endpoint: str
    model_revision: str = "1.0"
    temperature: float = 0.0
    max_tokens: int = 256


class SentimentLabel(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class SentimentOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    sentiment: SentimentLabel
    explanation: str = Field(min_length=1)


class Draft(BaseModel):
    draft_id: str
    transformation_id: str
    prompt_text: str
    inference_config: InferenceConfig
    notes: str = ""
    created_by: str
    created_at: datetime
    updated_at: datetime


class ManifestState(StrEnum):
    SUBMITTED = "SUBMITTED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    SUPERSEDED = "SUPERSEDED"
    WITHDRAWN = "WITHDRAWN"


class TransformationManifest(BaseModel):
    """Immutable, content-addressed execution specification (release)."""

    model_config = ConfigDict(frozen=True)

    release_id: str
    transformation_id: str
    contract_version: str
    prompt_version: str
    prompt_text: str
    model_endpoint: str
    model_revision: str
    inference_config: InferenceConfig
    pre_processing_version: str
    post_processing_version: str
    source_table: str
    source_record_id: str
    input_fields: list[FieldSpec]
    deletion_semantics: DeletionSemantics
    allowed_models: list[str]
    inference_param_ranges: InferenceParamRanges
    coverage_tolerance: float
    non_published_retention_days: int
    rollback_policy: RollbackPolicy
    max_result_retries: int
    max_cost_per_token_usd: float = 0.00001
    per_request_overhead_tokens: int = 16
    bound_safety_multiplier: float = 1.0
    bound_guarantee: Literal["estimated_conservative", "verified_provider_bound"] = (
        "estimated_conservative"
    )
    production_execution_policy: ProductionExecutionPolicy
    base_release_id: str | None
    submitted_by: str
    submitted_at: datetime
    state: ManifestState = ManifestState.SUBMITTED

    @staticmethod
    def compute_release_id(
        *,
        transformation_id: str,
        contract_version: str,
        prompt_text: str,
        inference_config: InferenceConfig,
        pre_processing_version: str,
        post_processing_version: str,
    ) -> str:
        """Compute deterministic content-addressed SHA-256 release identity."""
        canonical = json.dumps(
            {
                "transformation_id": transformation_id,
                "contract_version": contract_version,
                "prompt_text": prompt_text,
                "model_endpoint": inference_config.model_endpoint,
                "model_revision": inference_config.model_revision,
                "temperature": inference_config.temperature,
                "max_tokens": inference_config.max_tokens,
                "pre_processing_version": pre_processing_version,
                "post_processing_version": post_processing_version,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class EvaluationMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    total_examples: int
    valid_outputs: int
    accuracy: float
    macro_f1: float
    structured_validity_rate: float
    per_class_precision: dict[str, float]
    per_class_recall: dict[str, float]
    confusion_matrix: dict[str, dict[str, int]]
    distribution: dict[str, float]
    distribution_shift: dict[str, float]
    slice_accuracy: dict[str, float]
    total_tokens: int
    total_cost_usd: float
    avg_latency_ms: float


class EvaluationRun(BaseModel):
    eval_run_id: str
    transformation_id: str
    draft_id: str
    dataset_kind: Literal["exploration", "validation"]
    dataset_version: str
    prompt_text: str
    inference_config: InferenceConfig
    metrics: EvaluationMetrics
    mlflow_run_id: str | None = None
    executed_by: str
    created_at: datetime


class AcceptanceEvidence(BaseModel):
    """Aggregate acceptance evidence for reviewers, operators, and governance."""

    evidence_id: str
    transformation_id: str
    release_id: str
    acceptance_dataset_version: str
    acceptance_dataset_hash: str
    evaluation_policy_hash: str
    evaluation_impl_version: str
    baseline_release_id: str | None = None
    baseline_evidence_id: str | None = None
    metrics: EvaluationMetrics
    gate_outcomes: dict[str, bool]
    gate_passed: bool
    mlflow_run_id: str | None = None
    created_at: datetime


class StakeholderAcceptanceView(BaseModel):
    """Pass/fail-only acceptance summary exposed to stakeholder identities (Invariant 10)."""

    evidence_id: str
    transformation_id: str
    release_id: str
    acceptance_dataset_version: str
    gate_passed: bool
    gate_outcomes: dict[str, bool]
    created_at: datetime


class AcceptanceFailureDetail(BaseModel):
    """Governance-only per-record acceptance details; never exposed to stakeholders."""

    record_id: str
    slice_name: str
    expected_sentiment: str
    predicted_sentiment: str | None
    error_code: str | None


class ExecutionPlan(BaseModel):
    plan_id: str
    transformation_id: str
    release_id: str
    scope: Literal["full_history"] = "full_history"
    snapshot_policy: str
    authorised_budget_usd: float
    coverage_tolerance: float
    expected_publication_generation: int
    created_by: str
    created_at: datetime


class AuthorisationKind(StrEnum):
    PUBLISH_NEW_RELEASE = "PUBLISH_NEW_RELEASE"
    RETRY_MATERIALISATION = "RETRY_MATERIALISATION"
    CONTINUE_AFTER_BUDGET_EXHAUSTION = "CONTINUE_AFTER_BUDGET_EXHAUSTION"
    ROLLBACK = "ROLLBACK"


class Authorisation(BaseModel):
    authorisation_id: str
    transformation_id: str
    kind: AuthorisationKind
    actor_id: str
    actor_email: str
    reason: str
    release_id: str
    acceptance_evidence_id: str | None = None
    execution_plan_id: str | None = None
    expected_generation: int | None = None
    budget_amount_usd: float | None = None
    created_at: datetime


class AttemptState(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


class ExecutionIntent(BaseModel):
    intent_id: str
    transformation_id: str
    execution_plan_id: str
    release_id: str
    authorisation_id: str
    idempotency_token: str = Field(max_length=64)
    status: Literal["PENDING", "DISPATCHED", "COMPLETED", "FAILED"] = "PENDING"
    claimed_by: str | None = None
    lease_expires_at: datetime | None = None
    claim_generation: int = 0
    created_by: str
    created_at: datetime


class ExecutionAttempt(BaseModel):
    attempt_id: str
    execution_plan_id: str
    execution_intent_id: str
    transformation_id: str
    release_id: str
    state: AttemptState = AttemptState.PENDING
    source_snapshot_ref: str | None = None
    estimated_cost_usd: float = 0.0
    reserved_budget_usd: float = 0.0
    recorded_spend_usd: float = 0.0
    uncertain_spend_usd: float = 0.0
    cost_bound_violated: bool = False
    worker_id: str | None = None
    claim_generation: int = 0
    error_message: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class PublicationIntent(BaseModel):
    publication_id: str
    transformation_id: str
    release_id: str
    authorisation_id: str
    authorisation_kind: AuthorisationKind
    execution_plan_id: str | None = None
    execution_attempt_id: str | None = None
    expected_generation: int
    status: Literal["PENDING", "CONFIRMED", "FAILED", "SUPERSEDED_STALE"] = "PENDING"
    created_by: str
    created_at: datetime
    reconciled_at: datetime | None = None


class PublicationRecord(BaseModel):
    publication_id: str
    transformation_id: str
    generation: int
    previous_generation: int
    release_id: str
    manifest_json: str
    authorisation_id: str
    authorisation_kind: AuthorisationKind
    execution_plan_id: str | None = None
    execution_attempt_id: str | None = None
    source_snapshot_ref: str
    published_by: str
    published_at: datetime


class InferenceOutcome(BaseModel):
    input_record_id: str
    input_revision: str
    output: SentimentOutput | None = None
    error_code: str | None = None
    cost_usd: float = 0.0
    tokens: int = 0


class AuditEvent(BaseModel):
    event_id: str
    transformation_id: str
    event_type: str
    actor_user_id: str
    actor_email: str
    acting_principal: str
    object_id: str
    details_json: str
    created_at: datetime


class AcceptanceEvaluationIntent(BaseModel):
    eval_intent_id: str
    transformation_id: str
    release_id: str
    execution_plan_id: str | None = None
    acceptance_dataset_version: str
    status: Literal["PENDING", "RUNNING", "COMPLETED", "FAILED"] = "PENDING"
    reserved_budget_usd: float = 0.0
    confirmed_spend_usd: float = 0.0
    uncertain_spend_usd: float = 0.0
    cost_bound_violated: bool = False
    evidence_id: str | None = None
    worker_id: str | None = None
    lease_expires_at: datetime | None = None
    claim_generation: int = 1
    error_message: str | None = None
    created_by: str
    created_at: datetime
    finished_at: datetime | None = None
