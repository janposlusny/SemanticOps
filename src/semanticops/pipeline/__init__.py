"""Minimal pipeline integration library (ADR-0007)."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import duckdb
from pydantic import BaseModel, ConfigDict

from semanticops.domain.hashing import (
    compute_input_revision,
    estimate_worst_case_record_cost_usd,
)
from semanticops.domain.models import (
    CostBoundViolationError,
    DeletionSemantics,
    ExecutionPlan,
    FieldSpec,
    InferenceConfig,
    InferenceOutcome,
    ProductionExecutionPolicy,
    StaleOwnershipError,
    TransformationManifest,
    utc_now,
)
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil
from semanticops.inference.fake import InferenceResult
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.persistence.duckdb_dp import SourceRow, WriteSummary


class ResolvedRelease(BaseModel):
    """Execution specification resolved from publication_history or ExecutionPlan."""

    model_config = ConfigDict(frozen=True)

    release_id: str
    transformation_id: str
    generation: int | None = None
    prompt_text: str
    inference_config: InferenceConfig
    source_table: str
    source_record_id: str
    input_fields: list[FieldSpec]
    deletion_semantics: DeletionSemantics
    max_result_retries: int
    max_cost_per_token_usd: float = 0.00001
    per_request_overhead_tokens: int = 16
    bound_safety_multiplier: float = 1.0
    bound_guarantee: str = "estimated_conservative"
    production_execution_policy: ProductionExecutionPolicy

    @classmethod
    def from_manifest(cls, manifest: TransformationManifest) -> ResolvedRelease:
        """Take all execution settings from one frozen manifest."""
        return cls.model_validate(manifest, from_attributes=True)

    def reserve_micros(self, payload: dict[str, Any]) -> int:
        """Round each record's worst-case cost up before summing a batch."""
        return usd_to_micros_ceil(
            estimate_worst_case_record_cost_usd(
                payload,
                self.prompt_text,
                self.inference_config,
                self.max_cost_per_token_usd,
                per_request_overhead_tokens=self.per_request_overhead_tokens,
                bound_safety_multiplier=self.bound_safety_multiplier,
            )
        )


@dataclass(frozen=True)
class PendingRecord:
    record_id: str
    input_revision: str
    payload: dict[str, Any]

    def outcome(self, result: InferenceResult) -> InferenceOutcome:
        return InferenceOutcome(
            input_record_id=self.record_id,
            input_revision=self.input_revision,
            output=result.output,
            error_code=result.error_code,
            cost_usd=result.cost_usd,
            tokens=result.prompt_tokens + result.completion_tokens,
        )


@dataclass(frozen=True)
class ProductionBatchResult:
    run_id: str
    valid_inserted: int
    valid_skipped_existing: int
    skipped_erased: int
    failures_recorded: int
    recorded_spend_usd: float
    stopped_by_cap: bool


@dataclass
class ProductionRunGuard:
    """Data-plane-only run ID & pre-call spend cap guard for production pipelines."""

    dp_conn: duckdb.DuckDBPyConnection
    release: ResolvedRelease
    run_id: str
    spend_date: str
    remaining_budget_usd: float
    recorded_spend_usd: float = 0.0
    stopped_by_cap: bool = False
    _finished: bool = field(default=False, repr=False)

    def can_afford(self, estimated_cost_usd: float) -> bool:
        """Check standing production cost cap BEFORE invoking inference."""
        if estimated_cost_usd <= self.remaining_budget_usd + 1e-9:
            return True
        self.stopped_by_cap = True
        return False

    def record_spend(self, actual_cost_usd: float) -> None:
        self.recorded_spend_usd = round(self.recorded_spend_usd + actual_cost_usd, 6)
        self.remaining_budget_usd = max(0.0, self.remaining_budget_usd - actual_cost_usd)

    def finish(self, status: str = "SUCCEEDED") -> None:
        if not self._finished:
            duckdb_dp.finish_production_run(
                self.dp_conn,
                run_id=self.run_id,
                recorded_spend_usd=self.recorded_spend_usd,
                status=status,
            )
            self._finished = True


def resolve_published_release(
    dp_conn: duckdb.DuckDBPyConnection, transformation_id: str
) -> ResolvedRelease:
    """Resolve current published release from data-plane publication_history only."""
    pub = duckdb_dp.get_current_publication(dp_conn, transformation_id)
    if pub is None:
        raise LookupError(f"No published release found for {transformation_id}")
    manifest = TransformationManifest.model_validate_json(pub.manifest_json)
    return ResolvedRelease.from_manifest(manifest).model_copy(update={"generation": pub.generation})


def resolve_plan_release(
    cp_conn: sqlite3.Connection, execution_plan_id: str
) -> tuple[ResolvedRelease, ExecutionPlan]:
    """Resolve exact release and plan for a materialisation attempt."""
    plan = sqlite_cp.get_execution_plan(cp_conn, execution_plan_id)
    manifest = sqlite_cp.get_manifest(cp_conn, plan.release_id)
    return ResolvedRelease.from_manifest(manifest), plan


def pending_records_from_view(
    dp_conn: duckdb.DuckDBPyConnection,
    release: ResolvedRelease,
) -> list[PendingRecord]:
    """Read PENDING records and SQL-computed revisions directly from the published view."""
    rows = duckdb_dp.query_pending_from_view(
        dp_conn,
        transformation_id=release.transformation_id,
        source_table=release.source_table,
        source_record_id=release.source_record_id,
        input_fields=release.input_fields,
    )
    return [
        PendingRecord(
            record_id=r.record_id,
            input_revision=r.input_revision,
            payload=r.payload,
        )
        for r in rows
    ]


def records_missing_results(
    dp_conn: duckdb.DuckDBPyConnection,
    source_rows: Iterable[SourceRow | dict[str, Any]],
    release: ResolvedRelease,
) -> list[PendingRecord]:
    """Compute canonical v1 input_revision and skip records with results or exhausted retries."""
    committed = duckdb_dp.get_committed_result_keys(
        dp_conn, release.transformation_id, release.release_id
    )
    exhausted = duckdb_dp.get_exhausted_failure_keys(
        dp_conn, release.transformation_id, release.release_id, release.max_result_retries
    )
    pending: list[PendingRecord] = []
    for row in source_rows:
        if isinstance(row, SourceRow):
            record_id = row.record_id
            payload = row.payload
        else:
            record_id = str(row[release.source_record_id])
            payload = {f.name: row.get(f.name) for f in release.input_fields}
        rev = compute_input_revision(payload, release.input_fields)
        key = (record_id, rev)
        if key in committed or key in exhausted:
            continue
        pending.append(PendingRecord(record_id=record_id, input_revision=rev, payload=payload))
    return pending


def begin_production_run(
    dp_conn: duckdb.DuckDBPyConnection,
    release: ResolvedRelease,
    *,
    spend_date: str | None = None,
) -> ProductionRunGuard:
    """Create a tracked data-plane production run and enforce standing spend caps."""
    day = spend_date or utc_now().strftime("%Y-%m-%d")
    daily_used = duckdb_dp.get_daily_production_spend_dp(dp_conn, release.transformation_id, day)
    policy = release.production_execution_policy
    remaining = min(policy.max_cost_per_run, max(0.0, policy.max_daily_cost - daily_used))
    run_id = f"prod_{uuid.uuid4().hex[:12]}"
    duckdb_dp.create_production_run(
        dp_conn,
        run_id=run_id,
        transformation_id=release.transformation_id,
        release_id=release.release_id,
        spend_date=day,
    )
    return ProductionRunGuard(
        dp_conn=dp_conn,
        release=release,
        run_id=run_id,
        spend_date=day,
        remaining_budget_usd=remaining,
    )


def estimate_record_cost_usd(
    payload: dict[str, Any],
    prompt_text: str,
    inference_config: InferenceConfig | None = None,
    max_cost_per_token_usd: float = 0.00001,
    *,
    per_request_overhead_tokens: int = 16,
    bound_safety_multiplier: float = 1.0,
) -> float:
    """Conservative per-record cost estimate in ceiling micro-USD."""
    cfg = inference_config or InferenceConfig(model_endpoint="local-rule-classifier-v1")
    return estimate_worst_case_record_cost_usd(
        payload,
        prompt_text,
        cfg,
        max_cost_per_token_usd,
        per_request_overhead_tokens=per_request_overhead_tokens,
        bound_safety_multiplier=bound_safety_multiplier,
    )


def write_results(
    dp_conn: duckdb.DuckDBPyConnection,
    outcomes: Sequence[InferenceOutcome],
    release: ResolvedRelease,
    execution_attempt_id: str | None = None,
) -> WriteSummary:
    """Write valid outcomes idempotently (first valid write wins) with erasure guard."""
    return duckdb_dp.write_results_batch(
        dp_conn,
        transformation_id=release.transformation_id,
        source_table=release.source_table,
        source_record_id=release.source_record_id,
        deletion_semantics=release.deletion_semantics,
        release_id=release.release_id,
        outcomes=outcomes,
        execution_attempt_id=execution_attempt_id,
    )


def run_production_batch(
    dp_conn: duckdb.DuckDBPyConnection,
    *,
    transformation_id: str,
    classify_fn: Callable[[dict[str, Any], ResolvedRelease], InferenceResult],
    chunk_size: int = 5,
    spend_date: str | None = None,
    on_after_chunk: Callable[[int], None] | None = None,
    crash_after_chunks: int | None = None,
) -> ProductionBatchResult:
    """Library-owned chunked production convergence with atomic worst-case cap enforcement."""
    release = resolve_published_release(dp_conn, transformation_id)
    day = spend_date or utc_now().strftime("%Y-%m-%d")
    if duckdb_dp.has_production_cost_bound_violation(
        dp_conn,
        transformation_id=release.transformation_id,
        spend_date=day,
        release_id=release.release_id,
    ):
        raise CostBoundViolationError(
            f"Cost-bound violation recorded for {release.transformation_id} "
            f"release {release.release_id} on {day}; further inference blocked"
        )
    pending = pending_records_from_view(dp_conn, release)
    run_id = f"prod_{uuid.uuid4().hex[:12]}"
    duckdb_dp.create_production_run(
        dp_conn,
        run_id=run_id,
        transformation_id=release.transformation_id,
        release_id=release.release_id,
        spend_date=day,
    )

    policy = release.production_execution_policy

    def reserve_chunk(amount_usd: float) -> bool:
        return duckdb_dp.reserve_production_chunk_budget(
            dp_conn,
            run_id=run_id,
            transformation_id=release.transformation_id,
            spend_date=day,
            chunk_reserve_usd=amount_usd,
            max_cost_per_run=policy.max_cost_per_run,
            max_daily_cost=policy.max_daily_cost,
        )

    def settle_chunk(index: int, reserve: float, confirmed: float, uncertain: float) -> None:
        duckdb_dp.settle_production_chunk_budget(
            dp_conn,
            run_id=run_id,
            settlement_key=f"prod_chunk_{index}",
            released_reserve_usd=reserve,
            actual_chunk_spend_usd=confirmed,
            uncertain_spend_usd=uncertain,
        )

    def after_chunk(completed: int) -> None:
        if on_after_chunk is not None:
            on_after_chunk(completed)
        if crash_after_chunks is not None and completed >= crash_after_chunks:
            raise RuntimeError(f"Simulated crash after production chunk {completed}")

    status = "FAILED"
    try:
        result = run_chunks(
            dp_conn,
            release,
            (pending,),
            run_id=run_id,
            chunk_size=chunk_size,
            classify_fn=classify_fn,
            reserve=reserve_chunk,
            settle=settle_chunk,
            allow_single=True,
            after_chunk=after_chunk,
        )
        status = "SUCCEEDED"
        return result
    finally:
        duckdb_dp.finish_production_run(dp_conn, run_id=run_id, status=status)


def run_chunks(
    dp_conn: duckdb.DuckDBPyConnection,
    release: ResolvedRelease,
    batches: Iterable[Sequence[PendingRecord]],
    *,
    run_id: str,
    chunk_size: int,
    classify_fn: Callable[[dict[str, Any], ResolvedRelease], InferenceResult],
    reserve: Callable[[float], bool],
    settle: Callable[[int, float, float, float], None],
    allow_single: bool = False,
    before_write: Callable[[int], None] | None = None,
    after_chunk: Callable[[int], None] | None = None,
) -> ProductionBatchResult:
    """Reserve before inference and settle even when inference or persistence fails."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    inserted = skipped = erased = failures = spent = index = 0
    stopped = False
    for pending in batches:
        start = 0
        while start < len(pending):
            chunk = pending[start : start + chunk_size]
            costs = [release.reserve_micros(item.payload) for item in chunk]
            amount = micros_to_usd(sum(costs))
            if not reserve(amount):
                if not allow_single or len(chunk) == 1:
                    stopped = True
                    break
                chunk, costs = chunk[:1], costs[:1]
                amount = micros_to_usd(costs[0])
                if not reserve(amount):
                    stopped = True
                    break

            outcomes = []
            confirmed = uncertain = 0
            try:
                for item, cost in zip(chunk, costs, strict=True):
                    uncertain = cost
                    result = classify_fn(item.payload, release)
                    uncertain = 0
                    confirmed += usd_to_micros_ceil(result.cost_usd)
                    outcomes.append(item.outcome(result))
                if before_write is not None:
                    before_write(index)
                summary = write_results(dp_conn, outcomes, release, execution_attempt_id=run_id)
                settle(index, amount, micros_to_usd(confirmed), 0.0)
            except (CostBoundViolationError, StaleOwnershipError):
                raise
            except Exception:
                with suppress(CostBoundViolationError, StaleOwnershipError):
                    settle(index, amount, micros_to_usd(confirmed), micros_to_usd(uncertain))
                raise

            spent += confirmed
            inserted += summary.valid_inserted
            skipped += summary.valid_skipped_existing
            erased += summary.skipped_erased
            failures += summary.failures_recorded
            start += len(chunk)
            index += 1
            if after_chunk is not None:
                after_chunk(index)
        if stopped:
            break

    return ProductionBatchResult(
        run_id=run_id,
        valid_inserted=inserted,
        valid_skipped_existing=skipped,
        skipped_erased=erased,
        failures_recorded=failures,
        recorded_spend_usd=micros_to_usd(spent),
        stopped_by_cap=stopped,
    )


__all__ = [
    "PendingRecord",
    "ProductionBatchResult",
    "ProductionRunGuard",
    "ResolvedRelease",
    "WriteSummary",
    "begin_production_run",
    "compute_input_revision",
    "estimate_record_cost_usd",
    "pending_records_from_view",
    "records_missing_results",
    "resolve_plan_release",
    "resolve_published_release",
    "run_chunks",
    "run_production_batch",
    "write_results",
]
