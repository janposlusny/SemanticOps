"""Minimal pipeline integration library (ADR-0007)."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable, Iterable, Sequence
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


@dataclass(frozen=True)
class PendingRecord:
    record_id: str
    input_revision: str
    payload: dict[str, Any]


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


def _manifest_to_resolved(
    manifest: TransformationManifest, generation: int | None = None
) -> ResolvedRelease:
    return ResolvedRelease(
        release_id=manifest.release_id,
        transformation_id=manifest.transformation_id,
        generation=generation,
        prompt_text=manifest.prompt_text,
        inference_config=manifest.inference_config,
        source_table=manifest.source_table,
        source_record_id=manifest.source_record_id,
        input_fields=manifest.input_fields,
        deletion_semantics=manifest.deletion_semantics,
        max_result_retries=manifest.max_result_retries,
        max_cost_per_token_usd=manifest.max_cost_per_token_usd,
        per_request_overhead_tokens=manifest.per_request_overhead_tokens,
        bound_safety_multiplier=manifest.bound_safety_multiplier,
        bound_guarantee=manifest.bound_guarantee,
        production_execution_policy=manifest.production_execution_policy,
    )


def resolve_published_release(
    dp_conn: duckdb.DuckDBPyConnection, transformation_id: str
) -> ResolvedRelease:
    """Resolve current published release from data-plane publication_history only."""
    pub = duckdb_dp.get_current_publication(dp_conn, transformation_id)
    if pub is None:
        raise LookupError(f"No published release found for {transformation_id}")
    manifest = TransformationManifest.model_validate_json(pub.manifest_json)
    return _manifest_to_resolved(manifest, generation=pub.generation)


def resolve_plan_release(
    cp_conn: sqlite3.Connection, execution_plan_id: str
) -> tuple[ResolvedRelease, ExecutionPlan]:
    """Resolve exact release and plan for a materialisation attempt."""
    plan = sqlite_cp.get_execution_plan(cp_conn, execution_plan_id)
    manifest = sqlite_cp.get_manifest(cp_conn, plan.release_id)
    return _manifest_to_resolved(manifest), plan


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
    valid_inserted = 0
    valid_skipped = 0
    skipped_erased = 0
    failures_recorded = 0
    total_spend_micros = 0
    stopped_by_cap = False
    status = "SUCCEEDED"

    try:
        idx = 0
        chunk_num = 0
        while idx < len(pending):
            chunk = pending[idx : idx + chunk_size]
            item_reserves_micros = [
                usd_to_micros_ceil(
                    estimate_worst_case_record_cost_usd(
                        p.payload,
                        release.prompt_text,
                        release.inference_config,
                        release.max_cost_per_token_usd,
                        per_request_overhead_tokens=release.per_request_overhead_tokens,
                        bound_safety_multiplier=release.bound_safety_multiplier,
                    )
                )
                for p in chunk
            ]
            chunk_reserve_micros = sum(item_reserves_micros)
            chunk_reserve = micros_to_usd(chunk_reserve_micros)
            reserved = duckdb_dp.reserve_production_chunk_budget(
                dp_conn,
                run_id=run_id,
                transformation_id=release.transformation_id,
                spend_date=day,
                chunk_reserve_usd=chunk_reserve,
                max_cost_per_run=policy.max_cost_per_run,
                max_daily_cost=policy.max_daily_cost,
            )
            if not reserved and len(chunk) > 1:
                # Shrink to single record so partial progress succeeds up to the exact cap.
                chunk = pending[idx : idx + 1]
                item_reserves_micros = item_reserves_micros[:1]
                chunk_reserve_micros = item_reserves_micros[0]
                chunk_reserve = micros_to_usd(chunk_reserve_micros)
                reserved = duckdb_dp.reserve_production_chunk_budget(
                    dp_conn,
                    run_id=run_id,
                    transformation_id=release.transformation_id,
                    spend_date=day,
                    chunk_reserve_usd=chunk_reserve,
                    max_cost_per_run=policy.max_cost_per_run,
                    max_daily_cost=policy.max_daily_cost,
                )
            if not reserved:
                stopped_by_cap = True
                break

            settlement_key = f"prod_chunk_{chunk_num}"
            outcomes: list[InferenceOutcome] = []
            confirmed_chunk_micros = 0
            in_flight_idx: int | None = None
            chunk_settled = False
            try:
                for item_i, item in enumerate(chunk):
                    in_flight_idx = item_i
                    res = classify_fn(item.payload, release)
                    in_flight_idx = None
                    confirmed_chunk_micros += usd_to_micros_ceil(res.cost_usd)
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

                summary = write_results(
                    dp_conn, outcomes, release=release, execution_attempt_id=run_id
                )
                duckdb_dp.settle_production_chunk_budget(
                    dp_conn,
                    run_id=run_id,
                    released_reserve_usd=chunk_reserve,
                    actual_chunk_spend_usd=micros_to_usd(confirmed_chunk_micros),
                    uncertain_spend_usd=0.0,
                    settlement_key=settlement_key,
                )
                chunk_settled = True
            except CostBoundViolationError:
                raise
            except Exception:
                if not chunk_settled:
                    uncertain_micros = (
                        item_reserves_micros[in_flight_idx] if in_flight_idx is not None else 0
                    )
                    try:
                        duckdb_dp.settle_production_chunk_budget(
                            dp_conn,
                            run_id=run_id,
                            released_reserve_usd=chunk_reserve,
                            actual_chunk_spend_usd=micros_to_usd(confirmed_chunk_micros),
                            uncertain_spend_usd=micros_to_usd(uncertain_micros),
                            settlement_key=settlement_key,
                        )
                    except CostBoundViolationError:
                        pass
                raise

            total_spend_micros += confirmed_chunk_micros
            valid_inserted += summary.valid_inserted
            valid_skipped += summary.valid_skipped_existing
            skipped_erased += summary.skipped_erased
            failures_recorded += summary.failures_recorded
            idx += len(chunk)
            chunk_num += 1
            if on_after_chunk is not None:
                on_after_chunk(chunk_num)
            if crash_after_chunks is not None and chunk_num >= crash_after_chunks:
                raise RuntimeError(f"Simulated crash after production chunk {chunk_num}")
    except Exception:
        status = "FAILED"
        raise
    finally:
        duckdb_dp.finish_production_run(dp_conn, run_id=run_id, status=status)

    return ProductionBatchResult(
        run_id=run_id,
        valid_inserted=valid_inserted,
        valid_skipped_existing=valid_skipped,
        skipped_erased=skipped_erased,
        failures_recorded=failures_recorded,
        recorded_spend_usd=micros_to_usd(total_spend_micros),
        stopped_by_cap=stopped_by_cap,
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
    "run_production_batch",
    "write_results",
]
