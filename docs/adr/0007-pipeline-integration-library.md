# ADR-0007: Pipeline Integration Library & Onboarding Change Footprint

- **Status:** Accepted (Phase 0 — updated per review)
- **Date:** 2026-12-12

## Context

Section 1 states the adoption criterion: *"integrating an existing pipeline requires a small, reviewable change, not a rewrite of its orchestration, storage or inference code."* Section 7 specifies two entry points sharing one transformation implementation: **Production** (resolves currently published release from `publication_history`) and **Materialisation** (resolves exact release from an authorised execution plan).

Phase 0 must design the integration library and estimate the onboarding diff size (to be measured concretely in Phase 1 Milestone A).

## Decision

**Provide a minimal, zero-framework `semanticops.pipeline` library (~5 explicit functions) that reads/writes exclusively in the data plane for production execution.**

### Public Interface (`semanticops.pipeline`)

1. `resolve_published_release(data_plane, transformation_id: str) -> ResolvedRelease`:
   Reads the latest row (`MAX(generation)`) from `publication_history` and deserialises its embedded `manifest_json` (prompt template, model endpoint/revision, inference config, contract version, pre/post-processing versions). **Zero dependency on Lakebase/SQLite or MLflow.**
2. `resolve_plan_release(control_plane_or_manifest, execution_plan_id: str) -> ResolvedRelease`:
   Resolves the exact frozen `TransformationManifest` and concrete `source_snapshot_ref` for a materialisation attempt.
3. `compute_input_revision(record: Mapping[str, Any], input_fields: Sequence[FieldSpec]) -> str`:
   Produces the canonical `v1` length-prefixed UTF-8 SHA-256 hash specified in [ADR-0008](./0008-source-table-model-and-revision-hashing.md), guaranteed byte-identical to the SQL view expression.
4. `records_missing_results(data_plane, source_rows: Iterable[dict], release: ResolvedRelease) -> list[PendingRecord]`:
   Computes `input_revision` for each source row and filters out `(record_id, input_revision)` pairs that already have a committed valid result in `results` for `release.release_id` or have reached `contract.max_result_retries` in `result_failures`.
5. `write_results(data_plane, outcomes: Sequence[InferenceOutcome], release: ResolvedRelease, execution_attempt_id: str | None) -> WriteSummary`:
   Filters out any `input_record_id` present in `erased_records` or inactive in the live source table ([ADR-0005](./0005-snapshot-pinning-and-erasure.md) write-time erasure guard), writes valid outputs to `results` using **first valid write wins** (`INSERT ... ON CONFLICT DO NOTHING` in DuckDB; insert-only `MERGE ... WHEN NOT MATCHED THEN INSERT` in Delta), and upserts schema violations/refusals into `result_failures` (strictly 1 row per `(transformation_id, input_record_id, input_revision, release_id)` with incremented `retry_count`, never into `results`).

### Standing Production Cost Guard

Because incremental production runs under a standing production execution policy (without per-run human approval), a burst of source corrections could otherwise trigger unbounded inference spend. The Transformation Contract therefore defines `production_execution_policy`:

- `max_cost_per_run` and `max_daily_cost` (or `max_records_per_run`).
- `records_missing_results` / production runner helper enforces this cap before invoking inference, processing up to the cap deterministically and leaving remaining records `PENDING` for the next scheduled run (emitting a warning/audit event when capped).

### Measured Onboarding Diff Footprint (Milestone A)

Integrating `examples/onboarding/before_pipeline.py` -> `examples/onboarding/after_pipeline.py` replaces the hardcoded prompt/model constants, raw table scan, and full-table overwrite (`legacy_sentiment_outputs`) with `run_production_batch` (which handles `resolve_published_release`, `pending_records_from_view`, atomic per-run & daily worst-case spend caps, chunked `write_results`, and `production_runs` spend tracking inside the library), leaving `classify_conversation()` and orchestration intact—**measured unified diff: `+21` / `-49` lines** across the full file (`diff -u examples/onboarding/before_pipeline.py examples/onboarding/after_pipeline.py`), plus a one-time downstream consumer cutover to `v_customer_sentiment_current_results` (see [docs/onboarding.md](../onboarding.md)).

## Rationale

- **Zero control-plane runtime coupling for production:** Embedding the frozen `manifest_json` in `publication_history` means production pipelines never need Lakebase OAuth tokens, SQLite file access, or MLflow calls—they never fail if the UI/control plane scales to zero.
- **Logical idempotency without exactly-once inference:** `records_missing_results` + insert-only `write_results` makes both incremental production convergence and materialisation retries safe without rewriting pipeline orchestration.
- **Bounded standing production spend:** Prevents runaway inference bills from unexpected upstream source correction spikes.

## Alternatives Considered

1. **Pipeline library queries Lakebase / control-plane HTTP API directly:** Rejected. Introduces runtime coupling to the control plane, 1-hour OAuth credential plumbing inside production workers, and potential drift if Lakebase and `publication_history` are mid-reconciliation.
2. **Pipeline reads MLflow `production` prompt alias directly:** Rejected. MLflow aliases lack atomic generation history, do not freeze `model_endpoint` / inference parameters / pre-post-processing versions atomically with data-plane publication, and violate single-release publication semantics.
3. **Full SemanticOps pipeline runner replacing user code:** Rejected. Violates the adoption criterion ("not a rewrite of its orchestration, storage or inference code").

## Consequences & Risks

- **Positive:** Reviewable onboarding diff (`+21` / `-49` measured lines across the full file, documented in [docs/onboarding.md](../onboarding.md)) + one-time consumer cutover to `v_<transformation_id>_current_results`; identical transformation code paths for production and materialisation.
- **Risk:** If an existing transformation uses non-canonical field preprocessing before `classify()`, `pre_processing_version` in the contract/manifest must be bumped when that code changes so `release_id` changes cleanly. Documented in `docs/onboarding.md` during Phase 1.

## Verification Plan

- **Phase 1 (Milestone A):** Deliver `examples/onboarding/before_pipeline.py`, `examples/onboarding/after_pipeline.py`, and `docs/onboarding.md` showing the measured line diff and the downstream consumer cutover to `v_customer_sentiment_current_results`, plus an integration test running both production convergence and materialisation through the shared `classify()` function.
- **Phase 1 (Milestone B):** Test standing production cost-cap enforcement during a burst of source corrections.
