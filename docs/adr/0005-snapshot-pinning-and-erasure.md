# ADR-0005: Snapshot Pinning, Retention, and Erasure Propagation

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-12

## Context

Materialisation needs a consistent source boundary (`source_snapshot_ref`) while source ingestion, corrections, and deletions continue uninterrupted (Section 8). At the same time, Delta Lake `VACUUM` removes old Parquet files after `delta.deletedFileRetentionDuration` (default 7 days / 168 hours), while time travel retains logically deleted rows until `VACUUM` runs.

Phase 0 must decide how snapshots are pinned, retained, and reconciled with legal erasure (GDPR), and document deletion propagation across all system artefacts (Section 9).

## Decision

1. **Snapshot pinning mechanism:**
   - **Deployed (Delta Lake):** At `ExecutionAttempt` start, the runner resolves the current Delta table version `V` (`DESCRIBE HISTORY` / `deltaTable.history(1)`) per the plan's snapshot policy and records `source_snapshot_ref = "delta_version:<V>"`. Materialisation reads `VERSION AS OF V`.
   - **Local (DuckDB):** `source_conversations` (real source table) plus `source_conversations_history` (simulating Delta time-travel table versions `(record_id, source_version, payload_json, is_deleted)`) so materialisation can record `source_snapshot_ref = "source_version:<V>"` and query the source state as of `V` ([ADR-0008](./0008-source-table-model-and-revision-hashing.md)).
2. **Retention policy:**
   - Source tables retain at least `plan.snapshot_retention_days` (default 7 days, matching Delta's 168-hour `delta.deletedFileRetentionDuration`) so normal multi-hour/multi-day materialisations never hit missing files.
   - Non-published `results` rows are retained for `contract.non_published_retention_days` (e.g., 30 days), which strictly bounds the rollback window.
3. **Explicit resolution of the Snapshot-vs-Erasure tension:**
   - **Erasure takes precedence and invalidates any conflicting pinned snapshot.** SemanticOps never delays or blocks legal data erasure waiting for a materialisation attempt to finish.
   - Routine deletions (`DELETE` without immediate `RETAIN 0 HOURS`) remove records logically from the live source; during pre-publish catch-up and inside `current_results`, deleted records are excluded immediately.
   - Urgent physical erasure (`DELETE` → `REORG TABLE ... APPLY (PURGE)` → `VACUUM RETAIN 0 HOURS`) purges historical Parquet files and breaks time travel (`FileNotFoundException` on `VERSION AS OF V`). When detected, the in-flight `ExecutionAttempt` transitions to `FAILED` with reason `SNAPSHOT_INVALIDATED_BY_ERASURE`. An operator/retry creates a new attempt pinning the new post-purge snapshot version `V'` and **reuses all already-committed valid results** for non-deleted records (Invariant 5), completing much faster than a cold run.

### 4. Preventing Mid-Run Erasure Resurrection (Write-Time Guard + Post-Attempt Sweep)

Because materialisation reads a pinned snapshot (`VERSION AS OF V` or local `source_version:V`), a record deleted from the live source *after* snapshot pinning still appears in the attempt's input batch. If the erasure job already deleted earlier results for that record while the attempt was running, committing the attempt's newly computed output (whose `explanation` may quote erased text) would **recreate erased data** in `results`.

To close this race completely, SemanticOps applies two-layer defense-in-depth:

1. **PII-free erasure ledger (`erased_records`):** Data-plane erasure records `(input_record_id PRIMARY KEY, erased_at)` (opaque ID + timestamp only, zero payload) whenever a record is erased.
2. **Write-time erasure guard in `write_results`:** Before committing rows into `results` or `result_failures`, `write_results` anti-joins/filters out every `input_record_id` present in `erased_records` or absent from the live active source table per `contract.deletion_semantics`.
3. **Post-attempt sweep:** After an active materialisation attempt finishes (and before coverage validation/publication), the runner (and any standalone erasure job) sweeps `results` and `result_failures` against `erased_records` to close any narrow TOCTOU window between the write-time check and commit.

## Deletion Propagation Across Artefacts

| Artefact | Propagation Behaviour |
| --- | --- |
| **Source table** | Logical/hard `DELETE`; physical purge via `REORG TABLE ... APPLY (PURGE)` + `VACUUM` per compliance schedule. |
| **Published read model (`current_results`)** | **Immediate exclusion** via the contract's `deletion_semantics` predicate in the generated per-transformation view ([ADR-0002](./0002-published-read-model.md), [ADR-0008](./0008-source-table-model-and-revision-hashing.md)). |
| **`results` & `result_failures`** | Erasure records `input_record_id` in `erased_records`, deletes matching rows from `results` and `result_failures` (followed by `REORG` + `VACUUM` on Delta); `write_results` refuses writes for erased IDs, and post-attempt sweep catches any in-flight TOCTOU race. |
| **Pinned snapshots (`source_snapshot_ref`)** | Urgent `VACUUM RETAIN 0 HOURS` invalidates active pinned snapshots; affected attempts fail cleanly and retry on the new post-purge version. |
| **Logs & audit trail** | Control-plane audit events, `result_failures`, and application logs store `record_id` / `input_revision` hashes and error codes **only**—never raw conversation text. |
| **MLflow traces & runs** | Batch materialisation disables MLflow payload tracing by default. Interactive exploration/validation traces must avoid logging raw PII or adhere to trace purge retention. |
| **Evaluation datasets** | Acceptance, validation, and exploration datasets MUST use synthetic or scrubbed/anonymised fixtures; if a production trace was promoted to an eval dataset and later subject to erasure, the dataset row is deleted and a new dataset version is created. |

## Alternatives Considered

1. **Unity Catalog `SHALLOW CLONE` per attempt:** Rejected. Unity Catalog `VACUUM` is shallow-clone-aware, meaning an active clone *blocks* `VACUUM` from purging source files—creating a compliance blocker for urgent erasure and leaving orphaned clones if an attempt crashes without cleanup.
2. **Blocking erasure until materialisation completes:** Rejected. Legally unacceptable for GDPR/privacy SLAs and fragile if an attempt stalls in `BUDGET_EXHAUSTED`.
3. **Deep-copying the entire source dataset per attempt:** Rejected. Duplicates potentially sensitive PII across storage and multiplies erasure surface area and cost.

## Consequences & Risks

- **Positive:** Zero extra storage duplication; zero legal compliance blocks; clean recovery after snapshot invalidation because committed valid results are keyed by `(transformation_id, input_record_id, input_revision, release_id)` and survive across attempts.
- **Risk:** An urgent `VACUUM RETAIN 0 HOURS` during a large backfill forces an attempt failure and retry. Because committed results are preserved, only uncomputed records remain on retry.

## Verification Plan

- **Phase 1:** Milestone B tests simulate: (a) source deletion mid-materialisation (deleted record absent from `current_results`, erased from `results`), (b) snapshot invalidation mid-attempt followed by retry reusing prior committed results, (c) verification that logs/audit/failures contain no raw conversation payloads.
- **Phase 2 (Databricks Workspace — untested assumption):** Verify Spark error handling when `REORG TABLE ... APPLY (PURGE)` + `VACUUM RETAIN 0 HOURS` runs concurrently with a job reading `VERSION AS OF V`.
