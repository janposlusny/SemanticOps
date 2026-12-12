# ADR-0001: Publication Protocol — Authoritative State, Serialisation, and Reconciliation

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-12

## Context

SemanticOps spans two stores without distributed transactions: a relational control plane (SQLite locally; Lakebase deployed) and a data plane (DuckDB locally; Delta Lake in Unity Catalog deployed). Section 7 proposes the working hypothesis that the data-plane `publication_history` table is the single authoritative publication state, updated via a single-commit conditional `MERGE` keyed on `(transformation_id, generation)` with durable control-plane intents carrying a pre-generated `publication_id` for reconciliation.

Phase 0 must verify Delta Lake's isolation and conflict rules for this pattern and confirm or reject the working hypothesis with evidence.

## Decision

**Confirm and harden the working hypothesis.**

1. **`publication_history` in the data plane is the single authoritative publication state.** Data-plane consumers and production pipelines resolve the current release solely from `publication_history` (`MAX(generation)` per `transformation_id`).
2. **Delta table configuration (deployed):** `publication_history` MUST be created with:
   - `'delta.isolationLevel' = 'Serializable'`
   - `'delta.enableDeletionVectors' = 'false'`
   - Enforced `CHECK` constraints: `generation >= 1` and `previous_generation = generation - 1`
   - Unpartitioned layout (small append-only governance table)
3. **Conditional publish write & active-intent uniqueness:** Every publish or rollback generates `publication_id` (UUIDv4) before touching either store, writes a durable `publication_intent` (`PENDING`) in the control plane, and executes a conditional write to `publication_history`.
   - **Control-plane intent uniqueness (partial unique index):** Use a partial unique index `CREATE UNIQUE INDEX uq_active_pub_intent_gen ON publication_intents(transformation_id, expected_generation) WHERE status IN ('PENDING', 'CONFIRMED')` alongside `UNIQUE(publication_id)`. This prevents concurrent active intents for the same generation while **unblocking legitimate retries** at the same `expected_generation` once a transient conflict/failure has been reconciled as `FAILED`.
   - **Data-plane conditional write:** Inserts `(transformation_id, generation = expected_generation + 1, previous_generation = expected_generation, publication_id, ...)` **only if**:
     - no row exists with `(transformation_id, generation = expected_generation + 1)`,
     - no row exists with `publication_id`, and
     - the current `COALESCE(MAX(generation), 0)` for `transformation_id` equals `expected_generation`.
   - Locally (DuckDB), this executes inside a serialised transaction with `PRIMARY KEY (transformation_id, generation)` and `UNIQUE (publication_id)` plus an explicit generation check.
4. **Reconciliation:** If a publish call crashes or times out between the data-plane commit and the control-plane confirmation, reconciliation queries `SELECT generation, release_id, published_at FROM publication_history WHERE publication_id = :publication_id`.
   - If found, the intent is marked `CONFIRMED` with the exact committed generation—**even if subsequent publications (generations `g + 1`, `g + 2`, ...) have already occurred**.
   - If not found and `MAX(generation)` is still `expected_generation`, the intent is marked `FAILED` (allowing a clean retry with a fresh intent, or re-attempting the exact `PENDING` `publication_id` before marking `FAILED`); if `MAX(generation)` has already advanced, the intent is marked `SUPERSEDED_STALE`.
5. **No authoritative copies:** No separate `current_publication` table or prompt-registry alias is read by pipelines.

## Rationale & Evidence

- **Why blind appends fail:** Under both `WriteSerializable` and `Serializable`, blind `INSERT` operations never conflict with each other; two concurrent publishers at `generation = 1` could both append `generation = 2`.
- **Why default `WriteSerializable` + Deletion Vectors is dangerous:** On Databricks Runtime 14.3+ unpartitioned tables with Deletion Vectors enabled, Delta enables Row-Level Concurrency (RLC), under which two `MERGE` operations only conflict when modifying the *same existing row*. An insert-only `MERGE ... WHEN NOT MATCHED THEN INSERT` targeting a not-yet-existing `(transformation_id, 2)` cannot rely on `WriteSerializable` + RLC to reject a concurrent writer.
- **Why `PRIMARY KEY` cannot enforce uniqueness in Delta:** Unity Catalog `PRIMARY KEY` constraints are informational (`NOT ENFORCED`) and do not reject duplicate inserts.
- **Why `Serializable` + DVs disabled + `MAX(generation)` check works:** Setting `Serializable` and disabling Deletion Vectors forces full file-level read-write serialisability. Because the `MERGE` source subquery reads `MAX(generation)` from `publication_history`, a concurrent commit alters the read files and triggers `ConcurrentAppendException` in Delta's `ConflictChecker`.
- **Why a partial unique index on intents matters:** A blanket `UNIQUE(transformation_id, expected_generation)` would permanently block retrying a publish at `expected_generation` after a transient data-plane failure is reconciled as `FAILED`. Restricting uniqueness to `WHERE status IN ('PENDING', 'CONFIRMED')` preserves single-flight safety without blocking recovery.

## Alternatives Considered

1. **Lakebase as authoritative publication state + sync to Delta:** Rejected. Requires production pipelines to authenticate to Lakebase and introduces cross-store lag between Lakebase commits and any asynchronous Delta mirror (violating single-release / consistency guarantees).
2. **Separate `current_publication` pointer table updated via `UPDATE` + blind-append `publication_history`:** Rejected. Splits authoritative state across two tables in Delta (no multi-table transactions in Delta), creating drift risk between current pointer and history.
3. **Blind append or `WriteSerializable` `MERGE` on `publication_history`:** Rejected due to verified Delta concurrency rules allowing concurrent appends or non-overlapping `MERGE` inserts to create duplicate generations.

## Consequences & Risks

- **Positive:** Pipelines read only the data plane; zero cross-store lag; exact idempotent reconciliation across later generations via `publication_id`; clean retry semantics after transient publish failures.
- **Risk:** `Serializable` lowers write concurrency on `publication_history`. Since publications are rare human-approved governance events (not per-record writes), contention is negligible and transient `ConcurrentAppendException` is cleanly handled as a stale-generation rejection or retryable conflict.

## Verification Plan

- **Phase 1 (Local):** Persistence contract tests and integration tests simulate: (a) two concurrent publish attempts for the same `expected_generation` (one succeeds, one fails), (b) crash after data-plane commit before control-plane update, (c) reconciliation of `publication_id` *after* a later publication has already incremented `generation`, (d) duplicate submission with identical `publication_id`, (e) legitimate retry at the same `expected_generation` after a transient failure reconciles to `FAILED`.
- **Phase 2 (Databricks Workspace — untested assumption):** Execute parallel Spark/SQL `MERGE` stress tests on a real Unity Catalog Delta table configured with `delta.isolationLevel = 'Serializable'` and `delta.enableDeletionVectors = 'false'` to verify `ConcurrentAppendException` behaviour under concurrent identical-generation publishes.
