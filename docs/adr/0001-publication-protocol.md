# ADR-0001: Publication Protocol — Authoritative State, Serialisation, and Reconciliation

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-12

## Context

SemanticOps spans two stores without distributed transactions: a relational control plane (SQLite locally; Lakebase deployed) and a data plane (DuckDB locally; Delta Lake in Unity Catalog deployed). Section 7 proposes the working hypothesis that the data-plane `publication_history` table is the single authoritative publication state, updated via a single-commit conditional `MERGE` keyed on `(transformation_id, generation)` with durable control-plane intents carrying a pre-generated `publication_id` for reconciliation.

Phase 0 must verify Delta Lake's isolation and conflict rules for this pattern and confirm or reject the working hypothesis with evidence.

## Decision

**Confirm and harden the working hypothesis.**

1. **`publication_history` in the data plane is the single authoritative publication state.** Data-plane consumers and production pipelines resolve the current release solely from `publication_history` (`MAX(generation)` per `transformation_id`).
2. **Delta table configuration & privilege isolation (deployed):**
   - `publication_history` MUST be created with:
     - `'delta.isolationLevel' = 'Serializable'`
     - `'delta.enableDeletionVectors' = 'false'`
     - Enforced `CHECK` constraints: `generation >= 1` and `previous_generation = generation - 1`
     - Unpartitioned layout (small append-only governance table)
   - **Unity Catalog write-privilege isolation (primary defence against blind inserts):** Grant `MODIFY` on `publication_history` **exclusively** to the SemanticOps publishing service principal; all pipelines, dashboards, stakeholders, and engineers receive `SELECT` only.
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

- **Why blind appends fail and why Unity Catalog `MODIFY` permissions are the primary defence:** Under `WriteSerializable` (and per Databricks' Delta conflict matrix for `INSERT` vs. `INSERT` even under `Serializable`), concurrent blind `INSERT` operations never read existing files and therefore do not conflict with each other—two concurrent blind `INSERT`s at `generation = 1` can both append duplicate `generation = 2` rows. Granting `MODIFY` on `publication_history` **exclusively** to the SemanticOps publishing service principal prevents rogue or out-of-band blind `INSERT`s altogether.
- **What Free Edition control testing (Experiment 2B) actually showed about `WriteSerializable`:** Our Phase 0 hypothesis expected `WriteSerializable` + Deletion Vectors + Row-Level Concurrency (RLC) to allow two non-overlapping `MERGE` inserts to both commit. In fact, Free Edition control tests showed that our `MERGE` still triggered `DELTA_CONCURRENT_APPEND.WITHOUT_HINT` (`WHOLE_TABLE_READ`) even under `WriteSerializable` + DVs=`true`, because the `MERGE` `USING` subquery aggregates `MAX(generation)` across the entire table. Thus, the primary concurrency trigger for compliant `MERGE` writers is the whole-table `MAX(generation)` read inside the `MERGE`.
- **Why `Serializable` + DVs disabled remains required as defence-in-depth:** In Experiment 2B Part 2 (`WriteSerializable` + DVs=`true`), `3/3` `MERGE`-vs-blind-`INSERT` races silently inserted duplicate generations because both committed. In Experiment 2A-bis (`Serializable` + DVs=`false`), `3/3` `MERGE`-vs-blind-`INSERT` races avoided duplicates by rejecting the governed `MERGE` while the blind `INSERT` landed (`COMMITTED_OK`). Setting `'delta.isolationLevel' = 'Serializable'` and `'delta.enableDeletionVectors' = 'false'` therefore prevents duplicates in `MERGE`-vs-`INSERT` races as defence-in-depth—while strict Unity Catalog `MODIFY` isolation remains essential so no out-of-band `INSERT` can land or race in the first place.
- **Why `PRIMARY KEY` cannot enforce uniqueness in Delta:** Unity Catalog `PRIMARY KEY` constraints are informational (`NOT ENFORCED`) and do not reject duplicate inserts.
- **Why a partial unique index on intents matters:** A blanket `UNIQUE(transformation_id, expected_generation)` would permanently block retrying a publish at `expected_generation` after a transient data-plane failure is reconciled as `FAILED`. Restricting uniqueness to `WHERE status IN ('PENDING', 'CONFIRMED')` preserves single-flight safety without blocking recovery.

## Alternatives Considered

1. **Lakebase as authoritative publication state + sync to Delta:** Rejected. Requires production pipelines to authenticate to Lakebase and introduces cross-store lag between Lakebase commits and any asynchronous Delta mirror (violating single-release / consistency guarantees).
2. **Separate `current_publication` pointer table updated via `UPDATE` + blind-append `publication_history`:** Rejected. Splits authoritative state across two tables in Delta (no multi-table transactions in Delta), creating drift risk between current pointer and history.
3. **Blind append or relying solely on `WriteSerializable` on `publication_history`:** Rejected. Concurrent `INSERT`s do not conflict under `WriteSerializable` (or `INSERT`-vs-`INSERT` under `Serializable`), and `WriteSerializable` allowed `3/3` silent duplicates in `MERGE`-vs-`INSERT` races; instead we combine Unity Catalog `MODIFY` privilege isolation (primary defence against blind inserts), `Serializable` + DVs=`false` (prevents duplicates in `MERGE`-vs-`INSERT` races), and guarded `MERGE`.

## Consequences & Risks

- **Positive:** Pipelines read only the data plane; zero cross-store lag; exact idempotent reconciliation across later generations via `publication_id`; clean retry semantics after transient publish failures.
- **Risk:** `Serializable` lowers write concurrency on `publication_history`. Since publications are rare human-approved governance events (not per-record writes), contention is negligible and transient `ConcurrentAppendException` is cleanly handled as a stale-generation rejection or retryable conflict.

## Verification Plan

- **Phase 1 (Local):** Persistence contract tests and integration tests simulate: (a) two concurrent publish attempts for the same `expected_generation` (one succeeds, one fails), (b) crash after data-plane commit before control-plane update, (c) reconciliation of `publication_id` *after* a later publication has already incremented `generation`, (d) duplicate submission with identical `publication_id`, (e) legitimate retry at the same `expected_generation` after a transient failure reconciles to `FAILED`.
- **Phase 2 (Databricks Workspace — Verified on Free Edition):** Executed via [verify_delta_concurrency.py](../../scripts/phase2_verify/verify_delta_concurrency.py) ([raw log](../evidence/02_delta_concurrency.log)): across `25` overlapping `4`-writer rounds on UC Delta (`Serializable`, `enableDeletionVectors = 'false'`), every round committed strictly 1 writer and rejected all 3 competitors (`75/75` `DELTA_CONCURRENT_APPEND.WITHOUT_HINT`, generations `1..26`); `3/3` `MERGE`-vs-blind-`INSERT` races on the `Serializable` table avoided duplicates (the blind `INSERT` committed and the governed `MERGE` conflicted), whereas the `WriteSerializable` + DVs=`true` control allowed `3/3` `MERGE`-vs-`INSERT` races to commit duplicate generations (`7, 7, 8, 8, 9, 9`); and `15/15` overlapping `4`-writer fresh-date rounds on `production_runs` enforced the `$0.015` daily cap (`45/45` conflicts, `count=1` and `$0.010 <= $0.015` per date). Concurrent `INSERT`-vs-`INSERT` is non-conflicting per Databricks' conflict matrix (a `2A-ter` probe is ready in the stress script), so Unity Catalog `MODIFY` isolation on `publication_history` is mandatory. See [phase-2-verification-report.md](../phase-2-verification-report.md).
