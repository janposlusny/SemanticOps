# ADR-0002: Published Read Model — `current_results` vs `published_snapshot`

- **Status:** Accepted (Phase 0 — ratified for Phase 1)
- **Date:** 2026-12-12

## Context

Section 7 defines two candidate consistency models for the published read model and notes that selecting between them is a **business decision**:

- **`published_snapshot`:** Shows complete, validated results frozen at the publication's source boundary (`source_snapshot_ref`), stable until the next publication (except deletions, which disappear immediately).
- **`current_results`:** Shows results for the latest live source revisions under the single currently published release; corrected or newly arrived records show as `PENDING` until incremental production processing catches up; permanently invalid records (exhausted retries) show as `FAILED`; deletions disappear immediately.

Phase 0 selects and ratifies one model for Phase 1 while ensuring the other can be added later as a second view without changing `results` storage.

## Decision

**Select and ratify `current_results` for Phase 1, generated as a per-transformation SQL view over the live source table per [ADR-0008](./0008-source-table-model-and-revision-hashing.md).**

1. Consumers read a contract-generated SQL view (`v_<transformation_id>_current_results`) joining the live source table (filtered by `contract.deletion_semantics`), `publication_history` at `MAX(generation)` for `transformation_id`, `results`, and `result_failures`.
2. **`result_failures` cardinality invariant:** `result_failures` MUST maintain **strictly one row per `(transformation_id, input_record_id, input_revision, release_id)`** (an upserted retry counter keyed by `PRIMARY KEY (transformation_id, input_record_id, input_revision, release_id)`), never an append-only per-attempt event log, so `LEFT JOIN result_failures` never duplicates rows in the view.
3. **Row status semantics (`READY | PENDING | FAILED`):**
   - `READY`: a valid row exists in `results` for `(transformation_id, record_id, input_revision, release_id)`.
   - `FAILED`: no valid row exists in `results`, and `result_failures` has a row for `(transformation_id, record_id, input_revision, release_id)` with `retry_count >= contract.max_result_retries`. (This prevents permanently unclassifiable records from remaining `PENDING` indefinitely.)
   - `PENDING`: neither a valid result nor an exhausted failure exists yet (e.g., newly arrived or corrected source revision awaiting production convergence).
4. Deleted source records are excluded immediately per `contract.deletion_semantics` ([ADR-0008](./0008-source-table-model-and-revision-hashing.md)).
5. `results` remains immutable and keyed by `(transformation_id, input_record_id, input_revision, release_id)`, and `publication_history` continues to store `source_snapshot_ref`, allowing `published_snapshot` to be added later as a second view (`VERSION AS OF`) with zero storage changes.

```sql
-- Generated DuckDB view for transformation 'customer_sentiment' (hard_delete mode)
CREATE VIEW v_customer_sentiment_current_results AS
WITH current_pub AS (
    SELECT transformation_id, release_id, generation, published_at
    FROM publication_history
    WHERE transformation_id = 'customer_sentiment'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY transformation_id ORDER BY generation DESC) = 1
),
source_with_rev AS (
    SELECT
        src.conversation_id AS input_record_id,
        -- Canonical v1 UTF-8 length-prefixed SHA-256 per ADR-0008 (DuckDB uses strlen for VARCHAR):
        sha256(
            'v1|'
            || CASE WHEN src.language IS NULL THEN 'N;' ELSE 'V' || strlen(src.language) || ':' || src.language || ';' END
            || CASE WHEN src.text IS NULL THEN 'N;' ELSE 'V' || strlen(src.text) || ':' || src.text || ';' END
        ) AS input_revision
    FROM customer_conversations src
    -- Deletion filter generated from contract.deletion_semantics (empty for hard_delete;
    -- e.g. WHERE src.deleted_at IS NULL for soft_delete)
)
SELECT
    p.transformation_id,
    p.generation,
    p.release_id,
    s.input_record_id,
    s.input_revision,
    r.result_json,
    r.execution_attempt_id,
    r.processed_at,
    f.last_error_code AS failure_error_code,
    CASE
        WHEN r.result_json IS NOT NULL THEN 'READY'
        WHEN f.retry_count >= 3 THEN 'FAILED' -- max_result_retries from contract
        ELSE 'PENDING'
    END AS result_status
FROM current_pub p
CROSS JOIN source_with_rev s
LEFT JOIN results r
    ON r.transformation_id = p.transformation_id
   AND r.input_record_id = s.input_record_id
   AND r.input_revision = s.input_revision
   AND r.release_id = p.release_id
LEFT JOIN result_failures f
    ON f.transformation_id = p.transformation_id
   AND f.input_record_id = s.input_record_id
   AND f.input_revision = s.input_revision
   AND f.release_id = p.release_id;
```

## Rationale

- **Compatibility with incremental convergence:** Under `published_snapshot`, newly arriving post-publication records cannot become visible in the published read model until another governance publication increments `generation`. Under `current_results`, the production pipeline converges newly arrived and corrected records to `READY` under the active release without incrementing `generation`.
- **Snapshot retention & erasure alignment:** `published_snapshot` requires keeping the published `source_snapshot_ref` queryable via Delta time travel (`VERSION AS OF`) for the entire lifetime of a publication (potentially months), which conflicts directly with Delta `VACUUM` schedules and GDPR erasure ([ADR-0005](./0005-snapshot-pinning-and-erasure.md)). `current_results` requires snapshot pinning only *during* an active materialisation attempt.
- **No stale classifications on edited records:** Corrected records immediately transition from old-revision results to `PENDING` until re-evaluated under the published release.

## Alternatives Considered

1. **`published_snapshot` for Phase 1:** Valid if consumers strictly require frozen period-end reporting tables and tolerate hiding newly arrived records until the next release; requires multi-month Delta time-travel retention and conflicts with `VACUUM` / erasure. Deferred as an additive second view if later required.
2. **Materialising a separate copy table on every publish:** Rejected because it duplicates data, requires multi-table synchronisation on incremental writes and deletions, and risks mixed-release states on partial failures.

## Consequences & Risks

- **Positive:** Zero storage duplication; single-release guarantee (Invariant 1) holds during incremental convergence and source edits; permanent invalid outputs surface explicitly as `FAILED` instead of silent `PENDING`; deletions vanish immediately (Invariant 2).
- **Risk:** Aggregate sentiment counts in `current_results` shift temporarily while new/edited records are `PENDING` before the production pipeline runs. Downstream consumers must filter on `result_status = 'READY'` when complete outputs are required.

## Verification Plan

- **Phase 1:** Integration tests verify that after publishing generation 2: (a) all `READY` rows belong exclusively to release 2, (b) a late arrival or source revision edit immediately appears as `PENDING` with `result_json IS NULL`, (c) running the production pipeline transitions those rows to `READY` without changing `generation`, (d) records exhausting `max_result_retries` appear as a single `FAILED` row (no duplicate join rows), and (e) deleting a source record removes it from the view immediately.
