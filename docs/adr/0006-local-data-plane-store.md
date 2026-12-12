# ADR-0006: Local Data-Plane Store — DuckDB vs delta-rs (`deltalake`)

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-12

## Context

Phase 1 requires a local data-plane store (separate from the SQLite control plane so cross-store partial failures and reconciliation can be exercised) holding source records (with versioned snapshot history), evaluation datasets, immutable `results`, `result_failures`, `publication_history`, and the `current_results` view. Section 7 indicates a leaning toward **DuckDB**, unless Phase 0 finds a compelling reason to choose `deltalake` (`delta-rs`).

## Decision

**Select DuckDB (`duckdb==2.0.1`) as the local data-plane store in Phase 1, behind explicit persistence functions validated by shared behavioural contract tests.**

1. Keep the local control plane (`SQLite`) and local data plane (`DuckDB`) as two completely separate files/connections with fault-injection hooks between them.
2. Define explicit, minimal persistence functions (no generic repository abstraction or ORM) covering source snapshots, `results`/`result_failures` idempotent writes, conditional `publication_history` commits, `publication_id` lookups, and `current_results` queries.
3. Write a shared behavioural contract test suite (`tests/contract/`) against those persistence functions so future Phase 2 Databricks Delta adapters must satisfy identical semantic contracts plus workspace-specific concurrency/isolation tests.

## Rationale

- **Native SQL view + relational constraints:** `current_results` is naturally expressed as a contract-generated SQL view over the live source table, `results`, `result_failures` (one row per key), and `publication_history`. DuckDB executes analytical SQL joins, UTF-8 `strlen` + `sha256` hashing ([ADR-0008](./0008-source-table-model-and-revision-hashing.md)), window functions (`QUALIFY ROW_NUMBER()`), `INSERT ... ON CONFLICT DO NOTHING`, and ACID transactions in a single pure-Python wheel (`duckdb==2.0.1`).
- **Why `deltalake` (`delta-rs`) is not compelling for Phase 1:**
  1. `deltalake` has no SQL query or view engine—reading `current_results` would still require pairing it with DuckDB or Polars/PyArrow anyway.
  2. `deltalake` local filesystem commits do **not** accurately reproduce Databricks Runtime's Spark Delta Optimistic Concurrency Control (`Serializable` vs `WriteSerializable`, Deletion Vectors, Row-Level Concurrency, UC `CHECK` enforcement). Using `deltalake` locally risks creating false confidence that local concurrency tests prove Databricks Delta behaviour (explicitly warned against in Section 13).
  3. DuckDB requires fewer dependencies (no PyArrow/DataFusion glue for simple SQL queries) and faster test execution across hundreds of invariant checks.

## Alternatives Considered

1. **`deltalake` (`delta-rs`) alone:** Rejected—lacks SQL views (`current_results`), requires PyArrow boilerplate for simple lookups, and does not faithfully emulate Databricks Spark OCC.
2. **`deltalake` + DuckDB hybrid:** Rejected—adds complexity and two local formats while still not testing real Databricks Delta OCC.
3. **SQLite for both control plane and data plane:** Rejected—collapsing into one SQLite transaction would hide cross-store partial failures, defeating Milestone B fault injection.

## Consequences & Risks

- **Positive:** Fast, deterministic, zero-server local setup with exact SQL semantics matching Databricks SQL views (`current_results`).
- **Risk:** DuckDB is single-writer pessimistic concurrency, whereas Databricks Delta uses Optimistic Concurrency Control (OCC). Therefore, local tests prove **protocol logic, idempotency, state-machine guards, and crash reconciliation**, and explicitly do **not** prove Databricks Delta OCC conflict behaviour (which remains an explicit untested Phase 2 assumption).

## Verification Plan

- **Phase 1:** Run the full shared behavioural contract suite against DuckDB (data plane) and SQLite (control plane), plus fault-injection tests between the two stores.
- **Phase 2:** Implement the Delta Lake persistence functions and execute the exact same behavioural contract suite plus Databricks workspace OCC concurrency tests.
