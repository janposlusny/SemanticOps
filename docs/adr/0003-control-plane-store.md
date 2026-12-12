# ADR-0003: Control-Plane Store for Deployment — Lakebase vs Delta Lake

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-12

## Context

SemanticOps requires a transactional control plane to store workflow entities: contracts, drafts, evaluation runs, immutable manifests, acceptance evidence, execution plans, authorisations, execution attempts (with atomic budget reservation), durable `execution_intent` / `publication_intent` records, and audit events.

Locally (Phase 1), the control plane uses SQLite. For deployment (Phase 2+), Section 7 identifies **Lakebase (managed serverless PostgreSQL)** as the candidate and asks Phase 0 to compare it against **Delta Lake** tables.

## Decision

**Select Lakebase (PostgreSQL) as the deployed control-plane store (with SQLite for local Phase 1 development).**

To keep the persistence boundary clean and portable between SQLite (Phase 1) and Lakebase (Phase 2), Phase 1 persistence functions MUST:

- Use standard, portable relational SQL (`CREATE TABLE`, `UNIQUE`, `FOREIGN KEY`, `CHECK`, partial unique indexes, explicit transactions).
- **Avoid** engine-specific concurrency primitives such as PostgreSQL `SELECT ... FOR UPDATE`, advisory locks (`pg_advisory_lock`), `LISTEN`/`NOTIFY`, temporary tables, or unlogged tables.
- Represent budget reservations and intent uniqueness through explicit relational state updates (`UPDATE ... WHERE ...`) and enforced `UNIQUE` / partial unique constraints inside short ACID transactions.

### Control-Plane Access Model (Deployed)

- **Databricks App (UI & domain services):** Connects to Lakebase using the app's service principal (`PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` / dynamic OAuth credentials). Because Lakebase connections from Databricks Apps execute under the app service principal rather than end-user OBO tokens, domain services enforce end-user RBAC and write the originating human identity into every audit row.
- **Materialisation Jobs (Lakeflow Jobs):** Connect directly to Lakebase over the PostgreSQL wire protocol using the execution service principal's OAuth client credentials and `generate_database_credential()` (`POST /api/2.0/database/credentials`, refreshed before 1-hour expiry) to reserve cumulative budget, record spend, update attempt status, and commit/confirm publication intents.
- **Production incremental pipelines:** Have **zero** Lakebase dependency; they read and write exclusively in the data plane ([ADR-0007](./0007-pipeline-integration-library.md)).

## Comparison Criteria

| Criterion | Lakebase (Managed PostgreSQL) | Delta Lake (Unity Catalog Tables) |
| --- | --- | --- |
| **Multi-table ACID transactions** | **Native** (atomic update of manifest + plan + authorisation + intent in one transaction) | **Not supported** across multiple tables |
| **Enforced uniqueness & FK integrity** | **Enforced** (`PRIMARY KEY`, `UNIQUE`, partial unique index, `FOREIGN KEY`, `CHECK`) | `PK`/`FK` are **informational (`NOT ENFORCED`)**; only `CHECK`/`NOT NULL` enforced |
| **Atomic budget reservation** | Single-row/plan atomic transactional check (`recorded + reserved <= budget`) | High OCC conflict risk or lost-update bugs under concurrent attempts |
| **App UI latency** | Low-millisecond OLTP point queries and small mutations | Second-scale Spark/SQL warehouse overhead + small-file proliferation |
| **Databricks Apps, Jobs & DABs integration** | Native Databricks Apps resource (`PGHOST`, SP role mapping); standard Postgres wire access from Jobs via `generate_database_credential()`; native DABs support (CLI v0.287+) | Native via SQL Statement Execution API / Spark |
| **Operational caveats verified** | 1h OAuth token expiry (`generate_database_credential`), scale-to-zero drops connections/session state, `sslmode=require`, regional GA availability | Requires regular `OPTIMIZE`/`VACUUM` on tiny OLTP tables; no cross-table atomicity |

## Rationale

Control-plane correctness depends on multi-entity state transitions (e.g., recording an authorisation while transitioning a manifest to `APPROVED` and checking `expected_generation`), atomic cumulative budget reservation (Invariant 8), and duplicate intent prevention (`UNIQUE(publication_id)` and partial unique index on active intents). Delta Lake cannot enforce `UNIQUE` or `FOREIGN KEY` constraints and does not support multi-table ACID transactions. Lakebase provides standard PostgreSQL ACID semantics natively inside Databricks for both the Databricks App and Lakeflow materialisation jobs.

## Alternatives Considered

1. **Delta Lake tables for the control plane:** Rejected due to lack of multi-table ACID transactions, lack of enforced `PRIMARY KEY`/`UNIQUE` constraints, and poor OLTP ergonomics/small-file overhead for interactive UI operations.
2. **External PostgreSQL (e.g., AWS RDS / Cloud SQL):** Rejected because it violates the Databricks-native objective and requires external VPC peering, secret management, and infrastructure outside DABs.

## Consequences & Risks

- **Positive:** Strong relational integrity locally (SQLite) and deployed (Lakebase); shared behavioural contract tests transfer cleanly across both engines when engine-specific locking is avoided; production incremental pipelines stay decoupled from Lakebase.
- **Operational requirements for Phase 2:**
  - Connection pools in both the Databricks App and Lakeflow materialisation job workers MUST dynamically refresh 1-hour OAuth tokens via `generate_database_credential()` before opening new connections.
  - Because app queries run under the app's service principal, domain services MUST enforce end-user RBAC and write originating user identity into every audit row.
  - Connections MUST handle scale-to-zero reconnects gracefully (`sslmode=require`, short retry on transient disconnect, zero reliance on session state or advisory locks).
  - Target workspace region must support Lakebase GA.

## Verification Plan

- **Phase 1:** Shared behavioural contract tests verify SQLite control-plane persistence functions (atomic budget reservation under concurrency, partial unique intent enforcement, multi-step rollback on error) without relying on engine-specific locks.
- **Phase 2 (Databricks Workspace — untested assumption):** Run the same contract test suite against a Lakebase instance from both a Databricks App and a Lakeflow Job worker, explicitly testing 1-hour OAuth token refresh and reconnect behaviour after scale-to-zero.
