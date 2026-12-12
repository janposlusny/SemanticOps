# SemanticOps Capability Matrix (Phase 0)

This matrix maps every SemanticOps capability to Databricks/MLflow platform primitives, identifying what is **native**, what needs a **thin integration**, what requires **custom implementation**, and what **Beta / Preview / permission / workspace limitations** apply (verified against official documentation and SDK/PyPI versions as of this Phase 0 checkpoint).

---

## 1. Capability Classification Matrix

| Capability | Category | Platform Primitive / Implementation | Notes & Rationale |
| --- | --- | --- | --- |
| **Prompt versioning & immutable release identity** | **Custom implementation** (optional UC mirror later) | Content-addressed `TransformationManifest` in CP + `publication_history` | MLflow Prompt Registry (Beta) dropped from Phase 1/2 required path ([ADR-0004](./adr/0004-prompt-registration-identity.md)). |
| **Experiment & evaluation lineage logging** | **Native** / **Thin integration** | MLflow Tracking (`mlflow.start_run`, `log_metrics`, `log_params`) | Metrics computed in deterministic Python and logged to MLflow experiments linked to draft/manifest IDs. |
| **Evaluation datasets storage & ACLs** | **Native** | `mlflow.genai.datasets.create_dataset` / `get_dataset` (UC tables in Phase 2) | Stores versioned exploration, validation, and acceptance sets; UC table ACLs block stakeholders from reading acceptance data. |
| **Deterministic metrics & regression gates** | **Custom implementation** | Pure Python evaluator (`domain/evaluation.py`) | Computes accuracy, macro F1, per-class P/R, confusion matrix, output validity, distribution shift, critical slice gates, cost/latency. |
| **Transformation contract & canonical `v1` hash** | **Custom implementation** | YAML + Pydantic v2 + length-prefixed UTF-8 SHA-256 | Engineer-owned contract validation; identical `v1` hash in Python and SQL ([ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md)). |
| **Workflow control plane (drafts, approvals, budgets, intents)** | **Thin integration** (deployed) / **Custom** (local) | **Lakebase** PostgreSQL (deployed) / **SQLite** (local) | Multi-table ACID transactions, enforced `UNIQUE`/partial index/`FK`/`CHECK`, server-side budget reservation, audit log ([ADR-0003](./adr/0003-control-plane-store.md)). |
| **Data plane storage & time travel** | **Native** (deployed) / **Custom schema** (local) | **Delta Lake** in UC (deployed) / **DuckDB** (local) | Real source tables, `results`, `result_failures`, `publication_history`. |
| **Atomic single-release publication serialisation** | **Thin integration** + **Custom protocol** | Delta `MERGE` (`Serializable`, DVs off) + `CHECK` + CP `publication_intent` | Guarantees single-writer generation increment (`generation = previous_generation + 1`) and `publication_id` idempotency ([ADR-0001](./adr/0001-publication-protocol.md)). |
| **Published read model (`current_results`)** | **Native** SQL view | Contract-generated UC SQL View (deployed) / DuckDB View (local) | Reads real source table with contract deletion filter + `v1` hash + `results` + `result_failures` (`READY \| PENDING \| FAILED`) ([ADR-0002](./adr/0002-published-read-model.md), [ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md)). |
| **Batch materialisation execution & retries** | **Thin integration** | **Lakeflow Jobs** API 2.2 (`runs/submit` / `run-now`, `idempotency_token`) | Durable `execution_intent` with deterministic `idempotency_token` (≤ 64 chars); online repair via `runs/repair`. Job workers connect to Lakebase via SP + `generate_database_credential()`. |
| **App hosting & SSO / OBO user identity** | **Native** | **Databricks Apps** (`X-Forwarded-Email`, `X-Forwarded-User`, OBO) | Reverse proxy injects authenticated user headers into Streamlit (`st.context.headers`). |
| **Server-side RBAC, self-approval & rate limits** | **Custom implementation** | Domain services (`services/`) + identity group mapping | Enforces stakeholder/reviewer/operator/governance/execution roles, non-self-approval, acceptance rate limits, and standing production spend caps. |
| **Pipeline integration library** | **Custom implementation** | `semanticops.pipeline` (~5 explicit Python functions) | Reads `publication_history` + `results` in data plane only; idempotent first-valid-write-wins (`MERGE` / `INSERT ON CONFLICT`). |
| **Deployment packaging (Phase 2)** | **Native** | **Declarative Automation Bundles (DABs)** (`databricks.yml`) | Manages Databricks Apps, Lakeflow Jobs, and Lakebase Postgres resources natively without Terraform (CLI v0.279+/v0.287+). |
| **Local UI & deterministic inference fake** | **Custom implementation** | Streamlit + rule-based parser (`inference/fake.py`) | Minimal stakeholder/reviewer UI + strict directive classifier with simulated token counts (Phase 1 only). |

---

## 2. Beta / Preview / Permission / Workspace Limitations

Every platform limitation below was verified against current Databricks and MLflow documentation and directly shapes the Phase 0 ADRs:

1. **MLflow Prompt Registry in Unity Catalog — Beta (Avoided in Phase 1/2)**
   - Requires `CREATE FUNCTION`, `EXECUTE`, and `MANAGE` on the target UC schema, restricts `search_prompts()` to `catalog = '...' AND schema = '...'` only (no `LIKE`/tag filters), and blocks `delete_prompt()` until all versions are deleted.
   - **Mitigation:** Dropped as a required dependency ([ADR-0004](./adr/0004-prompt-registration-identity.md)). Only re-introduced if a deployment explicitly opts into a best-effort UC discoverability mirror.

2. **MLflow GenAI Evaluation Datasets & Companion Features**
   - UC-backed datasets (`mlflow.genai.datasets.create_dataset` / `get_dataset`) require `CREATE TABLE` privilege on the target schema.
   - Companion GenAI prompt-evaluation and production-monitoring features carry Beta status; SemanticOps mitigates instability by computing all classification metrics and gates in deterministic Python and using MLflow strictly for dataset storage, run logging, and lineage.

3. **Databricks Apps — User Authorisation (GA) & Group Visibility**
   - User authorisation (OBO) is **GA**, exposing `X-Forwarded-Email`, `X-Forwarded-User`, `X-Forwarded-Preferred-Username`, and `X-Forwarded-Access-Token` (when OBO is enabled and scopes are declared).
   - **Scope trap:** If an app declares no API scopes, it receives only baseline identity scopes (`iam.current-user:read`, `iam.access-control:read`).
   - **Account vs. workspace SCIM limitation:** Account-level IdP groups may not appear in workspace-local SCIM (`/api/2.0/preview/scim/v2/`) unless explicitly synced/assigned to the workspace.
   - **Local mode:** `X-Forwarded-*` headers are absent outside Databricks Apps proxy and are supplied by an explicit local identity fixture.

4. **Lakebase (Managed Serverless PostgreSQL) — GA (AWS & Azure)**
   - **1-hour OAuth token expiry:** `generate_database_credential()` tokens expire after 60 minutes; connection pools in both Databricks Apps and Lakeflow Job workers must refresh tokens dynamically (no static startup passwords).
   - **Service-principal connections (no user OBO inside Lakebase):** Databricks Apps connects to Lakebase using the app's service principal role (not end-user OBO context), and Lakeflow Jobs connect using the execution service principal's OAuth token. Domain services must enforce end-user RBAC and write human audit columns explicitly.
   - **Scale-to-zero state loss:** Scaling to zero closes active connections and drops all session-scoped objects (temp tables, prepared statements, **advisory locks**, `LISTEN`/`NOTIFY`). Unlogged tables are lost on restart. `sslmode=require` is mandatory.
   - **Regional availability:** GA on AWS and Azure across supported regions (must be verified per target workspace in Phase 2).

5. **Delta Lake — Isolation, Constraints, Deletion Vectors & VACUUM**
   - **`PRIMARY KEY` / `FOREIGN KEY` are `NOT ENFORCED`:** Unity Catalog PK/FK constraints are informational only and do **not** prevent duplicate rows on write. Only `NOT NULL` and `CHECK` constraints are enforced.
   - **Row-Level Concurrency (RLC) pitfall:** Under default `WriteSerializable` with Deletion Vectors enabled (DBR 14.3+ on unpartitioned tables), concurrent `MERGE` transactions only conflict when modifying the *same existing row*. Insert-only concurrent `MERGE` targeting non-existent keys requires `'delta.isolationLevel' = 'Serializable'` and `'delta.enableDeletionVectors' = 'false'` ([ADR-0001](./adr/0001-publication-protocol.md)).
   - **Logical vs. physical deletion:** Standard `DELETE` (especially with Deletion Vectors) is logical only. Physical GDPR erasure requires `DELETE` → `REORG TABLE ... APPLY (PURGE)` → `VACUUM ... RETAIN 0 HOURS` (with safety check override), which breaks active time-travel snapshots ([ADR-0005](./adr/0005-snapshot-pinning-and-erasure.md)).

6. **Lakeflow Jobs API 2.2**
   - `idempotency_token` is capped at **64 characters**.
   - Job run history expires after **60 days**; referencing an expired/deleted `idempotency_token` errors or ceases deduplication.

7. **Declarative Automation Bundles (DABs)**
   - Renamed from Databricks Asset Bundles in March 2026 (`databricks.yml` syntax unchanged). Direct deployment engine (CLI v0.279+) removes Terraform; Lakebase project/branch resource support requires CLI v0.287+.

---

## 3. Verified Dependency & SDK Versions

Pinned versions verified on PyPI for Phase 1 (`Python >=3.12,<3.14` via `uv 0.11.24`):

| Package | Pinned Version | Role |
| --- | --- | --- |
| `pydantic` | `2.14.4` | Contract, manifest, state, and schema validation |
| `pyyaml` | `6.0.4` | Transformation contract YAML parsing |
| `duckdb` | `2.0.1` | Local data-plane store |
| `streamlit` | `1.68.0` | Minimal stakeholder & reviewer UI |
| `mlflow-skinny` | `3.18.1` | Local MLflow tracking / evaluation lineage |
| `ruff` | `0.17.7` | Linting and formatting (dev/CI) |
| `pytest` | `9.2.0` | Unit, contract, and integration tests (dev/CI) |
| `mypy` | `2.4.1` | Static type checking (dev/CI) |
| `databricks-sdk` | `0.175.0` | *Phase 2 reference only* (not installed in Phase 1) |
