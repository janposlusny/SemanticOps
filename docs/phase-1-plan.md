# Phase 1 Implementation Plan — Local Vertical Slice

Phase 1 starts following ratification of the Phase 0 architecture and ADRs ([ADR-0002](./adr/0002-published-read-model.md) `current_results` and [ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md)). It builds the full local vertical slice in two milestones—**Milestone A (Business Value)** and **Milestone B (Production Correctness)**—using the final domain and data model from day one so Milestone B hardens rather than redesigns.

---

## 1. Pinned Toolchain & Dependencies

- **Python:** `>=3.12,<3.14` (local `.python-version` pinned to `3.12`, managed via `uv`)
- **Runtime dependencies (verified PyPI versions):**
  - `pydantic==2.14.4`
  - `pyyaml==6.0.4`
  - `duckdb==2.0.1`
  - `streamlit==1.68.0`
  - `mlflow-skinny==3.18.1`
- **Dev / CI dependencies (verified PyPI versions):**
  - `ruff==0.17.7`
  - `pytest==9.2.0`
  - `mypy==2.4.1`

No FastAPI, React, external queues, external databases, or DI frameworks.

---

## 2. Milestone A — Business Value

**Goal:** Eliminate the manual engineering loop (`edit -> experiment -> approve -> reprocess -> publish`) using the final schema (`TransformationContract`, `Draft`, `EvaluationRun`, `TransformationManifest`, `AcceptanceEvidence`, `ExecutionPlan`, `Authorisation`, `ExecutionAttempt`, `Result`, `ResultFailure`, `Publication`).

**Execution sequence:** Complete and pass the entire headless pipeline, CLI demo (`uv run semanticops demo`), parity tests, and E2E invariant tests **before** writing any Streamlit UI code.

### 2.1 Core Components (Headless First)

1. **Contract, Canonical `v1` Hash & Synthetic Use Case (`contracts/customer_sentiment.yaml`, `datasets/*.jsonl`)**
   - Bilingual Czech & English synthetic customer conversations seeded into a plain source table `customer_conversations(conversation_id, language, text, updated_at)` with no SemanticOps-specific columns ([ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md)), plus `customer_conversations_history` for local snapshot pinning.
   - Conversations cover: complaints about third-party companies, mid-conversation sentiment shifts, sarcasm, mixed sentiment, and irrelevant/injected instructions.
   - Separate `exploration.jsonl`, `validation.jsonl`, and `acceptance.jsonl` datasets.
   - Output schema: `sentiment` (`positive | neutral | negative`) and `explanation` (string).
   - Contract specifies `deletion_semantics`, `max_result_retries`, `production_execution_policy` (`max_cost_per_run`, `max_daily_cost`), and `non_published_retention_days`.

2. **Deterministic Local Inference Fake (`src/semanticops/inference/fake.py`)**
   - Strict, documented directive grammar (e.g., `Classify complaints about other companies as <positive|neutral|negative>.`).
   - Unsupported or unparseable directives raise an explicit `UnsupportedConfigurationError` (no silent fallback).
   - Reports simulated prompt/completion token counts and simulated latency so budgets and metrics are enforced deterministically.

3. **Persistence Layer (`src/semanticops/persistence/`)**
   - **Control plane (`sqlite_cp.py`):** Explicit functions (no generic repository) managing `contracts`, `drafts`, `evaluation_runs`, `manifests`, `acceptance_evidence`, `execution_plans`, `authorisations`, `execution_attempts`, `execution_intents`, `publication_intents` (with partial unique index `WHERE status IN ('PENDING', 'CONFIRMED')` per [ADR-0001](./adr/0001-publication-protocol.md)), and `audit_events`.
   - **Data plane (`duckdb_dp.py`):** Separate `.duckdb` file managing the real source table (`customer_conversations` + local history for snapshot simulation), `eval_datasets`, `results`, `result_failures`, `publication_history`, and generating the per-transformation `v_<transformation_id>_current_results` SQL view ([ADR-0002](./adr/0002-published-read-model.md), [ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md)).
   - **MLflow integration (`mlflow_local.py`):** Thin wrapper logging evaluation runs, metrics, and dataset references locally (no Prompt Registry dependency per [ADR-0004](./adr/0004-prompt-registration-identity.md)).

4. **Domain Services & Server-Side RBAC (`src/semanticops/services/`)**
   - Explicit `ActorContext` fixture for `stakeholder`, `reviewer`, `operator`, `governance`, and `execution` identities.
   - Enforces role permissions on every read/write call, self-approval rejection, manifest freezing (SHA-256 content-addressed), acceptance evidence isolation (stakeholders see aggregate pass/fail and aggregate metrics only), durable `execution_intent` submission, and conditional `publication_history` commit.

5. **Deterministic Evaluation (`src/semanticops/domain/evaluation.py`)**
   - Computes accuracy, macro F1, per-class precision/recall, confusion matrix, structured-output validity rate, distribution shift vs. published release, critical slice/class regression gates, and simulated cost/latency.

6. **Pipeline Library & Onboarding Example (`src/semanticops/pipeline/`, `examples/onboarding/`, `docs/onboarding.md`)**
   - Implements `resolve_published_release`, `resolve_plan_release`, `compute_input_revision`, `records_missing_results`, and `write_results` ([ADR-0007](./adr/0007-pipeline-integration-library.md)).
   - Delivers `before_pipeline.py`, `after_pipeline.py`, and `docs/onboarding.md` showing the **exact measured diff** in the pipeline script plus the one-time downstream consumer cutover to `v_customer_sentiment_current_results`.

7. **CLI Demo (`uv run semanticops demo`) & Milestone A Tests**
   - `demo` executes all 8 Milestone A steps end-to-end without the UI:
     1. Seed Czech & English conversations.
     2. Materialise and publish initial release (generation 1).
     3. Create draft, modify directive (e.g., third-party complaints `negative -> neutral`), evaluate on exploration & validation.
     4. Freeze & submit manifest and execution plan; run acceptance and produce aggregate evidence.
     5. Demonstrate self-approval refusal, then approve via a distinct reviewer identity.
     6. Start materialisation automatically via durable `execution_intent`.
     7. Validate coverage & quality gates and publish (generation 2).
     8. Print `v_customer_sentiment_current_results` and changed classifications.
   - **Tests before UI:**
     - `tests/unit/test_revision_parity.py`: verifies byte-identical `input_revision` between Python `compute_input_revision` and DuckDB SQL across Czech diacritics, `NULL`s, empty strings, delimiters (`:;`), quotes, newlines, emojis, and prompt-injection payloads ([ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md)).
     - `tests/integration/test_milestone_a.py`: executes the full 8-step lifecycle and asserts **Invariants 1, 3, 4, 5, 6, 7, and 9** after every step.

### 2.2 Minimal Streamlit UI (`uv run semanticops ui`) — After CLI Demo Passes

- **Stakeholder view:** inspect published release, edit draft prompt/config, run exploration/validation evals, compare vs. published, submit manifest + plan.
- **Reviewer view:** inspect prompt diff, manifest, aggregate acceptance evidence, regression checks, scope, estimated cost, approve or reject with reason.

---

## 3. Milestone B — Production Correctness

**Goal:** Prove the architecture handles cross-store crashes, concurrency races, mid-flight source mutations, budget exhaustion, convergence, and rollback without violating any invariant.

### 3.1 Hardening & Failure Capabilities

1. **Fault Injection & Cross-Store Reconciliation (`publication_id` + `execution_intent`)**
   - Deterministic fault-injection hooks at every cross-store boundary:
     - between `execution_intent` creation and runner launch,
     - mid-materialisation crash (partial rows committed in `results`),
     - between `publication_history` commit and control-plane `publication_intent` confirmation,
     - transient failure at `publication_history` reconciled to `FAILED` followed by retry at the same `expected_generation` (validating the partial unique index),
     - duplicate publish/submission calls.
   - Reconciliation using `publication_id` lookup in `publication_history`—including after subsequent publications have advanced `generation` further.

2. **Mid-Run Source Mutations & Erasure**
   - Source revision correction, late arrival, and record deletion while a materialisation attempt is `RUNNING`.
   - Catch-up pass before coverage validation and publication.
   - Snapshot invalidation handling ([ADR-0005](./adr/0005-snapshot-pinning-and-erasure.md)) + erasure propagation across both `hard_delete` and `soft_delete` contract modes, verifying zero deleted records in the view and `results`, and zero raw inputs in logs/audit events.

3. **Cumulative Budget Accounting & Standing Production Caps**
   - Reserve budget atomically in SQLite before inference; record actual simulated spend.
   - Exceeding plan budget stops cleanly with `BUDGET_EXHAUSTED`; resuming requires a new budget authorisation referencing `execution_plan_id` (Invariant 8).
   - Production incremental runner enforces `contract.production_execution_policy` spend/record caps during bursts of source corrections.

4. **Post-Publish Production Convergence & Rollback**
   - Incremental production entry point converges newly arrived / corrected records to `READY` without changing `generation`; permanently failing records (after `max_result_retries`) transition to `FAILED` in `v_<transformation_id>_current_results`.
   - Rollback to generation 1 release as **generation 3** under a rollback authorisation: checks `non_published_retention_days` window, runs catch-up for revisions changed since generation 1, validates coverage, and commits generation 3 atomically.

5. **Extended Demo (`uv run semanticops demo --failures`)**
   - Exercises all 6 Milestone B scenarios while asserting **all 10 invariants** after every step.

6. **Comprehensive Test Suite & Shared Persistence Contract Tests**
   - **Shared behavioural contract tests (`tests/contract/`):** Pure interface tests against control-plane and data-plane persistence functions (future Databricks Lakebase & Delta adapters must pass these plus workspace integration tests).
   - **Targeted failure & edge-case tests (`tests/integration/test_milestone_b.py` + `tests/unit/`):**
     - Unauthorised operations for every role
     - Self-approval refusal
     - Stale approval rejection (`expected_generation` changed before publish)
     - Duplicate manifest/intent submissions
     - Concurrent publication attempts racing for the same generation
     - Retry at the same `expected_generation` after a transient publication failure
     - Partial failure at every cross-store boundary
     - Reconciliation of `publication_id` after a later publication
     - Retries without overwriting committed valid results
     - Cumulative budget across multiple attempts
     - Standing production spend cap enforcement during a correction burst
     - Invalid model outputs (schema violations/refusals recorded in `result_failures` with capped retry count and surfacing as `result_status = 'FAILED'` in the view)
     - Unsupported directive error (no fallback)
     - Mid-run source corrections, late arrivals, and deletions (`hard_delete` and `soft_delete`), plus explicit mid-run erasure race test: erase a record mid-run, finish the run, and assert that no result exists for that record in `results` or the read model
     - Rollback rejected outside `non_published_retention_days` window
     - Acceptance run rate limits per `(transformation_id, acceptance_dataset_version, window)`
     - Acceptance inputs, labels, failures, and traces strictly hidden from stakeholder identities (Invariant 10)

7. **Repository Documentation & CI**
   - Finalise `README.md`, `AGENTS.md`, `docs/security.md`, `docs/onboarding.md`, and `.github/workflows/ci.yml` running `ruff check`, `ruff format --check`, `mypy`, and `pytest`.
