# SemanticOps Architecture (Phase 0)

## 1. System Overview & Core Simplification

SemanticOps separates **business semantics** (prompts, inference configuration within an engineer-owned contract, evaluation, and governance approvals) from **execution infrastructure** (Lakeflow Jobs, Delta Lake tables, and production inference pipelines).

The architecture splits persistence cleanly into two stores with no distributed transactions across them:

- **Control plane** (`SQLite` locally; `Lakebase` PostgreSQL deployed): workflow state—contracts, drafts, evaluation runs, frozen manifests, acceptance evidence, execution plans, authorisations, execution attempts, durable `execution_intent` / `publication_intent` records, and audit events.
- **Data plane** (`DuckDB` locally; `Delta Lake` in Unity Catalog deployed): real source tables (unmodified by SemanticOps), evaluation datasets, immutable per-release `results` and `result_failures`, the authoritative `publication_history` table, and per-transformation published read-model views (`v_<transformation_id>_current_results`).

**Key design simplifications:**
1. When a release is published, the immutable, content-addressed `manifest_json` is embedded directly in the `publication_history` row. **Production incremental pipelines only touch the data plane**—zero runtime dependency on Lakebase/SQLite or MLflow.
2. **MLflow Prompt Registry (Beta) is dropped** from Phase 1/2 requirements ([ADR-0004](./adr/0004-prompt-registration-identity.md)). Authoritative prompt versions and human authorship live in the control plane and frozen manifests; MLflow is used strictly for evaluation run logging and evaluation dataset lineage.
3. Per-transformation views compute `input_revision` (length-prefixed UTF-8 SHA-256) and apply contract `deletion_semantics` directly over the unmodified source table ([ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md)).

```mermaid
flowchart LR
    U["Stakeholder / Reviewer / Governance / Operator"] --> APP["Databricks App / Local Streamlit UI & CLI"]
    APP --> SVC["Domain Services & Server-Side RBAC"]
    SVC --> CP[("Control Plane<br/>SQLite (local) / Lakebase (deployed)")]
    SVC --> MLF["MLflow<br/>Eval Run Logging & Dataset Lineage"]
    SVC --> DP[("Data Plane<br/>DuckDB (local) / Delta Lake (deployed)")]
    JOB["Materialisation Job (Lakeflow / Local Runner)"] --> SVC
    JOB --> DP
    PROD["Production Pipeline"] --> LIB["semanticops.pipeline Library"]
    LIB --> DP
```

*(Note: Materialisation jobs connect to the control plane—Lakebase via execution service principal + `generate_database_credential()` in Phase 2—to reserve cumulative budget, record spend, and update attempt/intent state; production incremental pipelines do not.)*

---

## 2. Domain Model & Explicit State Machines

All privileged state transitions are explicit, server-side authorised, and audit-logged with the originating human identity.

| Entity | Store | Key Fields & Lifecycle |
| --- | --- | --- |
| **Transformation Contract** | Control plane (YAML + Pydantic) | Engineer-owned: `transformation_id`, `source_table`, `source_record_id`, ordered `input_fields` with types, canonical `v1` `input_revision` hash strategy, source consistency boundary, `deletion_semantics` (`hard_delete` / `soft_delete` / future `cdc_tombstone`), output schema, allowed model endpoints & parameter ranges, evaluation metrics/thresholds/critical regression gates, required approval roles & self-approval policy, rollback role & window, eval/reprocessing cost limits, `production_execution_policy` (`max_cost_per_run`, `max_daily_cost`), `max_result_retries`, `non_published_retention_days` (bounds rollback window). |
| **Draft** | Control plane | Mutable stakeholder workspace: `draft_id`, `transformation_id`, `prompt_text`, `inference_config`, `notes`, `created_by`. |
| **Evaluation Run** | Control plane + MLflow | Immutable record of evaluating a prompt + config against a specific dataset version (`exploration` or `validation`). |
| **Transformation Manifest** | Control plane + embedded at publish | Immutable, SHA-256 content-addressed release (`release_id`). Captures **what executes** and nothing else: exact prompt text/version, model ID & revision, inference config, contract version, pre/post-processing versions, `base_release_id`, `submitted_by`. States: `SUBMITTED -> APPROVED \| REJECTED \| SUPERSEDED \| WITHDRAWN`. Never mutated; changes create a new draft and new manifest. |
| **Acceptance Evidence** | Control plane + MLflow | Immutable post-submission evaluation record: `manifest_hash`, `acceptance_dataset_version`, metrics, gate outcomes, timestamp. Same manifest can be re-evaluated against a newer acceptance dataset without changing `release_id`. |
| **Execution Plan** | Control plane | References one manifest: reprocessing scope (MVP: full history), snapshot **policy** (e.g., latest source version at attempt start retained ≥ N days), cumulative inference budget across all attempts, coverage tolerance, `expected_publication_generation`. |
| **Authorisation** | Control plane | Explicit auditable record naming actor, rationale, and bound object IDs:<br>1. **Publish new release**: binds `manifest_hash`, `acceptance_evidence_id`, `execution_plan_id`.<br>2. **Retry failed materialisation**: references existing approval within remaining plan budget.<br>3. **Continue after budget exhaustion**: new budget authorisation referencing `execution_plan_id`.<br>4. **Roll back**: references target `release_id` and `expected_generation` under contract rollback policy.<br>5. **Incremental production**: standing production execution policy with per-run/daily spend cap. |
| **Execution Attempt** | Control plane | Belongs to a plan. States: `PENDING -> RUNNING -> SUCCEEDED \| FAILED \| CANCELLED \| BUDGET_EXHAUSTED`. Records concrete `source_snapshot_ref`, estimated cost, `reserved_budget`, and `recorded_spend`. |
| **Result & Failure** | Data plane | `results` logical key `(transformation_id, input_record_id, input_revision, release_id)`. Stores `result_json`, `processed_at`, `execution_attempt_id`. **First committed valid result wins**; subsequent writes for the same key are no-ops. Schema violations/refusals upsert into `result_failures` (strictly 1 row per key: `retry_count`, `last_error_code`), never into `results`; once `retry_count >= max_result_retries`, the view surfaces `result_status = 'FAILED'`. |
| **Publication** | Data plane (`publication_history`) | Pre-generated `publication_id`, `transformation_id`, `release_id`, `manifest_json`, `authorisation_id`, `authorisation_kind`, `execution_plan_id`, `execution_attempt_id`, `previous_generation`, `generation`, `source_snapshot_ref`, `published_by`, `published_at`. Append-only; `generation` strictly increments; rollbacks create a new generation. Incremental processing never increments `generation`. |

> **Reproducibility guarantee:** SemanticOps guarantees **reproducible configuration** (exact frozen prompt, model/revision, inference parameters, and pre/post-processing code captured in the content-addressed manifest). It does **not** guarantee identical model outputs across re-runs when using stochastic LLM endpoints; deterministic outputs in Phase 1 are a property of the local rule-based fake classifier used to test lifecycle mechanics.

---

## 3. Cross-Store Reliability, Publication Sequence & Invariants

Because there is no distributed transaction across Control Plane, MLflow, Lakeflow Jobs, and Delta Lake, SemanticOps uses **durable intents**, **idempotent submission**, and **reconciliation**:

- **Durable execution intent:** Before submitting a materialisation job, the control plane commits an `execution_intent` with a deterministic `idempotency_token` (≤ 64 characters for Lakeflow Jobs API 2.2). Submission retries reuse the same token; reconciliation queries the job runner by token/run ID.
- **Durable publication intent:** Before writing to `publication_history`, the control plane commits a `publication_intent` containing a pre-generated UUID `publication_id` and `expected_generation`, guarded by a partial unique index `WHERE status IN ('PENDING', 'CONFIRMED')` (so transient `FAILED` intents never block legitimate retries at the same generation). The data-plane write conditionally inserts at `previous_generation + 1` only if `COALESCE(MAX(generation), 0) = previous_generation` and `publication_id` is not already present (under `Serializable` isolation without deletion vectors; see [ADR-0001](./adr/0001-publication-protocol.md)).

```mermaid
sequenceDiagram
    participant Svc as Domain Service
    participant CP as Control Plane (SQLite / Lakebase)
    participant DP as Data Plane (DuckDB / Delta)

    Svc->>CP: Commit publication_intent(publication_id, expected_gen, PENDING)
    Svc->>DP: Conditional MERGE into publication_history (gen = expected_gen + 1)
    alt Commit succeeds
        DP-->>Svc: Committed
        Note over Svc,CP: Crash here leaves intent PENDING in CP
        Svc->>CP: Mark publication_intent CONFIRMED
    else Crash or timeout before response
        Svc->>DP: Reconcile: SELECT generation FROM publication_history WHERE publication_id = ?
        alt Found in publication_history
            DP-->>Svc: Row exists (even if newer generations followed)
            Svc->>CP: Mark publication_intent CONFIRMED
        else Not found
            DP-->>Svc: Not committed
            Svc->>CP: Mark publication_intent FAILED (allows clean retry at expected_gen)
        end
    end
```

### Enforcement of the 10 Invariants

| # | Invariant | Enforcement Mechanism |
| --- | --- | --- |
| 1 | Published read model contains results of a single release only | `v_<transformation_id>_current_results` joins against `publication_history` at `MAX(generation)` for that `transformation_id` and filters `results.release_id = current_pub.release_id`. |
| 2 | Published read model satisfies selected consistency model & excludes deleted records | Generated view queries the real source table directly, excludes deletions per `contract.deletion_semantics`, and exposes `READY \| PENDING \| FAILED`; see [ADR-0002](./adr/0002-published-read-model.md) and [ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md). |
| 3 | `generation` strictly increases; append-only history; `publication_id` unique | Conditional `MERGE` under `Serializable` + Delta `CHECK` constraints (`generation >= 1`, `previous_generation = generation - 1`) + CP partial unique index on active intents & `UNIQUE(publication_id)`. |
| 4 | Rejected, withdrawn, superseded, unapproved, or failed release never forward-published | Domain service validates manifest state = `APPROVED`, passing acceptance evidence, valid publish authorisation, and `SUCCEEDED` attempt with verified coverage before creating `publication_intent`. |
| 5 | Committed result is never overwritten or changed | `write_results` performs insert-only `MERGE ... WHEN NOT MATCHED THEN INSERT` (local `INSERT ... ON CONFLICT DO NOTHING`) keyed on `(transformation_id, input_record_id, input_revision, release_id)`. |
| 6 | Every publication references required authorisation whose `expected_generation` matched replaced generation | Authorisation record binds `expected_generation`; domain service checks `expected_generation == current_generation` before publish; conditional `MERGE` verifies `previous_generation` atomically at write time. |
| 7 | Where policy forbids self-approval, approver differs from submitter | Domain service rejects `approve_manifest` when `contract.forbid_self_approval` is true and `actor.id == manifest.submitted_by`. |
| 8 | Cumulative recorded spend + reserved budget ≤ authorised budget | Atomic control-plane transaction updates `execution_attempts.reserved_budget` only if `SUM(recorded_spend + reserved_budget) + request <= authorised_budget`; otherwise transitions to `BUDGET_EXHAUSTED`. |
| 9 | Every published result attributable to input revision, release, and execution attempt | Every row in `results` stores `(input_revision, release_id, execution_attempt_id)` and the view projects them directly. |
| 10 | Stakeholder identities never read acceptance inputs, labels, failures, or traces | Separate RBAC checks on every query/service method; stakeholders receive aggregate pass/fail and aggregate metrics only; acceptance tables in UC restricted to governance & execution identities. |

---

## 4. Published Read Model & Extensibility

Phase 1 uses **`current_results`** (ratified per [ADR-0002](./adr/0002-published-read-model.md)). Consumers query the contract-generated SQL view `v_<transformation_id>_current_results` over the real source table ([ADR-0008](./adr/0008-source-table-model-and-revision-hashing.md)):

- Newly ingested or corrected source records immediately expose their current `input_revision` as `PENDING` until the production pipeline catches up (bounded by `production_execution_policy` spend caps).
- Records exceeding `contract.max_result_retries` surface explicitly as `FAILED`.
- Deleted records vanish immediately per `contract.deletion_semantics`.
- `published_snapshot` can be added later as a second view using `publication_history.source_snapshot_ref` (`VERSION AS OF`) without altering `results` storage.

---

## 5. Deletion, Privacy & Retention

See [ADR-0005](./adr/0005-snapshot-pinning-and-erasure.md) for the full protocol:

- **Erasure wins over pinned snapshots (with write-time & post-attempt guards):** Legal erasure (`DELETE` + `REORG TABLE ... APPLY (PURGE)` + `VACUUM RETAIN 0 HOURS` when urgent) is never blocked by an in-flight materialisation snapshot. An erasure tombstone ledger (`erased_records`), write-time filtering in `write_results`, and a post-attempt sweep guarantee an in-flight run reading a pinned snapshot never recreates erased results. If `VACUUM` invalidates an active snapshot mid-run, the attempt fails cleanly and a retry pins the post-purge snapshot while reusing already-committed valid results for unaffected records.
- **No raw input logging:** Control-plane audit logs, `result_failures` summaries, and MLflow batch runs do not log raw conversation text by default.
- **Retention:** `contract.non_published_retention_days` governs retention of historical `results` rows and bounds the valid rollback window.

---

## 6. Identity, Authorisation & Acceptance Data Isolation

- **Roles:** `stakeholder`, `reviewer`, `operator`, `governance`, `execution`. Deployed roles map to Databricks workspace groups; local mode uses an explicit identity fixture.
- **Server-side enforcement:** Every domain service method accepts an explicit `ActorContext` and checks role permissions before reading or mutating state.
- **Acceptance run limits & residual risk:** Acceptance runs are rate-limited per `(transformation_id, acceptance_dataset_version, time_window)` (not per draft, which would be bypassed by creating new drafts). **Residual risk:** Even with hidden acceptance inputs and rate limits, repeated `SUBMIT -> ACCEPTANCE EVAL -> WITHDRAW -> NEW DRAFT` iterations leak aggregate pass/fail and metric deltas over time; governance must periodically rotate acceptance dataset versions and audit submission frequency.

---

## 7. Bounded Comparison: SemanticOps vs Promptfoo vs Langfuse vs MLflow

| Dimension | Promptfoo | Langfuse | MLflow (3.x + UC) | SemanticOps |
| --- | --- | --- | --- | --- |
| **Primary focus** | Pre-deploy CLI/CI prompt testing & adversarial red-teaming | Application-layer prompt CMS, online tracing & user feedback | ML/GenAI experiment tracking, UC Prompt Registry & eval lineage | Governed prompt/config changes for batch/incremental data-plane transformations |
| **Prompt versioning & lineage** | Git/YAML files in repo | Dedicated UI + version labels (`production`, `staging`) | UC Prompt Registry (`register_prompt`, aliases) — Beta | Content-addressed `TransformationManifest` in CP + `publication_history` (optional UC mirror later) |
| **Evaluation & hidden acceptance** | YAML assertions, CI gates | Dataset evals + online LLM-judge sampling | `mlflow.genai.evaluate` + UC `EvaluationDataset` | **Reuses MLflow** eval logging & dataset lineage; adds server-enforced hidden acceptance data & rate limits |
| **Separation of duties & RBAC** | Git PR reviews (code-centric) | Project/org roles in Langfuse | UC schema/experiment ACLs | Contract-bounded stakeholder edits, explicit approval bindings, enforced non-self-approval |
| **Historical backfill & budget control** | None (eval only) | None (observability only) | None | Execution plans, pinned snapshots, cumulative spend + reserved budget across retries + production caps |
| **Atomic single-release publication & rollback** | None | Label swap (no data-plane consistency) | Alias swap (`set_prompt_alias`) | Append-only `publication_history` (`Serializable` conditional `MERGE`), coverage checks, generation-guarded rollback |
| **Incremental convergence & erasure** | None | Trace retention only | None | Idempotent `(record, revision, release)` results, post-publish convergence, contract deletion mapping & erasure propagation |
| **Databricks-native integration** | External CLI/Node tool | Self-hosted/cloud external service | Native | Native (Apps + OBO/SP, Lakebase, Delta/UC, MLflow, Lakeflow Jobs, DABs) |

**Distinctiveness assessment:** SemanticOps provides **little distinct value** in experiment logging, dataset storage, or generic metric computation—so it delegates experiment/dataset lineage to **MLflow** and metrics to deterministic Python, and drops MLflow Prompt Registry altogether rather than wrapping a Beta registry redundantly. Where SemanticOps is **genuinely distinct** (and where Promptfoo, Langfuse, and MLflow do not operate) is the governed **data-plane lifecycle**: binding a frozen stakeholder prompt/config change to hidden acceptance evidence, budgeted historical reprocessing, and atomic, generation-serialised single-release publication and rollback over unmodified source tables.

---

## 8. Proposed Minimal Repository Structure

```text
SemanticOps/
├── pyproject.toml                 # Pinned Python 3.12 dependencies, ruff, mypy, pytest config
├── README.md                      # Problem statement, architecture summary, quick start
├── AGENTS.md                      # Repository engineering & verification rules
├── .github/workflows/ci.yml       # Ruff lint/format, mypy, pytest
├── docs/
│   ├── architecture.md            # System architecture & comparison (this file)
│   ├── capability-matrix.md       # Native / thin / custom / limitations matrix
│   ├── phase-1-plan.md            # Milestone A & Milestone B plan
│   ├── security.md                # (Phase 1) AuthZ, acceptance isolation, privacy
│   ├── onboarding.md              # (Phase 1) Measured before/after diff & consumer cutover
│   └── adr/
│       ├── 0001-publication-protocol.md
│       ├── 0002-published-read-model.md
│       ├── 0003-control-plane-store.md
│       ├── 0004-prompt-registration-identity.md
│       ├── 0005-snapshot-pinning-and-erasure.md
│       ├── 0006-local-data-plane-store.md
│       ├── 0007-pipeline-integration-library.md
│       ├── 0008-source-table-model-and-revision-hashing.md
│       └── 0009-contract-evolution-and-governance-binding.md
├── contracts/
│   └── customer_sentiment.yaml    # Engineer-owned transformation contract
├── datasets/
│   ├── exploration.jsonl          # Czech & English synthetic conversations
│   ├── validation.jsonl
│   └── acceptance.jsonl           # Hidden from stakeholder identities
├── examples/onboarding/
│   ├── before_pipeline.py
│   └── after_pipeline.py
├── src/semanticops/
│   ├── domain/                    # Pydantic models, contract, state machines, canonical v1 hash, invariants
│   ├── persistence/               # Explicit SQLite (CP) & DuckDB (DP) functions + view DDL generator
│   ├── services/                  # Authoring, eval, approval, execution, publication, rollback
│   ├── pipeline/                  # Minimal pipeline integration library
│   ├── inference/                 # Deterministic local fake + strict directive parser
│   ├── ui/                        # Minimal Streamlit stakeholder & reviewer views (built after CLI demo passes)
│   └── cli.py                     # `semanticops demo`, `semanticops demo --failures`, `semanticops ui`
└── tests/
    ├── unit/                      # Includes Python vs DuckDB SQL input_revision parity tests
    ├── contract/                  # Shared behavioural contract tests for CP & DP stores
    └── integration/               # Milestone A E2E + Milestone B failure/invariant suite
```
