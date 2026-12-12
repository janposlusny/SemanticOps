# SemanticOps Security, Authorisation & Privacy Model

## 1. Roles & Server-Side RBAC

All privileged actions are enforced in domain services (`src/semanticops/services/workflow.py`) via explicit `ActorContext` role checks—never through UI controls alone.

| Role | Permitted Actions | Explicitly Forbidden |
| --- | --- | --- |
| `stakeholder` | Create/edit drafts within contract, run exploration/validation evaluations, freeze & submit manifest/plan, view pass/fail acceptance outcomes only | Approve/reject manifests, view acceptance metrics/confusion matrix/inputs/labels/failures, trigger materialisation/publish/rollback, supply SQL/endpoints |
| `reviewer` | View prompt diffs, aggregate acceptance evidence, plans, estimated cost; approve/reject manifests (unless submitter); authorise budget extensions; roll back | Self-approve own submission (`forbid_self_approval: true`), view acceptance raw inputs/failure details |
| `operator` | Register engineer-owned contracts, publish materialised attempts, retry/reconcile intents, roll back within retention window | View acceptance raw inputs/failure details |
| `governance` | Inspect acceptance inputs, labels, and per-record failure details (`get_acceptance_failure_details`), register contracts | Bypass manifest approval rules |
| `execution` | Run acceptance evaluations, materialisation jobs, and incremental production convergence | Approve releases or mutate contracts |

## 2. Deployed Identity & Attribution (Phase 2)

- **Databricks Apps SSO/OBO:** Human identity arrives via reverse-proxy headers (`X-Forwarded-User`, `X-Forwarded-Email`) and maps from workspace groups to SemanticOps roles.
- **Control Plane (Lakebase):** Connects via service principal (`DATABRICKS_CLIENT_ID` / `generate_database_credential()`), while domain services record both `actor_user_id` / `actor_email` (human) and `acting_principal` (service principal) in every `audit_events` row ([ADR-0003](./adr/0003-control-plane-store.md), [ADR-0004](./adr/0004-prompt-registration-identity.md)).
- **`publication_history` Unity Catalog ACLs:** Only the SemanticOps publishing service principal holds `MODIFY` on `publication_history`; pipelines, dashboards, stakeholders, and engineers receive `SELECT` only ([ADR-0001](./adr/0001-publication-protocol.md)). This is the primary defence against out-of-band blind `INSERT`s.
- **No arbitrary stakeholder inputs:** Stakeholders can edit only prompt directives and bounded inference parameters (`allowed_models`, `temperature`, `max_tokens`) declared in the engineer-owned YAML contract.

## 3. Acceptance Data Isolation & Overfitting Mitigation

- **Invariant 10 enforcement:**
  - `get_acceptance_evidence_summary` returns `StakeholderAcceptanceView` (pass/fail + gate outcomes only—no accuracy, no confusion matrix, no slice metrics) to `stakeholder` identities.
  - `get_acceptance_failure_details` requires `Role.GOVERNANCE`; stakeholders receive `AuthorizationError`.
  - In Databricks Unity Catalog (Phase 2), the acceptance dataset table grants `SELECT` strictly to governance and execution principals.
- **Rate limiting & residual risk:** `submit_manifest_and_plan` checks `acceptance_rate_limit` (`max_runs` per `(transformation_id, acceptance_dataset_version, window_hours)`) *before* inserting a manifest so rejected submissions leave no orphans. Residual risk from repeated pass/fail probing is mitigated by rotating acceptance dataset versions and auditing submission frequency.

## 4. Erasure & Privacy Guarantees

- **No raw input logging:** `audit_events`, `result_failures`, and MLflow evaluation tags store opaque `record_id` / `input_revision` / error codes only—never raw conversation text.
- **Erasure precedence ([ADR-0005](./adr/0005-snapshot-pinning-and-erasure.md)):** `erase_source_conversation` removes the source row, logs an opaque ID in `erased_records`, and deletes from `results` and `result_failures`. Both `write_results` (write-time guard) and post-attempt sweeps prevent in-flight runs reading pinned snapshots from recreating erased results.
