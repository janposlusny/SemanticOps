# ADR-0004: Prompt Registration, MLflow Scope, and Human Authorship Attribution

- **Status:** Accepted (Phase 0 — simplified per architectural review)
- **Date:** 2026-12-12

## Context

Earlier Phase 0 considerations evaluated using the Unity Catalog **MLflow Prompt Registry (Beta)** to store and alias prompt versions alongside `TransformationManifest`. However, UC Prompt Registry is currently Beta, requires granting `CREATE FUNCTION`, `EXECUTE`, and `MANAGE` privileges on a UC schema, has Beta search/deletion constraints, and duplicates information already frozen authoritatively in `TransformationManifest` (and embedded in `publication_history` at publish time per [ADR-0007](./0007-pipeline-integration-library.md)). Meanwhile, MLflow Prompt Registry aliases (`production`) are never read by pipelines anyway.

Phase 0 must decide which identity registers prompt versions (if any) and how human authorship is recorded across the system.

## Decision

**Drop the MLflow Prompt Registry dependency from Phase 1 (and as a required dependency in Phase 2). Keep MLflow strictly for evaluation run logging and evaluation dataset lineage, while recording authoritative prompt versions and human authorship in the control plane and frozen manifest.**

1. **Authoritative prompt & authorship storage:**
   - Stakeholders iterate on mutable **drafts** inside the SemanticOps control plane.
   - Freezing and submitting a draft creates an immutable, content-addressed `TransformationManifest` containing the exact prompt text, inference config, contract version, and pre/post-processing versions, and records `submitted_by` (human identity) in the manifest and control-plane `audit_events`.
   - When published, the full `manifest_json` is committed into `publication_history` ([ADR-0001](./0001-publication-protocol.md), [ADR-0007](./0007-pipeline-integration-library.md)), giving pipelines a single self-contained data-plane source of truth.
2. **MLflow scope:**
   - **Phase 1 & Phase 2:** Use MLflow Tracking (`mlflow.start_run`, `log_metrics`, `log_params`) for evaluation run logging and (in Phase 2) `mlflow.genai.datasets` for Unity Catalog evaluation dataset lineage.
   - **Optional future discoverability mirror:** If a Phase 2+ deployment explicitly wants prompts browsable in the UC Prompt Registry UI, only the Databricks App's **service principal** should hold `CREATE FUNCTION`, `EXECUTE`, and `MANAGE` on a dedicated `<catalog>.semanticops_prompts` schema and write best-effort mirrors tagged with `semanticops.author_email` and `semanticops.manifest_hash`. Stakeholders never receive UC DDL privileges on prompts.
3. **Human identity extraction & RBAC:**
   - Deployed: extracted from Databricks Apps reverse-proxy headers (`X-Forwarded-User`, `X-Forwarded-Email`, `X-Forwarded-Preferred-Username`) and resolved to workspace groups inside domain services.
   - Local (Phase 1): supplied by an explicit `ActorContext` fixture representing separate `stakeholder`, `reviewer`, `operator`, `governance`, and `execution` identities.
   - Every control-plane audit event records both `actor_user_id` / `actor_email` (the originating human) and `acting_principal` (the service principal when applicable).

## Rationale

- **Removes unnecessary Beta surface & privilege footprint:** Because pipelines read `manifest_json` from `publication_history` and authorship/approvals live in the control plane, MLflow Prompt Registry added Beta risk and UC schema `MANAGE` permissions without enforcing any invariant.
- **Simplifies Phase 1 and Phase 2:** Eliminates UC prompt schema provisioning, Beta `search_prompts` workarounds, and two-way prompt/alias drift reconciliation.
- **Preserves MLflow where it genuinely helps:** Experiment tracking and evaluation dataset lineage remain native in MLflow.

## Alternatives Considered

1. **App SP registers prompts in UC MLflow Prompt Registry on every submission (initial draft of ADR-0004):** Rejected after review. Adds a Beta dependency (`CREATE FUNCTION` / `EXECUTE` / `MANAGE` on UC schema) for a mirror that neither pipelines nor governance gates read.
2. **User OBO (`X-Forwarded-Access-Token`) registers prompts directly in UC:** Rejected. Grants stakeholders direct UC prompt mutation privileges, allowing out-of-band bypass of SemanticOps approvals.

## Consequences & Risks

- **Positive:** Simpler stack, zero Beta prompt-registry caveats in Phase 1/2, zero risk of MLflow alias drift, and complete human authorship attribution in control-plane audit logs and published manifests.
- **Risk:** Prompts are not automatically listed under the UC Prompt Registry UI tab unless the optional best-effort mirror is enabled later. Acceptable because SemanticOps UI + `publication_history` provide full prompt diffing and history.

## Verification Plan

- **Phase 1:** Unit/integration tests verify that every draft, manifest submission, authorisation, publication, and audit event records the originating human identity, and that MLflow logs evaluation runs/metrics cleanly without being authoritative for execution.
- **Phase 2 (Databricks Workspace — untested assumption):** Verify Databricks Apps SSO header extraction (`X-Forwarded-User`, `X-Forwarded-Email`) and workspace group resolution for RBAC role mapping.
