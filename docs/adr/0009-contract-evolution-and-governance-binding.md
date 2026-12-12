# ADR-0009: Contract Evolution, Source-Binding Immutability, and Governance Binding

- **Status:** Accepted (Phase 0/1 tightening)
- **Date:** 2026-12-12

## Context

Review of Phase 1 surfaced two subtle contract-versioning questions:

1. **View regeneration vs. Delta publication atomicity:** On Databricks, replacing a Unity Catalog SQL view is not transactional with a Delta `MERGE` into `publication_history`. If a release changed `input_fields` or `deletion_semantics`, crashing between the Delta commit and `CREATE OR REPLACE VIEW` (or reading during that window) could temporarily pair the new `release_id` with the old view's `input_revision` expression.
2. **Frozen vs. live contract fields:** Materialisation, view generation, production execution, and rollback strictly use the frozen fields embedded in `TransformationManifest` (never `get_latest_contract`). By contrast, submission and review operations (`submit_manifest_and_plan`, `run_acceptance_evaluation`, `approve_manifest`, `reject_manifest`) read `evaluation_thresholds`, `approval_policy`, and `acceptance_rate_limit` from the latest registered contract.

## Decision

1. **Source binding is immutable per `transformation_id`:**
   - `source_table`, `source_record_id`, `input_fields`, and `deletion_semantics` MUST NOT change across contract versions for the same `transformation_id`.
   - `register_contract` enforces this invariant and raises `ValidationPolicyError` if any of those four fields differ from an earlier contract version—changing them requires registering a new `transformation_id`.
   - Because the view's `input_revision` expression and deletion filter are invariant for a given `transformation_id`, a view regeneration lag cannot break revision matching across releases. (`reconcile_publication_intent` and `publish_attempt` still ensure the view DDL is current idempotently.)
2. **Governance thresholds & approval policy use the latest active contract at submission/review time:**
   - Execution, materialisation, coverage, retention, rollback, and production spend rules are frozen in `TransformationManifest` at submission so an already-approved or published release never changes behaviour mid-flight.
   - Submission/approval governance rules (`evaluation_thresholds`, `approval_policy`, `acceptance_rate_limit`) intentionally read the latest active contract so engineers can tighten quality gates, forbid self-approval, or adjust acceptance rate limits immediately for pending reviews without forcing stakeholders to recreate drafts.

## Alternatives Considered

1. **Allow `input_fields` evolution within the same `transformation_id`:** Rejected. Forces non-atomic DDL-vs-Delta coordination on Databricks and invalidates historical rollback comparability when fields disappear or change types.
2. **Freeze `evaluation_thresholds` inside `Draft`:** Rejected. Would allow old open drafts to bypass newly tightened critical regression gates.

## Consequences & Risks

- **Positive:** Eliminates view-vs-publication race conditions on Databricks; keeps rollback results compatible across generations of the same `transformation_id`; keeps governance gates immediately enforceable.
- **Trade-off:** Adding a new input column to an existing transformation creates a new `transformation_id` (clean cutover, preserving historical audit clarity).
