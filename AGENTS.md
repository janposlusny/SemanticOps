# AGENTS.md — Repository Engineering Instructions

## Principles & Guardrails
- Keep UI (`src/semanticops/ui/`), domain services (`src/semanticops/services/`), domain logic (`src/semanticops/domain/`), pipeline library (`src/semanticops/pipeline/`), and explicit persistence functions (`src/semanticops/persistence/`) strictly separated without DI frameworks or generic ORM/repository abstractions.
- Never add SemanticOps-specific columns (`input_revision`, `transformation_id`, `deleted_at`) to source tables; compute `v1` length-prefixed UTF-8 SHA-256 hashes and apply contract `deletion_semantics` in generated per-transformation views ([docs/adr/0008-source-table-model-and-revision-hashing.md](./docs/adr/0008-source-table-model-and-revision-hashing.md)).
- Source binding (`source_table`, `source_record_id`, `input_fields`, `deletion_semantics`) is immutable per `transformation_id`; changing it requires a new `transformation_id` ([docs/adr/0009-contract-evolution-and-governance-binding.md](./docs/adr/0009-contract-evolution-and-governance-binding.md)).
- Always use `Manifest` frozen fields (not `get_latest_contract`) for materialisation, view regeneration, and production convergence.
- Never log raw conversation text in `audit_events`, `result_failures`, or MLflow tags.
- Never bypass server-side `ActorContext` checks, self-approval guards, or stakeholder acceptance isolation.
- Do not introduce Databricks workspace credentials, paid inference calls, or deployment code without explicit approval.
- Record any departure from agreed architecture in a new ADR under `docs/adr/` before implementing it.

## Verification Commands

Git hooks (ruff, file hygiene, gitleaks secret scan) run on every commit via prek. Install them once per clone with `uv run prek install`. Never bypass them with `--no-verify`.

Run after every meaningful change:

```bash
uv run prek run --all-files
uv run mypy src tests examples
uv run pytest -v
uv run semanticops demo
uv run semanticops demo --failures
```

## Reporting Discipline

Report verified local checks, simulated components, and untested Databricks workspace assumptions separately. Never report local DuckDB/SQLite tests as verification of Databricks Delta or Lakebase production behaviour.
