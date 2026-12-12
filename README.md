# SemanticOps

Governed self-service workflow for changing the semantics (prompts and bounded inference configuration) of AI-powered data transformations, evaluating changes, obtaining separation-of-duties approval, reprocessing history within cumulative budgets, and publishing consistent single-release results—without editing pipeline code.

## Architecture Summary

SemanticOps cleanly separates **workflow control plane** (SQLite locally; Lakebase PostgreSQL deployed) from the **data plane** (DuckDB locally; Delta Lake in Unity Catalog deployed):

- **Control plane:** Contracts, drafts, evaluation runs, frozen content-addressed manifests, hidden acceptance evidence, execution plans, authorisations, chunked execution attempts, durable intents, and audit events.
- **Data plane:** Unmodified source tables (`customer_conversations`), immutable per-release `results` (first valid write wins), single-row `result_failures`, authoritative append-only `publication_history` (embedding frozen `manifest_json`), data-plane `production_runs`, and contract-generated per-transformation read-model views (`v_<transformation_id>_current_results`).
- **Production pipelines** touch only the data plane (`semanticops.pipeline`), requiring zero runtime connectivity to the control plane or MLflow.

See [docs/architecture.md](./docs/architecture.md), [docs/capability-matrix.md](./docs/capability-matrix.md), [docs/security.md](./docs/security.md), [docs/onboarding.md](./docs/onboarding.md), and [docs/adr/](./docs/adr/).

## Quick Start (Local Phase 1 Slice)

Requires Python 3.12 (`uv` recommended).

```bash
uv sync

# Milestone A: edit -> evaluate -> approve -> reprocess -> publish
uv run semanticops demo

# Milestone B: crashes, publication_id reconciliation, mid-run mutations/erasure,
# budget exhaustion + extension, production convergence, and rollback
uv run semanticops demo --failures

# Minimal Streamlit stakeholder & reviewer UI
uv run semanticops ui

# Verification suite
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests examples
uv run pytest -v
```

## Onboarding an Existing Pipeline

See [docs/onboarding.md](./docs/onboarding.md) for the exact before/after diff ([examples/onboarding/before_pipeline.py](./examples/onboarding/before_pipeline.py) vs. [examples/onboarding/after_pipeline.py](./examples/onboarding/after_pipeline.py)) and the one-time downstream consumer cutover to `v_customer_sentiment_current_results`.

## Scope Note (Local Verification vs. Databricks)

Local tests run against SQLite, DuckDB, a deterministic rule-based classifier (`local-rule-classifier-v1`), and an explicit local identity fixture (`local_identities()`). They validate protocol logic, state-machine guards, idempotency, and crash reconciliation, and **do not** establish Databricks Delta `Serializable` conflict guarantees, Lakebase OAuth/scale-to-zero behaviour, or Unity Catalog permissions. Those remain explicit Phase 2 workspace verification items.

## License

Licensed under the [Apache License 2.0](./LICENSE).
