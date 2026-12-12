<p align="center">
  <img src="./docs/assets/hero-banner.jpg" alt="SemanticOps — Governed self-service semantics for AI data pipelines" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/janposlusny/SemanticOps/actions/workflows/ci.yml"><img src="https://github.com/janposlusny/SemanticOps/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/mypy-strict-10B981" alt="mypy strict" />
  <img src="https://img.shields.io/badge/code%20style-ruff-D7FF64" alt="Ruff" />
</p>

<p align="center">
  <strong>Let business stakeholders change what an AI transformation means, without a data engineer touching the pipeline.</strong>
</p>

<p align="center">
  <a href="#what-happens">What happens</a> ·
  <a href="#what-it-guarantees">Guarantees</a> ·
  <a href="#adding-it-to-an-existing-pipeline">Onboarding</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-its-built">Architecture</a> ·
  <a href="#status">Status</a>
</p>

---

A sentiment pipeline classifies customer conversations with an LLM. Someone in the business decides that complaints about other companies should count as neutral, not negative. Today that one-line change to a prompt costs an engineer days: edit code, redeploy, work out which history to recompute, run the backfill, and make sure dashboards never show a mix of old and new labels.

SemanticOps turns that into a governed self-service workflow:

```diff
 Classify customer conversation sentiment.
-Classify complaints about other companies as negative.
+Classify complaints about other companies as neutral.
 Classify sarcastic negative feedback as negative.
```

The stakeholder edits the prompt, evaluates it, and submits it. A different person approves it. SemanticOps reprocesses the full history within a budget and publishes the new results atomically. Pipeline code stays as it is.

## What happens

```mermaid
flowchart LR
    A["Draft<br/>edit prompt"] --> B["Evaluate<br/>exploration + validation"]
    B --> C["Submit<br/>frozen release + plan"]
    C --> D["Acceptance<br/>hidden dataset, gates"]
    D --> E{"Approve?<br/>different person"}
    E -- no --> X["Rejected"]
    E -- yes --> F["Materialise<br/>full history, budgeted"]
    F --> G["Validate<br/>coverage + quality"]
    G --> H["Publish<br/>generation n+1"]
    H -. rollback .-> I["Publish earlier release<br/>generation n+2"]
```

<p align="center">
  <img src="./docs/assets/demo-run.svg" alt="Animated terminal session of uv run semanticops demo" width="100%" />
</p>

<details>
<summary>View plain-text <code>uv run semanticops demo</code> output (20 synthetic Czech &amp; English conversations)</summary>

```text
[Step 2] Published generation 1 (release=bbb1607b2c13860d, records=20).
[Step 4] Submitted manifest 830ec9d6c943d898; acceptance gate_passed=True (acc=100.00%).
[Step 5a] Self-approval refused as expected: Self-approval forbidden by contract
[Step 5b] Reviewer bob@company.example approved release 830ec9d6c943d898
[Step 6] Materialisation attempt SUCCEEDED (snapshot=source_version:1, spend=$0.01461).
[Step 7] Published generation 2 (release=830ec9d6c943d898).
[Step 8] Published read model: 20 rows, 5 changed classifications:
  - conv_001 (cs): negative -> neutral
  - conv_002 (en): negative -> neutral
  ...
✓ All executable invariants verified after every step.
```

</details>

## What it guarantees

These are checked as executable invariants after every step of the demos and tests:

- **No mixed releases.** Downstream consumers only ever see results from a single published release.
- **No unapproved publication.** A rejected, withdrawn, failed or self-approved release can never become the published one.
- **Committed results never change.** Retries and crashes cannot overwrite a result; the first valid write wins.
- **Budgets hold across retries.** Cumulative spend for a reprocessing plan never exceeds what was approved, and standing production runs have per-run and daily caps.
- **Deleted records disappear immediately,** and an in-flight reprocessing run cannot bring erased data back.
- **Every result is traceable** to its input revision, release and execution run.
- **Stakeholders can't game the acceptance gate.** They see pass/fail per gate, never the hidden acceptance data.

## Adding it to an existing pipeline

The pipeline keeps its own classification function and orchestration. It hands SemanticOps a callback, and the library handles finding the published release, pending records, spend caps and idempotent writes:

```python
from semanticops.pipeline import run_production_batch

result = run_production_batch(
    dp_conn,
    transformation_id="customer_sentiment",
    classify_fn=classify_for_semanticops,  # wraps your existing classify()
)
```

Downstream consumers switch once to the generated view `v_customer_sentiment_current_results`. The measured diff for the example pipeline is in [docs/onboarding.md](./docs/onboarding.md).

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run prek install                # once per development checkout
uv run semanticops demo             # the happy path: edit -> evaluate -> approve -> reprocess -> publish
uv run semanticops demo --failures  # crashes, retries, mid-run deletions, budget exhaustion, rollback
uv run semanticops ui               # minimal Streamlit stakeholder and reviewer screens
uv run pytest                       # tests, including invariant checks
```

## How it's built

- **Control plane** (SQLite locally, Lakebase planned on Databricks): drafts, frozen releases, approvals, budgets, durable intents, audit log.
- **Data plane** (DuckDB locally, Delta Lake on Databricks): unmodified source tables, immutable results, append-only publication history, per-transformation read views.
- **Production pipelines touch only the data plane.** They need no connection to the control plane or MLflow, so they keep running if the app is down.
- **There are no distributed transactions.** Cross-store consistency comes from durable intents, conditional writes and reconciliation by `publication_id`.

The full reasoning is in [docs/architecture.md](./docs/architecture.md) and the [architecture decision records](./docs/adr/).

## Status

| Area | Status |
| --- | --- |
| Full local workflow, failure handling, rollback | Implemented and tested locally |
| Revision hash parity, Databricks SQL vs Python | Verified on Databricks Free Edition (8/8 checks under `UTC` and `Europe/Prague`, using shipping `databricks_revision_sql`) |
| Delta concurrency for publication and spend caps | Verified on Free Edition (25×4 publication rounds, 15×4 fresh-date spend-cap rounds, and `WriteSerializable` blind-`INSERT` control) |
| Real model (Llama 3.3 70B) with the same prompts | Initial 68-call single pass completed (same 5 of 20 conversations changed); 2-pass determinism repeat deferred due to Free Edition QPS rate limit (~7 RPM); human-in-the-loop usefulness test open |
| Lakebase, Databricks App, user authorisation, job idempotency | Not yet tested |

Local tests use a deterministic rule-based classifier and prove protocol logic, not Databricks isolation guarantees. See [docs/phase-2-verification-report.md](./docs/phase-2-verification-report.md) and the raw logs in [docs/evidence/](./docs/evidence/) for what has been verified on Databricks.

## Repository map

```text
contracts/          engineer-owned transformation contracts (YAML)
datasets/           synthetic Czech and English conversations and evaluation sets
src/semanticops/
  domain/           models, invariants, evaluation, revision hashing
  services/         governed workflow: submit, approve, materialise, publish, rollback
  pipeline/         the small library existing pipelines integrate with
  persistence/      SQLite control plane, DuckDB data plane
  sql/              named queries, schema and dialect-specific revision expressions
  inference/        deterministic local classifier
  ui/               Streamlit screens
examples/           an existing pipeline before and after onboarding
scripts/            Databricks verification scripts
docs/               architecture, ADRs, security, onboarding, assets, verification report & raw logs
```

## License

[Apache License 2.0](./LICENSE)
