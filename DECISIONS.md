# Architecture decisions

Keep the IDs used in code. Add a dated decision and its reason before changing the architecture.
[Verification status](STATUS.md) distinguishes local behaviour from the deployment design.

## ADR-0001

**Publication** · 2026-12-12

The highest generation in data-plane `publication_history` is authoritative. Record one active intent
per transformation and expected generation, append conditionally, then confirm by `publication_id`.
A rollback appends another generation. Reconciliation handles either side of a crash without a
distributed transaction. For Delta, require a single publisher with write access, Serializable isolation,
deletion vectors disabled and a guarded MERGE. Blind inserts can defeat the generation check.

## ADR-0002

**Consumer view** · 2026-12-12

Join live, undeleted source rows to one published release by transformation, record ID and revision.
The first valid result wins. A row is READY with a result, FAILED after the retry limit, otherwise
PENDING. One failure counter per key prevents duplicate rows. Corrections can never display stale labels.

## ADR-0003

**Control plane** · 2026-12-12

Use SQLite locally and target Lakebase PostgreSQL for deployment. Short relational transactions,
conditional updates and unique indexes serialize approvals, claims and reservations. Keep inference
outside transactions. Production pipelines remain independent of control-plane availability.

## ADR-0004

**Authorship and lineage** · 2026-12-12

Freeze the draft, model configuration and processing versions in a content-addressed manifest.
Publish its full JSON so a run can resolve its inputs without a mutable registry alias. Track evaluations
in MLflow. Record the human actor separately from the service principal in the audit trail.

## ADR-0005

**Snapshots and erasure** · 2026-12-12

Pin the source version per attempt, finish the snapshot and then catch up live changes. Limit rollback
by policy and result retention. Erasure takes precedence over replay. Guard writes and sweep erased
records so a stale batch cannot recreate results. If a physical purge invalidates the pinned version,
start a fresh attempt and reuse valid results for unaffected rows.

## ADR-0006

**Local data plane** · 2026-12-12

Use DuckDB for views, results and publication history. Keeping it separate from SQLite exposes failures
between commits. A versioned history table simulates source snapshots for local tests.

## ADR-0007

**Pipeline integration** · 2026-12-12

Keep the pipeline's classifier and scheduler. The [pipeline library](src/semanticops/pipeline/__init__.py)
resolves the release, reserves spend before inference and writes idempotently. Round grants down and
charges up to integer microdollars. Record actual overruns and halt. To avoid concurrent overspend,
Delta reservations must check run and daily limits in one conditional MERGE under Serializable isolation
with deletion vectors disabled.

## ADR-0008

**Source revisions** · 2026-12-12

Leave source tables unchanged. Generate a view per transformation with the contract's deletion filter.
SHA-256 hashes `v1|` and the ordered fields encoded as `N;` for null or `V<byte length>:<value>;`
in UTF-8. This distinguishes nulls, empty strings and embedded delimiters. Use lowercase booleans,
decimal integers and UTC timestamps with six fractional digits. See [canonicalisation](src/semanticops/domain/hashing.py).

## ADR-0009

**Contract evolution** · 2026-12-12

Changing the source table, ID, input fields or deletion semantics needs a new transformation ID.
That keeps view definitions compatible across publication and rollback. Use the frozen manifest for
execution and the current policy for review. Check the dataset version and hash, evaluator and
baseline before applying current gates so stale evidence cannot authorise a release.

## ADR-0010

**Chunk events and intents** · 2026-12-12

Share one chunk loop and [append-only event schema](src/semanticops/sql/ledger.sql). Each store commits
its events with its own balance. Verification applies only the difference and preserves overrun history.
Use one SQLite intents table. Reclaim expired execution claims by generation, charge unresolved
acceptance reservations as uncertain and reconcile publication against history. Each kind recovers
according to what can safely be repeated.

## ADR-0011

**Manifest embeds its contract** · 2026-12-16

A manifest stores the whole frozen `TransformationContract` under `contract` instead of copying
about twenty contract fields beside its own. The model fields `contract_version`,
`pre_processing_version`, `post_processing_version`, `model_endpoint` and `model_revision`
duplicated the contract or `inference_config`. They are removed. The SQLite `manifests` columns
keep their values. Execution and production convergence read the published manifest directly, so
the separate `ResolvedRelease` projection is removed. `CostLimits.bound_guarantee` labelled the
cost bound but changed no estimate, reservation or overrun check, so it is removed too. Per
ADR-0009, the embedded contract governs execution, and review gates still read the current
registered contract. `release_id` keeps hashing the same explicit fields, and the transformation
ID is unchanged because source and deletion settings keep their values. `manifest_json` changes
shape in SQLite `manifests` and DuckDB `publication_history`, and older documents no longer parse.
As with the removed legacy migrations, recreate local stores. The Delta experiments used scratch
tables without `manifest_json` and dropped their schema, so no workspace store holds a manifest.
