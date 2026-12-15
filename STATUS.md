# Verification status

Last reviewed 2026-12-16. [Decisions](DECISIONS.md) describe the design. This page records the evidence.

## Verified locally

Run `scripts/check.sh` from the checkout. The latest local run passed 50 tests, strict mypy, the
import and size checks, Vulture, prek and both CLI demos. Local pytest with the CI profile covered
88.74% of the package including the Streamlit module. The suite does not drive the UI.

- The [lifecycle machine](tests/test_lifecycle.py) runs single-threaded actions against isolated
  SQLite and DuckDB stores. It checks [SQL invariants](src/semanticops/domain/invariants.py)
  after each step. An interrupted submission can resume after edits or another publication.
  Hypothesis checks that only a change of generation requires a new plan for the same draft.
- [Spend properties](tests/regression/test_confirmed_defects.py) compare the ledger with simulated
  provider receipts. A timeout on the fourth rollback call left three calls charged, one uncertain
  and publication unchanged. Separate thread races check approval, reservations and rate limits.
- Hypothesis varies prior publications, queued work, rate limits, chunk sizes and crash timing.
  One fixed history replays a crash in the second chunk, erasure on retry and a stale plan.
  Recovery preserves confirmed spend and charges only the abandoned reserve as uncertain.
- In isolated copies, focused tests detected all eight faults from the review of #20, injected
  individually. These covered two worker recovery failures, stakeholder disclosure, lost draft
  edits, null language, evidence reuse, reservation overruns and rate limits after publication.
- [Scenarios](tests/test_scenarios.py) cover the CLI and UI worker entry points, role checks,
  approval against changed governance, publication faults and fencing of a stale worker.
- The demos exercised review, materialisation, publication, retries, budget exhaustion and recovery
  after a data-plane commit. The classifier is deterministic, the conversations are synthetic,
  the actors are fixtures and DuckDB history simulates source versions.
- Local hash comparisons cover Python and DuckDB. Local tests cannot establish Delta concurrency,
  workspace access control or real model costs.

## Observed on Databricks Free Edition

Jan Poslušný authorised the workspace runs and model inference calls for these experiments
on 2026-12-12. The [verification scripts](scripts/phase2_verify/) are separate from the application and CI.

| Experiment | Observation | Boundary |
| --- | --- | --- |
| [SQL hash parity](docs/evidence/03_sql_hash_parity.log) | All 14 comparisons matched Python. Each SELECT returned the actual session zone, UTC or Europe/Prague. | Six synthetic records plus TIMESTAMP_NTZ per zone, including microseconds and the spring DST boundary. |
| [Delta publication](docs/evidence/02_delta_concurrency.log) | One of four guarded writers committed in each of 25 overlapping rounds with Serializable isolation and deletion vectors off. | A blind insert won all three races against a guarded writer. With WriteSerializable and deletion vectors on, both committed in all three control races. Restrict writes to the publisher. |
| [Delta daily cap](docs/evidence/02_delta_concurrency.log) | For each of 15 dates, one of four writers reserved $0.010 against a $0.015 cap. | This exercised a conditional MERGE in isolation. |

The [original eight checks](docs/evidence/01_sql_hash_parity.log) predate microsecond hashing.
Separate statement requests did not preserve the requested time zone on retest. The
[current check](scripts/phase2_verify/verify_sql_hash_parity.py) uses one SQL connection and
inline inputs without creating or dropping workspace objects.

**Model experiments** used Llama 3.3 70B Instruct and synthetic data. Neither has a retained raw log.

- The earlier [68-call experiment](https://github.com/janposlusny/SemanticOps/blob/b17a6801382387b30fef57db2dce8844d2528f42/docs/phase-2-verification-report.md)
  reported 10/14 then 14/14 correct acceptance labels and five of 20 source labels changing from
  negative to neutral. Rate limiting interrupted the determinism repeat.
- A separate four-row Streamlit AppTest used a temporary model adapter. Changing only the complaint
  rule from negative to neutral left both third-party complaints neutral. Giving the negative rule
  explicit precedence over mixed sentiment changed just those two labels to negative. The other
  two labels held. The fixture expects neutral, so agreement fell from 4/4 to 2/4. The shipped
  [contract](src/semanticops/demo/customer_sentiment.yaml) still selects the local classifier.

## Open questions

- Can a stakeholder predict the effect of a rule on unseen examples? The automated trial above
  cannot answer that. Have a person state the expected changes before editing and compare the
  actual changed and unchanged rows.
- Check two blind writers, physical erasure during a pinned read
  and the full adapter contracts on Delta. The experiments above cover individual SQL operations.
- Lakebase transactions, deployed App identity and role separation, Unity Catalog permissions,
  job idempotency, live cost bounds and repeatable model behaviour remain unverified.
