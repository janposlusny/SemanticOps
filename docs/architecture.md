# Where the guarantees live

The [decisions](../DECISIONS.md) explain the design. These numbers match failures from
[`assert_invariants`](../src/semanticops/domain/invariants.py). It asks each store for a
counterexample and passes only IDs and metadata between them.

| Invariant | What to inspect |
| --- | --- |
| 1, 2 | The generated view joins the current generation to live, undeleted source revisions. A correction starts pending until its own result arrives. |
| 3 | Publication history advances one generation at a time, including on rollback. A publication ID cannot appear twice. |
| 4, 6, 7 | Publication must match approval, the expected previous generation and the separation of reviewer and submitter. |
| 5 | Each transformation, record ID, revision and release has at most one valid result. Retry tests also compare the stored value before and after replay. |
| 8 | Reservations, recorded and uncertain spend share the plan or daily budget. An overrun must halt subsequent work. |
| 9 | A visible result must trace back to its input revision, release and execution attempt or production run. |
| 10 | [Service checks](security.md) restrict acceptance data by actor. This depends on who asks, so tests exercise the service directly. |

The [control-plane queries](../src/semanticops/sql/sqlite/queries.sql) check authorisation and
plan spend. The [data-plane queries](../src/semanticops/sql/duckdb/queries.sql) check history,
results, the view and production spend. The [state machine](../tests/test_lifecycle.py) exercises
these rules after generated sequences of actions.
