# ADR-0010 — Chunk events and intent storage

Accepted for local SQLite and DuckDB.

## Decision

Use one append-only `chunk_events` schema and one settlement implementation.
Each store owns its partition. An attempt event must commit in SQLite with its
attempt balance. A production event must commit in DuckDB with its run balance.
A single physical table would require distributed commits or a control-plane
dependency for production, conflicting with ADR-0003 and ADR-0007.

A settlement records the initial usage. A verification appends the provider's
replacement total and applies only the difference to the balance. A key can have
only one event of each kind. An overrun remains recorded even if a later
verification lowers the bill. For existing mutable settlements only the last
known amounts are available during migration.

Use one SQLite intents table with a discriminator and kind-specific constraints.
Execution claims can be reassigned after expiry. Acceptance starts with an owner
and expiry charges outstanding reservations as uncertain. Publication is
reconciled against committed history, never retried merely because a timer fired.
The partial unique index on active publication generations remains mandatory.

Share the chunk loop while keeping reservation, ownership and finalisation in
the store that owns each balance. Production can shrink a chunk to one record.
Materialisation must exhaust the pinned snapshot before reading live changes.
