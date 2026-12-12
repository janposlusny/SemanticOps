-- name: create_ledger
CREATE TABLE IF NOT EXISTS chunk_events (
    owner_id TEXT NOT NULL {reference},
    settlement_key TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('SETTLED', 'VERIFIED')),
    released_reserve_micros BIGINT NOT NULL CHECK (released_reserve_micros >= 0),
    confirmed_spend_micros BIGINT NOT NULL CHECK (confirmed_spend_micros >= 0),
    uncertain_spend_micros BIGINT NOT NULL CHECK (uncertain_spend_micros >= 0),
    cost_bound_violated BOOLEAN NOT NULL,
    settled_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, settlement_key, event_type)
);

-- name: sqlite_legacy
SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?;

-- name: duckdb_legacy
SELECT table_name FROM information_schema.tables WHERE table_name = ?;

-- name: copy_legacy
INSERT INTO chunk_events
SELECT {owner}, settlement_key, CASE WHEN reconciled THEN 'VERIFIED' ELSE 'SETTLED' END,
       released_reserve_micros, confirmed_spend_micros, uncertain_spend_micros,
       cost_bound_violated, settled_at FROM {legacy};

-- name: drop_legacy
DROP TABLE {legacy};

-- name: prior_event
SELECT event_type, released_reserve_micros, confirmed_spend_micros,
       uncertain_spend_micros, cost_bound_violated
FROM chunk_events WHERE owner_id = ? AND settlement_key = ?
ORDER BY event_type = 'VERIFIED' DESC LIMIT 1;

-- name: append_event
INSERT INTO chunk_events VALUES (?, ?, ?, ?, ?, ?, ?, ?);

-- name: update_balance
UPDATE {table}
SET reserved_budget_micros = CASE WHEN reserved_budget_micros > ?
        THEN reserved_budget_micros - ? ELSE 0 END,
    confirmed_spend_micros = confirmed_spend_micros + ?,
    uncertain_spend_micros = uncertain_spend_micros + ?,
    cost_bound_violated = cost_bound_violated OR ?,
    cost_bound_violated_at = COALESCE(?, cost_bound_violated_at)
WHERE {pk} = ? RETURNING {pk};
