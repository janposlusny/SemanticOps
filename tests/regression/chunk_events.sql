SELECT settlement_key, event_type, released_reserve_micros, confirmed_spend_micros, uncertain_spend_micros
FROM chunk_events
WHERE owner_id = ? AND (uncertain_spend_micros > 0 OR event_type = 'VERIFIED')
ORDER BY event_type;
