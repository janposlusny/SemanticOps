# ADR-0008: Source Table Model, Cross-Engine Revision Hashing, and Contract Deletion Mapping

- **Status:** Accepted (Phase 0 — ratified for Phase 1)
- **Date:** 2026-12-12

## Context

Earlier Phase 0 drafts assumed the published read model view (`current_results`) could read `source_records.input_revision`, `source_records.transformation_id`, and `source_records.deleted_at`. A real customer source table (e.g., `customer_conversations(conversation_id, language, text, updated_at, ...)`) has none of those SemanticOps-specific columns. Assuming SemanticOps owns a pre-annotated copy of the source table would contradict the minimal-diff onboarding objective unless a pipeline step maintains that mirror.

Additionally, if `input_revision` is computed in Python during pipeline writes (`compute_input_revision`) and also in SQL inside a view, the two implementations must produce **byte-identical** hashes—including on Czech UTF-8 diacritics (where Python's default `json.dumps(..., ensure_ascii=True)` escapes non-ASCII characters as `\uXXXX` while SQL JSON encoders typically emit raw UTF-8).

Finally, the Transformation Contract defines each source table's deletion semantics, so the view must map those contract rules rather than hard-coding `deleted_at IS NULL`.

## Decision

**Option A: Generate a per-transformation SQL view (`v_<transformation_id>_current_results`) directly over the real source table, using a deterministic length-prefixed UTF-8 canonical encoding for `input_revision` and contract-driven deletion predicates.**

### 1. Per-Transformation View Over the Real Source Table

Instead of requiring a `transformation_id` or `input_revision` column on the source table, SemanticOps generates one SQL view per contract:

- **Source table binding:** Reads `contract.source_table` directly using `contract.source_record_id` and `contract.input_fields`.
- **Transformation ID:** Bound as a literal constant (`'<transformation_id>' AS transformation_id`) inside the view.
- **Zero source schema migration:** Existing ingestion and upstream tables remain untouched.

### 2. Cross-Engine Canonical `input_revision` Specification (`v1`)

To avoid JSON dialect divergence (`ensure_ascii`, key ordering, whitespace, float formatting, timestamp formatting), `input_revision` MUST NOT rely on `json.dumps` vs. SQL `TO_JSON`. Instead, both Python and SQL compute SHA-256 over an unambiguous, **length-prefixed UTF-8 byte stream**:

1. **Prefix:** `"v1|"`
2. **Ordered fields:** Iterate over `contract.input_fields` in the exact order declared in the contract YAML (no dictionary key sorting ambiguity).
3. **Per-field canonical stringification (`canon_str`):**
   - `string`: raw UTF-8 string (no Unicode escaping, no trimming)
   - `int`: base-10 ASCII string (e.g., `CAST(col AS VARCHAR)` / `CAST(col AS STRING)`)
   - `bool`: explicit lowercase `'true'` or `'false'` (`CASE WHEN col THEN 'true' ELSE 'false' END`)
   - `timestamp`: UTC ISO-8601 **microsecond precision** `'YYYY-MM-DDTHH:MM:SS.ffffffZ'` (6 fractional digits):
     - **Python:** `dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")` after converting aware datetimes to UTC and treating naive datetimes as UTC.
     - **DuckDB SQL:** `CASE WHEN typeof(col) = 'TIMESTAMP WITH TIME ZONE' THEN strftime(timezone('UTC', col), '%Y-%m-%dT%H:%M:%S.%fZ') ELSE strftime(col, '%Y-%m-%dT%H:%M:%S.%fZ') END`
     - **Databricks SQL *(pending Phase 2 re-verification for `.SSSSSS`; seconds precision verified earlier)*:** `CASE WHEN typeof(col) = 'timestamp_ntz' THEN date_format(col, "yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'") ELSE date_format(convert_timezone('UTC', col), "yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'") END`
   - *(Why `v1|` was retained over bumping to `v2|`: verified before this fix that no existing transformation contract or published result uses `timestamp` input fields—`customer_sentiment` has `language` and `text` strings only—so non-timestamp hashes stay byte-identical without invalidating materialized results. For future protocol changes affecting live data, prefer deterministic re-keying of existing results when historical inputs/mappings establish semantic equivalence, rather than triggering paid re-inference; if equivalence cannot be established, document the limitation explicitly.)*
4. **Length-prefixed framing (prevents delimiter collisions):**
   - If field is `NULL`: `"N;"`
   - If field is non-null:
     - **Python:** `f"V{len(canon_str.encode('utf-8'))}:{canon_str};"`
     - **DuckDB SQL:** `'V' || strlen(canon_str) || ':' || canon_str || ';'` — **Note:** DuckDB defines `octet_length` only for `BLOB`/`BIT` (throwing a binder error on `VARCHAR`), whereas `strlen(VARCHAR)` returns the exact UTF-8 byte length.
     - **Databricks SQL *(verified on Free Edition)*:** `concat('V', octet_length(canon_str), ':', canon_str, ';')` — verified byte-identical to Python across Czech diacritics, `NULL`s, delimiters, emoji, `TIMESTAMP`, and `TIMESTAMP_NTZ` under both `UTC` and `Europe/Prague`.
5. **Hash digest:** Lowercase 64-character hex SHA-256:
   - **Python:** `hashlib.sha256(payload.encode("utf-8")).hexdigest()`
   - **DuckDB SQL:** `sha256(payload)`
   - **Databricks SQL *(verified on Free Edition)*:** `sha2(payload, 256)` — generated by shipping function `semanticops.domain.hashing.databricks_revision_sql` and tested in [verify_sql_hash_parity.py](../../scripts/phase2_verify/verify_sql_hash_parity.py).

**Single-place SQL computation note:** Production pipelines can read `PENDING` rows together with their SQL-computed `input_revision` directly from the generated view (and materialisation can reuse the exact same SQL expression over the pinned snapshot), making Python's `compute_input_revision` both an in-memory helper for standalone callers and the cross-engine parity oracle.

### 3. Contract-Driven Deletion Mapping

`TransformationContract.deletion_semantics` explicitly declares how deletions appear in the source table, and the view generator emits the corresponding `WHERE` clause (strictly validated from contract enum/fields—never raw stakeholder SQL):

| Contract `deletion_semantics.mode` | View Behaviour |
| --- | --- |
| `hard_delete` *(default for real tables without tombstones)* | No tombstone filter; rows physically deleted from the source table vanish immediately from the view. |
| `soft_delete` *(requires `column` and `active_when`: `is_null` or `is_false`)* | Emits `WHERE src.<column> IS NULL` or `WHERE COALESCE(src.<column>, FALSE) = FALSE`. Soft-deleted rows vanish immediately. |
| `cdc_tombstone` *(future extension: `op_column`, `delete_values`, `order_column`)* | Windowed `QUALIFY ROW_NUMBER()` per `source_record_id` keeping only latest rows where `op NOT IN delete_values`. |

## Alternatives Considered

1. **Option B — SemanticOps-owned `source_revisions` mirror table refreshed by the pipeline:**
   - *Pros:* No SQL hash expression in the view; `input_revision` computed once in Python.
   - *Cons:* Adds an extra pipeline sync step; breaks "deletions vanish immediately" because deletions only disappear when the pipeline refreshes `source_revisions`; introduces drift between the source table and `source_revisions`. Rejected as the primary model.
2. **Canonical JSON in both Python and SQL (`json.dumps(..., ensure_ascii=False)` vs. SQL `TO_JSON`):**
   - *Cons:* Fragile across SQL engines (key spacing, escaping of quotes/control characters/slashes, Unicode normalization). Length-prefixed byte framing eliminates JSON syntax edge cases altogether.

## Consequences & Risks

- **Positive:** Zero changes required to existing source tables; onboarding remains localized to the pipeline script + one-time consumer cutover to the generated view; deletions vanish immediately per contract semantics; immune to Czech diacritics / quote / delimiter escaping bugs.
- **Performance trade-off:** Computing `sha256` inside the view adds per-row CPU cost when reading `current_results` on very large tables. A future Phase 2+ optimization could persist a Delta `GENERATED ALWAYS AS (...)` column using the exact same `v1` SQL expression, **at the explicit trade-off of modifying the source table's schema** (departing from zero-source-schema-change for those high-volume tables only if benchmarking requires it).
- **Operational requirement:** View DDL is invariant per `transformation_id` because changing `source_table`, `source_record_id`, `input_fields`, or `deletion_semantics` requires a new `transformation_id` ([ADR-0009](./0009-contract-evolution-and-governance-binding.md)).
- **Session-timezone independence:** DuckDB `timestamp` canonicalisation uses `CASE WHEN typeof(col) = 'TIMESTAMP WITH TIME ZONE' THEN strftime(timezone('UTC', col), '%Y-%m-%dT%H:%M:%S.%fZ') ELSE strftime(col, '%Y-%m-%dT%H:%M:%S.%fZ') END`, producing identical microsecond-precise hashes regardless of the reader connection's `TimeZone` setting.

## Verification Plan

- **Phase 1 & Checkpoint B (Local — Verified):** Dedicated **Python vs. DuckDB SQL cross-engine parity test** (`tests/unit/test_revision_parity.py`) running both implementations over identical inputs containing Czech diacritics (`Příliš žluťoučký kůň úpěl ďábelské ódy`), `NULL`s, empty strings, colons/semicolons (`:;`), newlines, quotes, emojis, prompt-injection text, fractional-second and whole-second timestamps, timezone normalization (`UTC`, `Europe/Prague`, `America/Los_Angeles`), naive timestamps, and daylight-saving transitions—asserting byte-identical 64-char SHA-256 outputs plus invariant `v1|` hashes on existing non-timestamp contracts. Plus tests for both `hard_delete` and `soft_delete` contract modes.
- **Phase 2 (Databricks Workspace):** Earlier Free Edition run of [verify_sql_hash_parity.py](../../scripts/phase2_verify/verify_sql_hash_parity.py) confirmed `8/8` parity at seconds precision under `UTC` and `Europe/Prague` ([phase-2-verification-report.md](../phase-2-verification-report.md)); re-running against Databricks SQL is pending after the Checkpoint B upgrade to microsecond `.SSSSSS` formatting.
