# Phase 2 Verification Report (Databricks Free Edition)

> **Authorisation:** Workspace runs and model inference calls authorised by Jan Poslušný on 2026-12-12.

This report records the empirical verification of Phase 0/1 Databricks assumptions executed against a Databricks Free Edition workspace using the scripts in [scripts/phase2_verify/](../scripts/phase2_verify/). Sanitized raw outputs with UTC timestamps and Databricks statement IDs are archived under [docs/evidence/](./evidence/).

---

## 1. Databricks SQL `v1` Hash Parity ([verify_sql_hash_parity.py](../scripts/phase2_verify/verify_sql_hash_parity.py))

- **Raw log:** [docs/evidence/01_sql_hash_parity.log](./evidence/01_sql_hash_parity.log) (`2026-12-12T01:20:44Z` – `01:21:17Z`).
- **Shipping generator verified:** Uses `semanticops.domain.hashing.databricks_revision_sql` directly on a Databricks Serverless SQL Warehouse (`2X-Small`), comparing `octet_length(...)` + `sha2(..., 256)` against Python's `compute_input_revision(...)` across both `UTC` and `Europe/Prague` session timezones:

| Test Vector | Session `UTC` | Session `Europe/Prague` | Statement IDs |
| --- | --- | --- | --- |
| `czech_diacritics` (`Příliš žluťoučký...`) + `INT` + `BOOL` + `TIMESTAMP` | Exact match (`bd9e076e...`) | Exact match (`bd9e076e...`) | `01f1f5ca-4d32-1204-af84-decd5aa24d16`, `01f1f5ca-4ed4-1fe9-b5a5-3565b93ba151` |
| `null_and_empty` (`NULL` string + `""` + `INT` + `BOOL` + `TIMESTAMP`) | Exact match (`decc4865...`) | Exact match (`decc4865...`) | *(same batch queries)* |
| `delimiters_quotes_newlines_emoji` (`:;`, quotes, `\n`, `\t`, `🚀🔥`, `NULL`s) | Exact match (`cb8aa3ac...`) | Exact match (`cb8aa3ac...`) | *(same batch queries)* |
| `TIMESTAMP_NTZ` (`2026-12-01 09:00:00`) | Exact match (`005c7513...`) | Exact match (`005c7513...`) | `01f1f5ca-52af-1801-9af6-40d1095e953e`, `01f1f5ca-53de-1683-b83d-0f2cd33085c7` |

**Databricks SQL timestamp canonicalisation:** Using `CASE WHEN typeof(col) = 'timestamp_ntz' THEN date_format(col, "yyyy-MM-dd'T'HH:mm:ss'Z'") ELSE date_format(convert_timezone('UTC', col), "yyyy-MM-dd'T'HH:mm:ss'Z'") END` makes Databricks SQL hashes session-timezone independent, matching DuckDB and Python byte-for-byte (`8/8` checks passed).

---

## 2. Delta Lake Concurrency Verification ([verify_delta_concurrency.py](../scripts/phase2_verify/verify_delta_concurrency.py))

- **Raw log:** [docs/evidence/02_delta_concurrency.log](./evidence/02_delta_concurrency.log) (`2026-12-12T01:21:23Z` – `01:24:21Z`).

Executed barrier-synchronised concurrent `MERGE` and blind-`INSERT` races via `ThreadPoolExecutor` against Unity Catalog Delta tables:

- **Experiment 2A (`publication_history`, `'delta.isolationLevel' = 'Serializable'`, `'delta.enableDeletionVectors' = 'false'`):**
  - `25` consecutive rounds × `4` concurrent `MERGE` writers (`100` attempts), with barrier timing confirming `25/25` rounds genuinely overlapped (`max(starts) < min(ends)`).
  - **Result:** Every round committed strictly `1` writer and rejected all `3` losing writers (`75/75` `DELTA_CONCURRENT_APPEND.WITHOUT_HINT`). Final table generations: `1..26` (`26` rows, zero duplicates, zero gaps).
- **Experiment 2A-bis (`MERGE` vs. concurrent blind `INSERT` on the `Serializable` table):**
  - `3` overlapping rounds racing a guarded `MERGE` against a plain `INSERT INTO ... VALUES (...)` targeting the same generation.
  - **Result:** On all `3/3` rounds, duplicates were avoided specifically because the governed `MERGE` conflicted (`DELTA_CONCURRENT_APPEND.WITHOUT_HINT`) while `BLIND_INS` committed (`27`, `28`, `29` rows/max_gen). Note two important boundaries: (a) in a `MERGE`-vs-blind-`INSERT` race, the out-of-band write is the one that lands; and (b) Databricks' conflict matrix lists `INSERT` vs. `INSERT` as non-conflicting even under `Serializable` (not yet executed in this run; a `2A-ter` probe has been added to `verify_delta_concurrency.py`). Consequently, granting Unity Catalog `MODIFY` on `publication_history` strictly to the publishing service principal is the primary defence against blind inserts ([ADR-0001](./adr/0001-publication-protocol.md), [security.md](./security.md)), with `Serializable` + DVs=`false` providing defence-in-depth for `MERGE`-vs-`INSERT` races.
- **Experiment 2B (Control: `'delta.isolationLevel' = 'WriteSerializable'`, `'delta.enableDeletionVectors' = 'true'`):**
  - **Part 1 (`5` rounds × `4` concurrent `MERGE` writers):** `5/5` overlapping rounds committed `1` `MERGE` and rejected `3` competitors (`DELTA_CONCURRENT_APPEND.WHOLE_TABLE_READ`) because the `MERGE` source subquery reads `MAX(generation)` across the whole table.
  - **Part 2 (`3` overlapping rounds of `MERGE` vs. blind `INSERT`):** On **all `3/3` rounds**, both `MERGE` and `BLIND_INS` committed, silently inserting duplicate generations (`[['7', 'pub_dmerge_1'], ['7', 'pub_dins_1'], ['8', 'pub_dmerge_2'], ['8', 'pub_dins_2'], ['9', 'pub_dmerge_3'], ['9', 'pub_dins_3']]`). Compared against `2A-bis`, this confirms `Serializable` + `enableDeletionVectors = false` prevents duplicates in `MERGE`-vs-`INSERT` races where `WriteSerializable` fails—alongside mandatory Unity Catalog `MODIFY` privilege isolation.
- **Experiment 2C (`production_runs` daily spend cap, `'delta.isolationLevel' = 'Serializable'`, `'delta.enableDeletionVectors' = 'false'`):**
  - `15` consecutive rounds × `4` concurrent writers using a **fresh `spend_date` per round** (`2026-12-01` .. `2026-12-15`), each attempting a `$0.010` conditional-`MERGE` reservation against a `$0.015` daily cap.
  - **Result:** `15/15` rounds genuinely overlapped; every round committed strictly `1` run and rejected all `3` competitors (`45/45` `DELTA_CONCURRENT_APPEND.WITHOUT_HINT`). All `15` dates recorded `COUNT(*) = 1` and `used = $0.010 <= $0.015`. The Phase 2 Delta adapter MUST use this single-statement conditional-`MERGE` pattern ([ADR-0007](./adr/0007-pipeline-integration-library.md)).

---

## 3. Real Foundation Model Experiment ([verify_real_model_experiment.py](../scripts/phase2_verify/verify_real_model_experiment.py))

An earlier single-pass run (pre-log archiving, authorised `2026-12-12`) against `databricks-meta-llama-3-3-70b-instruct` (`temperature=0.0`, `max_tokens=256`, `68` total calls across `datasets/acceptance.jsonl` and `datasets/source_conversations.jsonl`) observed:

- **Acceptance V1 (`14` rows):** `accuracy=71.43%`, `macro_f1=77.14%`, `structured_validity=100.00%`; `third_party_complaint=0.0`, all other 5 slices = `1.0`.
- **Acceptance V2 (`14` rows):** `accuracy=100.00%`, `macro_f1=100.00%`, `structured_validity=100.00%`; all 6 slices = `1.0`.
- **Source conversation reprocessing (`20` rows):** `invalid=0`; `5/20` conversations flipped `negative -> neutral` (`conv_001`–`conv_005`), matching the deterministic fake with zero unintended flips on sarcasm, sentiment shifts, mixed sentiment, or prompt injections.
- **Worst-case token bound check (`68` calls):** `violations=0`, `max_actual_to_bound_ratio=0.243` (approx. `4×` conservative margin).

**Deferred / open model verification items:**
- **2-pass `temperature=0.0` determinism repeat:** Deferred after hitting Databricks Free Edition's `REQUEST_LIMIT_EXCEEDED` QPS limit (~7 requests/minute) during the repeat run. `--min-interval 8.5` pacing has been added to [verify_real_model_experiment.py](../scripts/phase2_verify/verify_real_model_experiment.py) for future runs with a higher retry timeout (`180s`).
- **Synthetic dataset & human-in-the-loop caveat:** The 20 conversations and 14 acceptance rows are synthetic fixtures authored alongside the prompt rules. Evaluating whether a real non-technical stakeholder can iteratively steer prompts cleanly on unseen production conversations requires a human-in-the-loop trial before production rollout.

---

## 4. Remaining Untested Phase 2 Items

- **Lakebase Postgres (project-based) & Databricks Apps OBO/RBAC:** Not yet provisioned or tested; Free Edition supports 1 Lakebase project (scale-to-zero) and up to 3 Databricks Apps, with single-user auth (no SCIM/multi-user SSO—second identity requires a service principal or separate Free Edition account).
- **Lakeflow Jobs API 2.2 `idempotency_token` & `REORG TABLE ... APPLY (PURGE)` + `VACUUM RETAIN 0 HOURS`:** Not yet executed on Free Edition.
