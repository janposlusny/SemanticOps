# Onboarding an existing pipeline

Keep the source schema, classifier and scheduler. The [generated view](../DECISIONS.md#adr-0008)
identifies pending rows. The [pipeline library](../DECISIONS.md#adr-0007) reserves spend before
each chunk. Production needs only the data plane.

## Pipeline changes

Compare the [original](../examples/onboarding/before_pipeline.py) and
[integrated](../examples/onboarding/after_pipeline.py) examples. The integration removes the
hardcoded prompt, full source scan and output overwrite. Pass the existing classifier through
a callback to `run_production_batch`. The library resolves one published release and writes
results for pending revisions.

```bash
git diff --no-index examples/onboarding/before_pipeline.py examples/onboarding/after_pipeline.py
```

## Switch downstream readers once

Replace reads of `legacy_sentiment_outputs` with the generated view. For example, a consumer that only needs completed results can filter on READY.

```sql
SELECT
    input_record_id AS conversation_id,
    generation,
    release_id,
    result_status,
    json_extract_string(result_json, '$.sentiment') AS sentiment,
    json_extract_string(result_json, '$.explanation') AS explanation
FROM v_customer_sentiment_current_results
WHERE result_status = 'READY';
```

Readers that need to account for every live row should also handle PENDING and FAILED.
