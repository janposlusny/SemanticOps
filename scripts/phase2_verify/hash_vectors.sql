WITH src AS (
    SELECT id, language, text, retries, vip, CAST(created_at AS TIMESTAMP) AS created_at,
           TIMESTAMP_NTZ '2026-12-01 09:00:00.042000' AS ts
    FROM inline(from_json(
        ?, 'ARRAY<STRUCT<id:STRING,language:STRING,text:STRING,retries:INT,vip:BOOLEAN,created_at:STRING>>'
    ))
)
SELECT current_timezone(), src.id, {revision}, {ntz_revision}
FROM src ORDER BY src.id;
