-- name: scalar
SELECT CAST({col} AS VARCHAR);

-- name: bool
SELECT CASE WHEN {col} THEN 'true' ELSE 'false' END;

-- name: timestamp
SELECT CASE WHEN typeof({col}) = 'TIMESTAMP WITH TIME ZONE'
    THEN strftime(timezone('UTC', {col}), '%Y-%m-%dT%H:%M:%S.%fZ')
    ELSE strftime({col}, '%Y-%m-%dT%H:%M:%S.%fZ') END;

-- name: field
SELECT CASE WHEN {col} IS NULL THEN 'N;'
    ELSE 'V' || strlen({expr}) || ':' || ({expr}) || ';' END;

-- name: digest
SELECT sha256({segments});
