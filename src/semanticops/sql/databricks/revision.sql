-- name: scalar
SELECT CAST({col} AS STRING);

-- name: bool
SELECT CASE WHEN {col} THEN 'true' ELSE 'false' END;

-- name: timestamp
SELECT CASE WHEN typeof({col}) = 'timestamp_ntz'
    THEN date_format({col}, "yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'")
    ELSE date_format(convert_timezone('UTC', {col}), "yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'") END;

-- name: field
SELECT CASE WHEN {col} IS NULL THEN 'N;'
    ELSE concat('V', octet_length({expr}), ':', {expr}, ';') END;

-- name: digest
SELECT sha2(concat({segments}), 256);
