"""Canonical v1 input revision hashing (Python oracle + DuckDB SQL expression)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from semanticops.domain.models import (
    DeletionSemantics,
    FieldSpec,
    InferenceConfig,
    TransformationContract,
    TransformationManifest,
)
from semanticops.domain.money import micros_to_usd, usd_to_micros_ceil


def estimate_worst_case_record_cost_usd(
    payload: Mapping[str, Any],
    prompt_text: str,
    inference_config: InferenceConfig,
    max_cost_per_token_usd: float,
    *,
    per_request_overhead_tokens: int = 16,
    bound_safety_multiplier: float = 1.0,
) -> float:
    """Compute conservative per-record cost estimate in ceiling micro-USD.

    Combines UTF-8 byte count (assuming >= 1 byte per BPE token), per-request chat/JSON
    framing overhead, configured max_tokens, and optional safety multiplier. This is a
    conservative estimate rather than a universal mathematical upper bound across
    arbitrary provider tokenisers or billing schemes; runtime overruns record actual
    expenditure and halt further inference.
    """
    payload_bytes = sum(len(str(v).encode("utf-8")) for v in payload.values() if v is not None)
    prompt_bytes = len(prompt_text.encode("utf-8"))
    base_tokens = max(20, prompt_bytes + payload_bytes) + per_request_overhead_tokens
    worst_case_tokens = Decimal(base_tokens + inference_config.max_tokens)
    raw_usd = (
        worst_case_tokens
        * Decimal(str(max_cost_per_token_usd))
        * Decimal(str(bound_safety_multiplier))
    )
    return micros_to_usd(usd_to_micros_ceil(raw_usd))


def _canonical_value_str(value: Any, field_type: str) -> str:
    if field_type == "string":
        return str(value)
    if field_type == "int":
        if isinstance(value, bool):
            raise TypeError("Expected int, got bool")
        return str(int(value))
    if field_type == "bool":
        if isinstance(value, bool):
            return "true" if value else "false"
        raise TypeError(f"Expected bool, got {type(value).__name__}")
    if field_type == "timestamp":
        if isinstance(value, datetime):
            dt = value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
            return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        return str(value)
    raise ValueError(f"Unsupported field type: {field_type}")


def compute_input_revision(record: Mapping[str, Any], input_fields: Sequence[FieldSpec]) -> str:
    """Compute canonical v1 length-prefixed UTF-8 SHA-256 input revision (ADR-0008)."""
    parts: list[str] = ["v1|"]
    for spec in input_fields:
        value = record.get(spec.name)
        if value is None:
            parts.append("N;")
        else:
            canon = _canonical_value_str(value, spec.type)
            byte_len = len(canon.encode("utf-8"))
            parts.append(f"V{byte_len}:{canon};")
    payload = "".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def duckdb_revision_sql(input_fields: Sequence[FieldSpec], table_alias: str = "src") -> str:
    """Generate DuckDB SQL expression matching compute_input_revision byte-for-byte.

    Uses DuckDB's strlen(VARCHAR) which returns UTF-8 byte length (ADR-0008).
    """
    segments: list[str] = ["'v1|'"]
    for spec in input_fields:
        col = f"{table_alias}.{spec.name}"
        if spec.type == "string":
            expr = f"CAST({col} AS VARCHAR)"
        elif spec.type == "int":
            expr = f"CAST({col} AS VARCHAR)"
        elif spec.type == "bool":
            expr = f"CASE WHEN {col} THEN 'true' ELSE 'false' END"
        elif spec.type == "timestamp":
            expr = (
                f"CASE WHEN typeof({col}) = 'TIMESTAMP WITH TIME ZONE' "
                f"THEN strftime(timezone('UTC', {col}), '%Y-%m-%dT%H:%M:%S.%fZ') "
                f"ELSE strftime({col}, '%Y-%m-%dT%H:%M:%S.%fZ') END"
            )
        else:
            raise ValueError(f"Unsupported field type: {spec.type}")

        segments.append(
            f"CASE WHEN {col} IS NULL THEN 'N;' "
            f"ELSE 'V' || strlen({expr}) || ':' || ({expr}) || ';' END"
        )
    concat_expr = " || ".join(segments)
    return f"sha256({concat_expr})"


def databricks_revision_sql(input_fields: Sequence[FieldSpec], table_alias: str = "src") -> str:
    """Generate Databricks SQL expression matching compute_input_revision byte-for-byte.

    Uses Databricks SQL octet_length(STRING) (UTF-8 byte length) and sha2(..., 256).
    """
    segments: list[str] = ["'v1|'"]
    for spec in input_fields:
        col = f"{table_alias}.{spec.name}"
        if spec.type == "string":
            expr = f"CAST({col} AS STRING)"
        elif spec.type == "int":
            expr = f"CAST({col} AS STRING)"
        elif spec.type == "bool":
            expr = f"CASE WHEN {col} THEN 'true' ELSE 'false' END"
        elif spec.type == "timestamp":
            expr = (
                f"CASE WHEN typeof({col}) = 'timestamp_ntz' "
                f"THEN date_format({col}, \"yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'\") "
                "ELSE date_format("
                f"convert_timezone('UTC', {col}), \"yyyy-MM-dd'T'HH:mm:ss.SSSSSS'Z'\") "
                f"END"
            )
        else:
            raise ValueError(f"Unsupported field type: {spec.type}")

        segments.append(
            f"CASE WHEN {col} IS NULL THEN 'N;' "
            f"ELSE concat('V', octet_length({expr}), ':', {expr}, ';') END"
        )
    return f"sha2(concat({', '.join(segments)}), 256)"


def duckdb_deletion_where_sql(
    deletion_semantics: DeletionSemantics, table_alias: str = "src"
) -> str:
    """Generate contract-validated WHERE clause for source deletions (ADR-0008)."""
    if deletion_semantics.mode == "hard_delete":
        return ""
    if deletion_semantics.mode == "soft_delete":
        col = f"{table_alias}.{deletion_semantics.column}"
        if deletion_semantics.active_when == "is_null":
            return f"WHERE {col} IS NULL"
        if deletion_semantics.active_when == "is_false":
            return f"WHERE COALESCE({col}, FALSE) = FALSE"
    raise ValueError(f"Unsupported deletion semantics: {deletion_semantics}")


def current_results_view_name(transformation_id: str) -> str:
    """Return canonical per-transformation view name."""
    return f"v_{transformation_id}_current_results"


def build_duckdb_current_results_view_sql(
    spec: TransformationContract | TransformationManifest,
) -> str:
    """Build DuckDB DDL for v_<transformation_id>_current_results (ADR-0002 & ADR-0008)."""
    view_name = current_results_view_name(spec.transformation_id)
    rev_sql = duckdb_revision_sql(spec.input_fields, table_alias="src")
    where_sql = duckdb_deletion_where_sql(spec.deletion_semantics, table_alias="src")
    return f"""
CREATE OR REPLACE VIEW {view_name} AS
WITH current_pub AS (
    SELECT transformation_id, release_id, generation, published_at
    FROM publication_history
    WHERE transformation_id = '{spec.transformation_id}'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY transformation_id ORDER BY generation DESC) = 1
),
source_with_rev AS (
    SELECT
        src.{spec.source_record_id} AS input_record_id,
        {rev_sql} AS input_revision
    FROM {spec.source_table} src
    {where_sql}
)
SELECT
    p.transformation_id,
    p.generation,
    p.release_id,
    s.input_record_id,
    s.input_revision,
    r.result_json,
    r.execution_attempt_id,
    r.processed_at,
    f.last_error_code AS failure_error_code,
    CASE
        WHEN r.result_json IS NOT NULL THEN 'READY'
        WHEN f.retry_count >= {spec.max_result_retries} THEN 'FAILED'
        ELSE 'PENDING'
    END AS result_status
FROM current_pub p
CROSS JOIN source_with_rev s
LEFT JOIN results r
    ON r.transformation_id = p.transformation_id
   AND r.input_record_id = s.input_record_id
   AND r.input_revision = s.input_revision
   AND r.release_id = p.release_id
LEFT JOIN result_failures f
    ON f.transformation_id = p.transformation_id
   AND f.input_record_id = s.input_record_id
   AND f.input_revision = s.input_revision
   AND f.release_id = p.release_id;
""".strip()
