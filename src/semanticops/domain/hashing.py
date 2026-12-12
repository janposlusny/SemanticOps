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
from semanticops.sql import databricks_revision, duckdb, duckdb_revision, identifier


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


def _revision_sql(
    fields: Sequence[FieldSpec], alias: str, expressions: dict[str, str], separator: str
) -> str:
    """Assemble v1 fields in contract order, using each engine's UTF-8 byte length."""
    alias = identifier(alias)
    parts = ["'v1|'"]
    for field in fields:
        col = f"{alias}.{field.name}"
        kind = "scalar" if field.type in ("string", "int") else field.type
        value = expressions[kind].format(col=col)
        parts.append(expressions["field"].format(col=col, expr=value))
    return expressions["digest"].format(segments=separator.join(parts))


def duckdb_revision_sql(input_fields: Sequence[FieldSpec], table_alias: str = "src") -> str:
    return _revision_sql(input_fields, table_alias, duckdb_revision, " || ")


def databricks_revision_sql(input_fields: Sequence[FieldSpec], table_alias: str = "src") -> str:
    return _revision_sql(input_fields, table_alias, databricks_revision, ", ")


def duckdb_deletion_where_sql(
    deletion_semantics: DeletionSemantics, table_alias: str = "src"
) -> str:
    """Generate contract-validated WHERE clause for source deletions (ADR-0008)."""
    if deletion_semantics.mode == "hard_delete":
        return ""
    if deletion_semantics.mode == "soft_delete":
        col = f"{identifier(table_alias)}.{deletion_semantics.column}"
        if deletion_semantics.active_when == "is_null":
            return f"WHERE {col} IS NULL"
        if deletion_semantics.active_when == "is_false":
            return f"WHERE COALESCE({col}, FALSE) = FALSE"
    raise ValueError(f"Unsupported deletion semantics: {deletion_semantics}")


def current_results_view_name(transformation_id: str) -> str:
    """Return canonical per-transformation view name."""
    return f"v_{identifier(transformation_id)}_current_results"


def build_duckdb_current_results_view_sql(
    spec: TransformationContract | TransformationManifest,
) -> str:
    """Build DuckDB DDL for v_<transformation_id>_current_results (ADR-0002 & ADR-0008)."""
    return duckdb["current_results_view"].format(
        view_name=current_results_view_name(spec.transformation_id),
        transformation_id=spec.transformation_id,
        source_table=identifier(spec.source_table),
        source_record_id=identifier(spec.source_record_id),
        max_result_retries=spec.max_result_retries,
        rev_sql=duckdb_revision_sql(spec.input_fields),
        where_sql=duckdb_deletion_where_sql(spec.deletion_semantics),
    )
