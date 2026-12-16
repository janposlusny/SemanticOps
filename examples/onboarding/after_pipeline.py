"""Example existing sentiment pipeline AFTER SemanticOps integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from semanticops.domain.models import InferenceConfig, SentimentOutput, TransformationManifest
from semanticops.inference.fake import InferenceResult, classify_text
from semanticops.persistence import duckdb_dp
from semanticops.pipeline import run_production_batch


def classify_conversation(
    text: str, *, language: str, prompt_text: str, config: InferenceConfig
) -> SentimentOutput | None:
    """Existing domain classification function kept unchanged during onboarding."""
    res = classify_text(text=text, language=language, prompt_text=prompt_text, config=config)
    return res.output


def _classify_for_semanticops(
    payload: dict[str, Any], release: TransformationManifest
) -> InferenceResult:
    return classify_text(
        text="" if payload.get("text") is None else str(payload["text"]),
        language="en" if payload.get("language") is None else str(payload["language"]),
        prompt_text=release.prompt_text,
        config=release.inference_config,
    )


def run_pipeline(dp_db_path: Path) -> int:
    """SemanticOps-integrated pipeline: library-owned chunked loop & atomic spend caps."""
    dp_conn = duckdb_dp.connect_dp(dp_db_path)
    try:
        result = run_production_batch(
            dp_conn,
            transformation_id="customer_sentiment",
            classify_fn=_classify_for_semanticops,
        )
        return result.valid_inserted
    finally:
        dp_conn.close()


def read_published_outputs(dp_db_path: Path) -> list[dict[str, Any]]:
    """Downstream consumers switch once to v_customer_sentiment_current_results."""
    dp_conn = duckdb_dp.connect_dp(dp_db_path)
    try:
        return duckdb_dp.query_current_results(dp_conn, "customer_sentiment")
    finally:
        dp_conn.close()
