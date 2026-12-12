"""Thin local MLflow tracking wrapper for evaluation lineage (ADR-0004)."""

from __future__ import annotations

import os
from pathlib import Path

# Disable MLflow telemetry & agent hints before importing mlflow (offline governance).
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow  # noqa: E402

from semanticops.domain.models import EvaluationMetrics  # noqa: E402


def log_evaluation_to_mlflow(
    *,
    tracking_dir: Path,
    experiment_name: str,
    run_name: str,
    params: dict[str, str],
    metrics: EvaluationMetrics,
    tags: dict[str, str],
) -> str:
    """Log evaluation metrics and lineage to local MLflow (non-authoritative)."""
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.resolve().as_uri())
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        mlflow.log_metrics(
            {
                "accuracy": metrics.accuracy,
                "macro_f1": metrics.macro_f1,
                "structured_validity_rate": metrics.structured_validity_rate,
                "total_examples": float(metrics.total_examples),
                "total_tokens": float(metrics.total_tokens),
                "total_cost_usd": metrics.total_cost_usd,
                "avg_latency_ms": metrics.avg_latency_ms,
            }
        )
        return str(run.info.run_id)
