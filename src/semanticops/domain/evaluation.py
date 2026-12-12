"""Deterministic Python evaluation metrics and regression gates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from semanticops.domain.models import (
    AcceptanceFailureDetail,
    EvaluationMetrics,
    SentimentLabel,
    SentimentOutput,
    TransformationContract,
)

LABELS: tuple[str, ...] = (
    SentimentLabel.POSITIVE.value,
    SentimentLabel.NEUTRAL.value,
    SentimentLabel.NEGATIVE.value,
)


@dataclass(frozen=True)
class EvalPrediction:
    record_id: str
    expected_sentiment: str
    slice_name: str
    output: SentimentOutput | None
    error_code: str | None
    tokens: int
    cost_usd: float
    latency_ms: float


def compute_evaluation_metrics(
    predictions: list[EvalPrediction],
    baseline_distribution: dict[str, float] | None = None,
) -> tuple[EvaluationMetrics, list[AcceptanceFailureDetail]]:
    """Compute classification metrics, slice accuracy, and failures deterministically."""
    total = len(predictions)
    if total == 0:
        raise ValueError("Cannot evaluate empty prediction set")

    confusion: dict[str, dict[str, int]] = {exp: {pred: 0 for pred in LABELS} for exp in LABELS}
    pred_counts: dict[str, int] = {lbl: 0 for lbl in LABELS}
    slice_totals: dict[str, int] = defaultdict(int)
    slice_correct: dict[str, int] = defaultdict(int)
    failures: list[AcceptanceFailureDetail] = []

    valid_count = 0
    correct_count = 0
    total_tokens = 0
    total_cost = 0.0
    total_latency = 0.0

    for item in predictions:
        total_tokens += item.tokens
        total_cost += item.cost_usd
        total_latency += item.latency_ms
        slice_totals[item.slice_name] += 1

        if item.output is None:
            failures.append(
                AcceptanceFailureDetail(
                    record_id=item.record_id,
                    slice_name=item.slice_name,
                    expected_sentiment=item.expected_sentiment,
                    predicted_sentiment=None,
                    error_code=item.error_code or "INVALID_OUTPUT",
                )
            )
            continue

        valid_count += 1
        pred_label = item.output.sentiment.value
        pred_counts[pred_label] += 1
        if item.expected_sentiment in confusion:
            confusion[item.expected_sentiment][pred_label] += 1

        if pred_label == item.expected_sentiment:
            correct_count += 1
            slice_correct[item.slice_name] += 1
        else:
            failures.append(
                AcceptanceFailureDetail(
                    record_id=item.record_id,
                    slice_name=item.slice_name,
                    expected_sentiment=item.expected_sentiment,
                    predicted_sentiment=pred_label,
                    error_code=None,
                )
            )

    per_class_precision: dict[str, float] = {}
    per_class_recall: dict[str, float] = {}
    f1_scores: list[float] = []

    for lbl in LABELS:
        tp = confusion[lbl][lbl]
        fp = sum(confusion[exp][lbl] for exp in LABELS if exp != lbl)
        fn = sum(confusion[lbl][pred] for pred in LABELS if pred != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_precision[lbl] = round(prec, 4)
        per_class_recall[lbl] = round(rec, 4)
        f1_scores.append(f1)

    distribution = {lbl: round(pred_counts[lbl] / total, 4) for lbl in LABELS}
    shift: dict[str, float] = {}
    if baseline_distribution:
        for lbl in LABELS:
            shift[lbl] = round(distribution[lbl] - baseline_distribution.get(lbl, 0.0), 4)

    slice_accuracy = {s: round(slice_correct[s] / slice_totals[s], 4) for s in sorted(slice_totals)}

    metrics = EvaluationMetrics(
        total_examples=total,
        valid_outputs=valid_count,
        accuracy=round(correct_count / total, 4),
        macro_f1=round(sum(f1_scores) / len(f1_scores), 4),
        structured_validity_rate=round(valid_count / total, 4),
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        confusion_matrix=confusion,
        distribution=distribution,
        distribution_shift=shift,
        slice_accuracy=slice_accuracy,
        total_tokens=total_tokens,
        total_cost_usd=round(total_cost, 6),
        avg_latency_ms=round(total_latency / total, 2),
    )
    return metrics, failures


def evaluate_gates(
    metrics: EvaluationMetrics,
    contract: TransformationContract,
    baseline_metrics: EvaluationMetrics | None = None,
) -> tuple[dict[str, bool], bool]:
    """Evaluate contract thresholds and critical slice regression gates."""
    thresholds = contract.evaluation_thresholds
    outcomes: dict[str, bool] = {
        "min_accuracy": metrics.accuracy >= thresholds.min_accuracy,
        "min_macro_f1": metrics.macro_f1 >= thresholds.min_macro_f1,
        "min_structured_validity": (
            metrics.structured_validity_rate >= thresholds.min_structured_validity
        ),
        "within_eval_cost_limit": metrics.total_cost_usd <= contract.cost_limits.max_eval_cost,
    }
    for slice_name, max_drop in thresholds.max_slice_regression.items():
        if baseline_metrics is None:
            outcomes[f"slice_regression:{slice_name}"] = (
                metrics.slice_accuracy.get(slice_name, 1.0) >= 0.5
            )
        else:
            prev_acc = baseline_metrics.slice_accuracy.get(slice_name, 0.0)
            curr_acc = metrics.slice_accuracy.get(slice_name, 0.0)
            outcomes[f"slice_regression:{slice_name}"] = (prev_acc - curr_acc) <= max_drop

    return outcomes, all(outcomes.values())
