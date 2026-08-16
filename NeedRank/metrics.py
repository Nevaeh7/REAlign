from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

from .schema import RankedPrediction


def evaluate_rankings(predictions: Iterable[RankedPrediction], k: int = 5) -> dict[str, float]:
    grouped: dict[str, list[RankedPrediction]] = defaultdict(list)
    for prediction in predictions:
        grouped[prediction.group_id].append(prediction)

    if not grouped:
        return {
            f"ndcg@{k}": 0.0,
            f"hit_rate@{k}": 0.0,
            f"requirement_satisfaction@{k}": 0.0,
            f"hard_constraint_satisfaction@{k}": 0.0,
            f"violation@{k}": 0.0,
            f"evidence_coverage@{k}": 0.0,
            f"no_evidence_strong_relevant@{k}": 0.0,
            f"fulfillment_fit@{k}": 0.0,
            f"reward@{k}": 0.0,
        }

    ndcg_values: list[float] = []
    hit_rate_values: list[float] = []
    sat_values: list[float] = []
    hard_values: list[float] = []
    violation_values: list[float] = []
    evidence_values: list[float] = []
    no_evidence_strong_values: list[float] = []
    fulfillment_values: list[float] = []

    for group_predictions in grouped.values():
        ranked = sorted(group_predictions, key=lambda item: item.score, reverse=True)
        top = ranked[:k]
        ndcg_values.append(_ndcg(top, ranked, k))
        hit_rate_values.append(1.0 if any(pred.label == 1 for pred in top) else 0.0)
        sat_values.append(_mean(pred.satisfaction_label for pred in top))
        violation = _mean(pred.violation_label for pred in top)
        violation_values.append(violation)
        hard_values.append(1.0 - violation)
        evidence_values.append(_mean(pred.evidence_label for pred in top))
        no_evidence_strong_values.append(
            _mean(1 if pred.score >= 0.75 and pred.evidence_label == 0 else 0 for pred in top)
        )
        fulfillment_values.append(_mean(pred.vector.fulfillment_match for pred in top))

    metrics = {
        f"ndcg@{k}": _mean(ndcg_values),
        f"hit_rate@{k}": _mean(hit_rate_values),
        f"requirement_satisfaction@{k}": _mean(sat_values),
        f"hard_constraint_satisfaction@{k}": _mean(hard_values),
        f"violation@{k}": _mean(violation_values),
        f"evidence_coverage@{k}": _mean(evidence_values),
        f"no_evidence_strong_relevant@{k}": _mean(no_evidence_strong_values),
        f"fulfillment_fit@{k}": _mean(fulfillment_values),
    }
    metrics[f"reward@{k}"] = requirement_grounded_reward(metrics, k=k)
    return {key: round(value, 6) for key, value in metrics.items()}


def requirement_grounded_reward(metrics: dict[str, float], k: int = 5) -> float:
    return (
        0.35 * metrics[f"ndcg@{k}"]
        + 0.15 * metrics[f"requirement_satisfaction@{k}"]
        + 0.15 * metrics[f"hard_constraint_satisfaction@{k}"]
        + 0.10 * metrics[f"fulfillment_fit@{k}"]
        + 0.10 * metrics[f"evidence_coverage@{k}"]
        - 0.20 * metrics[f"violation@{k}"]
        - 0.05 * metrics[f"no_evidence_strong_relevant@{k}"]
    )


def _ndcg(top: list[RankedPrediction], all_predictions: list[RankedPrediction], k: int) -> float:
    dcg = _dcg([prediction.label for prediction in top])
    ideal = sorted((prediction.label for prediction in all_predictions), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def _dcg(labels: Iterable[int]) -> float:
    return sum((2**label - 1) / math.log2(rank + 2) for rank, label in enumerate(labels))


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)
