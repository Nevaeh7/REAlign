from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from .metrics import evaluate_rankings
from .qwen_training import (
    _normalize_understanding_text,
    _query_understanding_reward,
    _requirement_identities,
    extract_json_object,
)
from .schema import RankedPrediction, SatisfactionVector


DEFAULT_KS = (1, 5, 10)


def parse_ranking_completion(completion: str, candidate_ids: Iterable[str]) -> list[str]:
    try:
        parsed = extract_json_object(completion)
        ranking = parsed.get("ranking")
    except ValueError:
        ranking = _extract_ranking_array_from_partial_json(completion)
    if not isinstance(ranking, list):
        ranking = _extract_ranking_array_from_partial_json(completion)
    candidate_set = {str(item_id) for item_id in candidate_ids}
    deduped: list[str] = []
    seen: set[str] = set()
    for item_id in ranking:
        item_id = str(item_id)
        if item_id in candidate_set and item_id not in seen:
            seen.add(item_id)
            deduped.append(item_id)
    return deduped


def _extract_ranking_array_from_partial_json(completion: str) -> list[Any]:
    """Recover a complete leading ranking array from a JSON object with a truncated tail."""
    match = re.search(r'"ranking"\s*:\s*(\[[^\]]*\])', completion)
    if not match:
        raise ValueError("Completion JSON does not contain a recoverable ranking list")
    try:
        parsed = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise ValueError("Completion JSON contains a malformed ranking list") from exc
    if not isinstance(parsed, list):
        raise ValueError("Completion JSON ranking is not a list")
    return parsed


def build_predictions_from_ranking(
    record: dict[str, Any],
    ranking: list[str],
    method: str,
) -> list[RankedPrediction]:
    labels = {str(key): int(value) for key, value in dict(record.get("candidate_labels") or {}).items()}
    satisfaction = {
        str(key): int(value)
        for key, value in dict(record.get("satisfaction_labels") or {}).items()
    }
    evidence = {str(key): int(value) for key, value in dict(record.get("evidence_labels") or {}).items()}
    violation_ids = {str(item_id) for item_id in record.get("violation_item_ids", [])}
    candidate_types = {
        str(key): str(value)
        for key, value in dict(record.get("candidate_types") or {}).items()
    }

    candidate_ids = list(labels)
    ranked_ids = [item_id for item_id in ranking if item_id in labels]
    ranked_set = set(ranked_ids)
    unranked_ids = [item_id for item_id in candidate_ids if item_id not in ranked_set]
    unranked_ids.sort(key=lambda item_id: (labels.get(item_id, 0), item_id))
    ordered_ids = ranked_ids + unranked_ids

    total = len(candidate_ids)
    predictions: list[RankedPrediction] = []
    for rank, item_id in enumerate(ordered_ids):
        is_ranked = item_id in ranked_set
        score = float(total - rank) if is_ranked else float(-1 - rank)
        predictions.append(
            RankedPrediction(
                group_id=str(record.get("group_id") or record.get("metadata", {}).get("group_id") or ""),
                query_id=str(record.get("query_id") or record.get("metadata", {}).get("query_id") or ""),
                query=str(record.get("query") or ""),
                item_id=item_id,
                title=item_id,
                candidate_type=candidate_types.get(item_id, "unknown"),
                label=labels.get(item_id, 0),
                satisfaction_label=satisfaction.get(item_id, labels.get(item_id, 0)),
                violation_label=1 if item_id in violation_ids else 0,
                evidence_label=evidence.get(item_id, 0),
                base_score=0.0,
                score=score,
                vector=SatisfactionVector(
                    final_relevance=score,
                    target_concept_match=float(labels.get(item_id, 0)),
                    vertical_match=1.0,
                    state_constraint_satisfaction=float(satisfaction.get(item_id, labels.get(item_id, 0))),
                    negative_constraint_violation=1.0 if item_id in violation_ids else 0.0,
                    usage_constraint_match=0.0,
                    fulfillment_match=1.0,
                    knowledge_relation_match=0.0,
                    evidence_coverage=float(evidence.get(item_id, 0)),
                    substitution_acceptability=0.0,
                    uncertainty=0.0,
                    reason_code="QWEN_GENERATED_RANKING",
                ),
                metadata={
                    "method": method,
                    "valid_generated_rank": is_ranked,
                    "generated_rank": rank + 1 if is_ranked else None,
                },
            )
        )
    return predictions


def evaluate_completion_records(
    records: list[dict[str, Any]],
    completions: list[str],
    method: str,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict[str, Any]:
    if len(records) != len(completions):
        raise ValueError("records and completions must have the same length")

    predictions: list[RankedPrediction] = []
    valid_count = 0
    ranked_lengths: list[int] = []
    invalid_group_ids: list[str] = []
    understanding_metrics = evaluate_query_understanding(records, completions)
    for record, completion in zip(records, completions):
        candidate_ids = list((record.get("candidate_labels") or {}).keys())
        try:
            ranking = parse_ranking_completion(completion, candidate_ids)
            valid_count += 1
        except ValueError:
            ranking = []
            invalid_group_ids.append(str(record.get("group_id") or ""))
        ranked_lengths.append(len(ranking))
        predictions.extend(build_predictions_from_ranking(record, ranking, method=method))

    return {
        "method": method,
        "generation": {
            "num_groups": len(records),
            "valid_json_count": valid_count,
            "valid_json_rate": round(valid_count / max(1, len(records)), 6),
            "mean_ranked_candidates": round(sum(ranked_lengths) / max(1, len(ranked_lengths)), 6),
            "invalid_group_ids": invalid_group_ids[:50],
        },
        "understanding": understanding_metrics,
        "overall": {str(k): evaluate_rankings(predictions, k=k) for k in ks},
    }


def evaluate_query_understanding(records: list[dict[str, Any]], completions: list[str]) -> dict[str, Any]:
    labeled = 0
    valid = 0
    target_hits = 0
    vertical_hits = 0
    reward_sum = 0.0
    requirement_recall_sum = 0.0
    requirement_precision_sum = 0.0
    missing_group_ids: list[str] = []
    for record, completion in zip(records, completions):
        expected = record.get("query_understanding_labels")
        if not isinstance(expected, dict) or not expected:
            continue
        labeled += 1
        predicted: dict[str, Any] | None = None
        try:
            parsed = extract_json_object(completion)
        except ValueError:
            parsed = {}
        understanding = parsed.get("understanding") if isinstance(parsed, dict) else None
        if isinstance(understanding, dict):
            predicted = understanding
            valid += 1
        else:
            missing_group_ids.append(str(record.get("group_id") or record.get("metadata", {}).get("group_id") or ""))
        reward_sum += _query_understanding_reward(predicted, expected)
        if predicted is None:
            continue
        if _normalize_understanding_text(predicted.get("target")) == _normalize_understanding_text(
            expected.get("target")
        ):
            target_hits += 1
        if _normalize_understanding_text(predicted.get("vertical")) == _normalize_understanding_text(
            expected.get("vertical")
        ):
            vertical_hits += 1
        expected_requirements = _requirement_identities(expected.get("requirements"))
        predicted_requirements = _requirement_identities(predicted.get("requirements"))
        if expected_requirements:
            requirement_recall_sum += len(expected_requirements & predicted_requirements) / len(expected_requirements)
        if predicted_requirements:
            requirement_precision_sum += len(expected_requirements & predicted_requirements) / len(predicted_requirements)
    denom = max(1, labeled)
    return {
        "num_labeled_groups": labeled,
        "valid_understanding_count": valid,
        "valid_understanding_rate": round(valid / denom, 6),
        "target_accuracy": round(target_hits / denom, 6),
        "vertical_accuracy": round(vertical_hits / denom, 6),
        "requirement_recall": round(requirement_recall_sum / denom, 6),
        "requirement_precision": round(requirement_precision_sum / denom, 6),
        "mean_understanding_reward": round(reward_sum / denom, 6),
        "missing_group_ids": missing_group_ids[:50],
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def iter_batches(records: list[dict[str, Any]], batch_size: int) -> Iterable[tuple[int, list[dict[str, Any]]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    for offset in range(0, len(records), batch_size):
        yield offset, records[offset : offset + batch_size]


def render_adapter_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Qwen Eval: {report['method']}",
        "",
        f"- adapter_dir: `{report.get('adapter_dir', '')}`",
        f"- eval_file: `{report.get('eval_file', '')}`",
        f"- valid_json_rate: {report['generation']['valid_json_rate']:.6f}",
        f"- mean_ranked_candidates: {report['generation']['mean_ranked_candidates']:.6f}",
        "",
        "| K | NDCG | HR | ReqSat | Violation | Evidence | Reward |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(report["overall"], key=lambda item: int(item)):
        metrics = report["overall"][key]
        lines.append(
            f"| {key} | {metrics[f'ndcg@{key}']:.6f} | {metrics[f'hit_rate@{key}']:.6f} | "
            f"{metrics[f'requirement_satisfaction@{key}']:.6f} | "
            f"{metrics[f'violation@{key}']:.6f} | "
            f"{metrics[f'evidence_coverage@{key}']:.6f} | "
            f"{metrics[f'reward@{key}']:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)
