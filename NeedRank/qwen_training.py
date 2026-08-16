from __future__ import annotations

import json
import os
import re
from typing import Any
def score_group_completion(
    completions: list[Any],
    positive_item_ids: list[list[str]],
    violation_item_ids: list[list[str]],
    candidate_labels: list[dict[str, int]],
    satisfaction_labels: list[dict[str, int]] | None = None,
    evidence_labels: list[dict[str, int]] | None = None,
    candidate_types: list[dict[str, str]] | None = None,
    query_understanding_labels: list[dict[str, Any]] | None = None,
    **_: Any,
) -> list[float]:
    return _score_group_completion(
        completions=completions,
        positive_item_ids=positive_item_ids,
        violation_item_ids=violation_item_ids,
        candidate_labels=candidate_labels,
        satisfaction_labels=satisfaction_labels,
        evidence_labels=evidence_labels,
        candidate_types=candidate_types,
        query_understanding_labels=query_understanding_labels,
    )


def score_rank_aligned_rgrpo_completion(
    completions: list[Any],
    positive_item_ids: list[list[str]],
    violation_item_ids: list[list[str]],
    candidate_labels: list[dict[str, int]],
    satisfaction_labels: list[dict[str, int]] | None = None,
    evidence_labels: list[dict[str, int]] | None = None,
    query_understanding_labels: list[dict[str, Any]] | None = None,
    **_: Any,
) -> list[float]:
    """Label-dominant R-GRPO reward with light requirement-aware shaping."""
    rewards: list[float] = []
    satisfaction_labels = satisfaction_labels or [{} for _ in completions]
    evidence_labels = evidence_labels or [{} for _ in completions]
    query_understanding_labels = query_understanding_labels or [{} for _ in completions]
    for completion, positives, violations, labels, satisfaction, evidence, understanding_label in zip(
        completions,
        positive_item_ids,
        violation_item_ids,
        candidate_labels,
        satisfaction_labels,
        evidence_labels,
        query_understanding_labels,
    ):
        try:
            parsed = extract_json_object(_completion_text(completion))
        except ValueError:
            rewards.append(-1.0)
            continue
        ranking = parsed.get("ranking")
        if not isinstance(ranking, list):
            rewards.append(-0.75)
            continue
        ranking = [str(item_id) for item_id in ranking]
        if not ranking or not any(item_id in labels for item_id in ranking):
            rewards.append(-0.75)
            continue
        rewards.append(
            _rank_aligned_rgrpo_reward(
                ranking=ranking,
                positive_ids=positives,
                violation_ids=violations,
                labels=labels,
                satisfaction_labels=satisfaction,
                evidence_labels=evidence,
                understanding=parsed.get("understanding"),
                understanding_label=understanding_label,
            )
        )
    return rewards


def _score_group_completion(
    completions: list[Any],
    positive_item_ids: list[list[str]],
    violation_item_ids: list[list[str]],
    candidate_labels: list[dict[str, int]],
    satisfaction_labels: list[dict[str, int]] | None = None,
    evidence_labels: list[dict[str, int]] | None = None,
    candidate_types: list[dict[str, str]] | None = None,
    query_understanding_labels: list[dict[str, Any]] | None = None,
) -> list[float]:
    rewards: list[float] = []
    satisfaction_labels = satisfaction_labels or [{} for _ in completions]
    evidence_labels = evidence_labels or [{} for _ in completions]
    candidate_types = candidate_types or [{} for _ in completions]
    query_understanding_labels = query_understanding_labels or [{} for _ in completions]
    for completion, positives, violations, labels, satisfaction, evidence, types, understanding_label in zip(
        completions,
        positive_item_ids,
        violation_item_ids,
        candidate_labels,
        satisfaction_labels,
        evidence_labels,
        candidate_types,
        query_understanding_labels,
    ):
        raw_completion = _completion_text(completion)
        try:
            parsed = extract_json_object(raw_completion)
        except ValueError:
            rewards.append(-1.0)
            continue
        ranking = parsed.get("ranking")
        if not isinstance(ranking, list):
            rewards.append(-0.75)
            continue
        ranking = [str(item_id) for item_id in ranking]
        if not ranking or not any(item_id in labels for item_id in ranking):
            rewards.append(-0.75)
            continue
        ranking_reward = _ranking_reward(
            ranking,
            positives,
            violations,
            labels,
            satisfaction_labels=satisfaction,
            evidence_labels=evidence,
            candidate_types=types,
        )
        understanding_reward = _query_understanding_reward(
            parsed.get("understanding"),
            understanding_label,
        )
        rewards.append(round(ranking_reward + 0.25 * understanding_reward, 6))
    return rewards


def force_qwen_no_think_template(tokenizer: Any) -> bool:
    if os.environ.get("NEEDRANK_QWEN_DISABLE_THINKING", "1") != "1":
        return False
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str):
        return False
    marker = "{%- if enable_thinking is defined and enable_thinking is false %}"
    if marker not in template:
        return False
    tokenizer.chat_template = template.replace(marker, "{%- if true %}")
    return True


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            parsed, _end = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("No JSON object found")


def _query_understanding_reward(predicted: Any, expected: dict[str, Any] | None) -> float:
    if not expected:
        return 0.0
    if not isinstance(predicted, dict):
        return -0.4
    reward = 0.0
    if _normalize_understanding_text(predicted.get("target")) == _normalize_understanding_text(expected.get("target")):
        reward += 0.35
    if _normalize_understanding_text(predicted.get("vertical")) == _normalize_understanding_text(expected.get("vertical")):
        reward += 0.2
    expected_requirements = _requirement_identities(expected.get("requirements"))
    predicted_requirements = _requirement_identities(predicted.get("requirements"))
    if expected_requirements:
        reward += 0.45 * len(expected_requirements & predicted_requirements) / len(expected_requirements)
    return round(reward, 6)


def _requirement_identities(requirements: Any) -> set[tuple[str, str, str]]:
    if not isinstance(requirements, list):
        return set()
    identities: set[tuple[str, str, str]] = set()
    for requirement in requirements:
        if not isinstance(requirement, dict):
            continue
        slot = _normalize_understanding_text(requirement.get("slot") or requirement.get("s"))
        operator = _normalize_understanding_text(requirement.get("operator") or requirement.get("op"))
        value = _normalize_understanding_text(
            requirement.get("value")
            if requirement.get("value") is not None
            else requirement.get("v")
        )
        if slot and value:
            identities.add((slot, operator, value))
    return identities


def _normalize_understanding_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def _ranking_reward(
    ranking: list[str],
    positive_ids: list[str],
    violation_ids: list[str],
    labels: dict[str, int],
    satisfaction_labels: dict[str, int] | None = None,
    evidence_labels: dict[str, int] | None = None,
    candidate_types: dict[str, str] | None = None,
) -> float:
    weights = _ranking_reward_weights()
    satisfaction_labels = {str(key): int(value) for key, value in (satisfaction_labels or labels).items()}
    evidence_labels = {str(key): int(value) for key, value in (evidence_labels or {}).items()}
    candidate_types = {str(key): str(value) for key, value in (candidate_types or {}).items()}
    labels = {str(key): int(value) for key, value in labels.items()}
    violation_set = {str(item_id) for item_id in violation_ids}
    positive_set = {str(item_id) for item_id in positive_ids}

    unique_ranking: list[str] = []
    seen = set()
    for item_id in ranking:
        if item_id not in seen:
            unique_ranking.append(item_id)
            seen.add(item_id)

    candidate_ids = list(labels)
    top5 = unique_ranking[:5]
    label_ndcg = _ndcg_reward(unique_ranking, labels, k=min(10, max(1, len(candidate_ids))))
    positive_recall = len(positive_set & set(top5[: max(1, len(positive_set))])) / max(1, len(positive_set))
    reqsat_at5 = _mean_label(top5, satisfaction_labels)
    evidence_at5 = _mean_label(top5, evidence_labels)
    violation_at5 = len(violation_set & set(top5)) / max(1, len(top5))
    invalid_at5 = len([item_id for item_id in top5 if item_id not in labels]) / max(1, len(top5))
    first_invalid = 1.0 if unique_ranking and unique_ranking[0] not in labels else 0.0
    pairwise = _pairwise_preference_reward(
        unique_ranking=unique_ranking,
        candidate_ids=candidate_ids,
        labels=labels,
        satisfaction_labels=satisfaction_labels,
        evidence_labels=evidence_labels,
        violation_set=violation_set,
        candidate_types=candidate_types,
    )
    coverage_bonus = min(1.0, len(unique_ranking) / max(1, min(5, len(candidate_ids))))
    duplicate_penalty = max(0, len(ranking) - len(unique_ranking)) / max(1, len(ranking))
    return round(
        weights["base"]
        + weights["label_ndcg"] * label_ndcg
        + weights["positive_recall"] * positive_recall
        + weights["pairwise"] * pairwise
        + weights["reqsat_at5"] * reqsat_at5
        + weights["evidence_at5"] * evidence_at5
        + weights["coverage_bonus"] * coverage_bonus
        - weights["violation_at5"] * violation_at5
        - weights["invalid_at5"] * invalid_at5
        - weights["first_invalid"] * first_invalid
        - weights["duplicate_penalty"] * duplicate_penalty,
        6,
    )


def _ranking_reward_weights() -> dict[str, float]:
    return {
        "base": 0.2,
        "label_ndcg": 1.8,
        "positive_recall": 0.7,
        "pairwise": 0.8,
        "reqsat_at5": 0.6,
        "evidence_at5": 0.4,
        "coverage_bonus": 0.2,
        "violation_at5": 1.2,
        "invalid_at5": 0.8,
        "first_invalid": 0.8,
        "duplicate_penalty": 0.3,
    }


def _candidate_utility_weights() -> dict[str, float]:
    return {
        "label": 1.0,
        "reqsat": 1.0,
        "evidence": 1.0,
        "violation": 1.0,
        "candidate_type": 1.0,
    }


def _rank_aligned_rgrpo_reward(
    ranking: list[str],
    positive_ids: list[str],
    violation_ids: list[str],
    labels: dict[str, int],
    satisfaction_labels: dict[str, int] | None = None,
    evidence_labels: dict[str, int] | None = None,
    understanding: Any = None,
    understanding_label: dict[str, Any] | None = None,
) -> float:
    labels = {str(key): int(value) for key, value in labels.items()}
    satisfaction_labels = {str(key): int(value) for key, value in (satisfaction_labels or labels).items()}
    evidence_labels = {str(key): int(value) for key, value in (evidence_labels or {}).items()}
    violation_set = {str(item_id) for item_id in violation_ids}
    positive_set = {str(item_id) for item_id in positive_ids}

    unique_ranking: list[str] = []
    seen = set()
    for item_id in ranking:
        if item_id not in seen:
            unique_ranking.append(item_id)
            seen.add(item_id)

    top1 = unique_ranking[0] if unique_ranking else ""
    top5 = unique_ranking[:5]
    label_reward = _ranking_reward(
        ranking=unique_ranking,
        positive_ids=list(positive_set),
        violation_ids=[],
        labels=labels,
    )
    reqsat_at5 = _mean_label(top5, satisfaction_labels)
    evidence_at5 = _mean_label(top5, evidence_labels)
    violation_at5 = len(violation_set & set(top5)) / max(1, len(top5))
    first_positive = float(top1 in positive_set)
    understanding_reward = _query_understanding_reward(understanding, understanding_label)
    return round(
        label_reward
        + 0.20 * first_positive
        + 0.15 * reqsat_at5
        + 0.10 * evidence_at5
        + 0.10 * understanding_reward
        - 0.20 * violation_at5,
        6,
    )


def _ndcg_reward(ranking: list[str], labels: dict[str, int], k: int) -> float:
    gains = [float(labels.get(item_id, 0)) for item_id in ranking[:k]]
    ideal = sorted((float(value) for value in labels.values()), reverse=True)[:k]
    dcg = sum(gain / _discount(index) for index, gain in enumerate(gains))
    idcg = sum(gain / _discount(index) for index, gain in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def _discount(index: int) -> float:
    import math

    return math.log2(index + 2)


def _mean_label(item_ids: list[str], labels: dict[str, int]) -> float:
    if not item_ids:
        return 0.0
    return sum(float(labels.get(item_id, 0)) for item_id in item_ids) / len(item_ids)


def _pairwise_preference_reward(
    unique_ranking: list[str],
    candidate_ids: list[str],
    labels: dict[str, int],
    satisfaction_labels: dict[str, int],
    evidence_labels: dict[str, int],
    violation_set: set[str],
    candidate_types: dict[str, str],
) -> float:
    rank = {item_id: index for index, item_id in enumerate(unique_ranking)}
    fallback = len(candidate_ids) + len(unique_ranking)
    total = 0.0
    correct = 0.0
    utilities = {
        item_id: _candidate_utility(
            item_id,
            labels=labels,
            satisfaction_labels=satisfaction_labels,
            evidence_labels=evidence_labels,
            violation_set=violation_set,
            candidate_types=candidate_types,
        )
        for item_id in candidate_ids
    }
    for left_index, left in enumerate(candidate_ids):
        for right in candidate_ids[left_index + 1 :]:
            delta = utilities[left] - utilities[right]
            if abs(delta) < 0.25:
                continue
            preferred, other = (left, right) if delta > 0 else (right, left)
            weight = min(3.0, abs(delta))
            total += weight
            if rank.get(preferred, fallback) < rank.get(other, fallback):
                correct += weight
    return correct / total if total > 0 else 0.0


def _candidate_utility(
    item_id: str,
    labels: dict[str, int],
    satisfaction_labels: dict[str, int],
    evidence_labels: dict[str, int],
    violation_set: set[str],
    candidate_types: dict[str, str],
) -> float:
    weights = _candidate_utility_weights()
    return (
        3.0 * weights["label"] * float(labels.get(item_id, 0))
        + 1.2 * weights["reqsat"] * float(satisfaction_labels.get(item_id, labels.get(item_id, 0)))
        + 0.8 * weights["evidence"] * float(evidence_labels.get(item_id, 0))
        - 2.0 * weights["violation"] * float(item_id in violation_set)
        + weights["candidate_type"] * _candidate_type_bonus(candidate_types.get(item_id, ""))
    )


def _candidate_type_bonus(candidate_type: str) -> float:
    if candidate_type == "strong_positive":
        return 0.4
    if candidate_type == "soft_positive":
        return 0.1
    if candidate_type == "constraint_violation":
        return -0.8
    if candidate_type == "missing_evidence":
        return -0.2
    if candidate_type == "wrong_vertical":
        return -0.4
    return 0.0
