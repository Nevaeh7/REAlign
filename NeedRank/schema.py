from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SatisfactionVector:
    final_relevance: float
    target_concept_match: float
    vertical_match: float
    state_constraint_satisfaction: float
    negative_constraint_violation: float
    usage_constraint_match: float
    fulfillment_match: float
    knowledge_relation_match: float
    evidence_coverage: float
    substitution_acceptability: float
    uncertainty: float
    reason_code: str


@dataclass
class RankedPrediction:
    group_id: str
    query_id: str
    query: str
    item_id: str
    title: str
    candidate_type: str
    label: int
    satisfaction_label: int
    violation_label: int
    evidence_label: int
    base_score: float
    score: float
    vector: SatisfactionVector
    metadata: dict[str, Any] | None = None
