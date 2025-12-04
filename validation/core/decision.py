"""Final decision logic with confidence buckets."""

from __future__ import annotations

from typing import Dict, Tuple

from validation.core.agreement import confidence_bucket
from validation.core.rubrics import DatasetDecisionPolicy


def finalize_decision(example: dict, policy: DatasetDecisionPolicy) -> Dict[str, object]:
    validation = example.get("validation", {})
    rubric = validation.get("rubric_llm", {}) or {}
    jury = validation.get("jury", {}) or {}

    score = float(jury.get("final_score") or rubric.get("overall_score") or 0.0)
    disagreement = float(jury.get("disagreement") or 0.0)
    verdict = _pick_verdict(score, rubric, jury, policy)
    weight = _score_to_weight(score, policy)
    bucket = confidence_bucket(score=score, disagreement=disagreement, policy=policy)

    return {
        "verdict": verdict,
        "quality_score": score,
        "weight": weight,
        "confidence_bucket": bucket,
        "disagreement": disagreement,
    }


def _pick_verdict(score: float, rubric: dict, jury: dict, policy: DatasetDecisionPolicy) -> str:
    if jury.get("final_verdict"):
        return jury["final_verdict"]
    if score >= policy.min_keep_score:
        return "keep"
    if score >= policy.min_review_score:
        return "review"
    return "drop"


def _score_to_weight(score: float, policy: DatasetDecisionPolicy) -> float:
    if score <= 0:
        return 0.0
    if score >= policy.min_keep_score:
        return 1.0
    if score <= policy.min_review_score:
        return 0.0
    span = policy.min_keep_score - policy.min_review_score
    return max(0.0, min(1.0, (score - policy.min_review_score) / span))

