"""Agreement and confidence utilities."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Optional, Sequence, Tuple

from validation.core.rubrics import DatasetDecisionPolicy


def majority_vote(verdicts: Sequence[str]) -> Tuple[str, float]:
    """
    Return majority verdict and agreement ratio (votes for winner / total).
    """
    if not verdicts:
        return "review", 0.0
    counts = Counter([v or "review" for v in verdicts])
    winner, votes = counts.most_common(1)[0]
    return winner, votes / len(verdicts)


def score_disagreement(scores: Sequence[float]) -> float:
    """Simple spread metric for disagreement."""
    if not scores:
        return 0.0
    return max(scores) - min(scores)


def confidence_bucket(
    *,
    score: float,
    disagreement: float,
    policy: DatasetDecisionPolicy,
) -> str:
    """
    Bucket confidence into high/medium/low using score and disagreement.
    """
    if score >= policy.min_keep_score and disagreement < policy.disagreement_low:
        return "high"
    if score < policy.min_review_score or disagreement >= policy.disagreement_high:
        return "low"
    return "medium"

