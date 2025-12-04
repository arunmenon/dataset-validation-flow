"""Rubric models and loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml
from pydantic import BaseModel, validator


class RubricDimension(BaseModel):
    weight: float
    description: str = ""


class RubricThresholds(BaseModel):
    keep_min: float
    review_min: float

    @validator("keep_min")
    def _keep_min_ge_review(cls, v, values):
        review_min = values.get("review_min", 0.0)
        if v < review_min:
            raise ValueError("keep_min must be >= review_min")
        return v


class RubricConfig(BaseModel):
    task_type: str
    dimensions: Dict[str, RubricDimension]
    scoring: Dict[str, Any]
    thresholds: RubricThresholds
    scale_min: float
    scale_max: float

    @validator("scale_max")
    def _scale_max_gt_min(cls, v, values):
        if v <= values.get("scale_min", 0):
            raise ValueError("scale_max must be greater than scale_min")
        return v

    @classmethod
    def from_file(cls, path: Path) -> "RubricConfig":
        data = yaml.safe_load(path.read_text())
        scoring = data.get("scoring", {})
        thresholds = scoring.get("thresholds", {})
        return cls(
            task_type=data["task_type"],
            dimensions=data["dimensions"],
            scoring=scoring,
            thresholds=RubricThresholds(
                keep_min=thresholds.get("keep_min", scoring.get("keep_min", 0)),
                review_min=thresholds.get("review_min", scoring.get("review_min", 0)),
            ),
            scale_min=scoring.get("scale_min", scoring.get("scale_minimum", 0)),
            scale_max=scoring.get("scale_max", scoring.get("scale_maximum", 5)),
        )


@dataclass(frozen=True)
class DatasetDecisionPolicy:
    min_keep_score: float
    min_review_score: float
    disagreement_low: float = 0.5
    disagreement_high: float = 1.5


__all__ = ["RubricConfig", "RubricDimension", "RubricThresholds", "DatasetDecisionPolicy"]
