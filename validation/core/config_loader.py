"""Config loader for datasets and rubrics."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from validation.core.rubrics import DatasetDecisionPolicy, RubricConfig


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    task_type: str
    validators: list[str]
    batch_size: int
    jury_score_band: Optional[tuple[float, float]]
    decision_policy: DatasetDecisionPolicy
    judge_persona: Optional[str] = None
    jury_personas: Optional[list[str]] = None


class ConfigLoader:
    """Loads dataset configs and task rubrics from YAML."""

    def __init__(self, datasets_path: Path, rubrics_dir: Path):
        self.datasets_path = datasets_path
        self.rubrics_dir = rubrics_dir

    @lru_cache(maxsize=None)
    def get_dataset(self, dataset_name: str) -> DatasetConfig:
        data = yaml.safe_load(self.datasets_path.read_text())
        datasets = data.get("datasets", {})
        if dataset_name not in datasets:
            raise KeyError(f"dataset {dataset_name} not found in {self.datasets_path}")
        cfg: Dict[str, Any] = datasets[dataset_name]
        policy = cfg.get("decision_policy", {})
        jury_band = cfg.get("jury_score_band")
        return DatasetConfig(
            name=dataset_name,
            task_type=cfg.get("task_type", "generic"),
            validators=cfg.get("validators", []),
            batch_size=int(cfg.get("batch_size", 256)),
            jury_score_band=tuple(jury_band) if jury_band else None,
            decision_policy=DatasetDecisionPolicy(
                min_keep_score=float(policy.get("min_keep_score", policy.get("keep_min", 3.8))),
                min_review_score=float(policy.get("min_review_score", policy.get("review_min", 3.0))),
                disagreement_low=float(policy.get("disagreement_low", 0.5)),
                disagreement_high=float(policy.get("disagreement_high", 1.5)),
            ),
            judge_persona=cfg.get("judge_persona"),
            jury_personas=cfg.get("jury_personas"),
        )

    @lru_cache(maxsize=None)
    def get_rubric(self, task_type: str) -> RubricConfig:
        path = self.rubrics_dir / f"{task_type}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"rubric for task_type {task_type} not found at {path}")
        return RubricConfig.from_file(path)
