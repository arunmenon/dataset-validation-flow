"""
Rubric-based LLM validator using litellm-backed judge client.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List, Optional

from validation.core.config_loader import ConfigLoader
from validation.core.rubrics import RubricConfig
from validation.llm.litellm_client import LitellmJudgeClient
from validation.validators.base import BatchValidator, ValidationResult


class RubricLLMValidator(BatchValidator):
    id = "rubric_llm"
    cost = "expensive"

    def __init__(
        self,
        *,
        judge_client: LitellmJudgeClient,
        config_loader: ConfigLoader,
        metrics_cb: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> None:
        self.judge_client = judge_client
        self.config_loader = config_loader
        self.metrics_cb = metrics_cb

    def validate_batch(self, examples: List[dict]) -> List[ValidationResult]:
        grouped: Dict[str, List[int]] = defaultdict(list)
        for idx, ex in enumerate(examples):
            task_type = ex.get("task_type") or "generic"
            grouped[task_type].append(idx)

        results: List[ValidationResult] = [dict() for _ in examples]
        for task_type, indices in grouped.items():
            rubric = self.config_loader.get_rubric(task_type)
            batch = [examples[i] for i in indices]
            judged = self.judge_client.score_batch(batch, rubric)
            for local_idx, global_idx in enumerate(indices):
                res = judged[local_idx]
                if self.metrics_cb:
                    try:
                        self.metrics_cb(
                            {
                                "validator": self.id,
                                "task_type": task_type,
                                "overall_score": res.get("overall_score"),
                                "verdict": res.get("verdict"),
                                "latency_seconds": res.get("_raw_metrics", {}).get("latency_seconds"),
                                "attempt": res.get("_raw_metrics", {}).get("attempt"),
                                "model": res.get("model"),
                            }
                        )
                    except Exception:
                        pass
                results[global_idx] = res
        return results
