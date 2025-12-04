"""Multi-judge validator for agreement/disagreement analysis."""

from __future__ import annotations

from typing import List, Optional, Sequence

from validation.core.agreement import majority_vote, score_disagreement
from validation.core.config_loader import ConfigLoader
from validation.core.rubrics import RubricConfig
from validation.llm.litellm_client import LitellmJudgeClient
from validation.validators.base import BatchValidator, ValidationResult


class JuryValidator(BatchValidator):
    id = "jury"
    cost = "expensive"

    def __init__(
        self,
        *,
        judges: Sequence[LitellmJudgeClient],
        config_loader: ConfigLoader,
        score_band: Optional[tuple[float, float]] = None,
        metrics_cb: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> None:
        self.judges = list(judges)
        self.config_loader = config_loader
        self.score_band = score_band
        self.metrics_cb = metrics_cb

    def validate_batch(self, examples: List[dict]) -> List[ValidationResult]:
        results: List[ValidationResult] = []
        for ex in examples:
            rubric_res = ex.get("validation", {}).get("rubric_llm", {})
            score = float(rubric_res.get("overall_score") or 0.0)
            if self.score_band and not (self.score_band[0] <= score <= self.score_band[1]):
                results.append({"skipped": True})
                continue
            task_type = ex.get("task_type") or "generic"
            rubric = self.config_loader.get_rubric(task_type)
            judged = self._run_judges(ex, rubric)
            verdicts = [j.get("verdict", "review") for j in judged]
            scores = [float(j.get("overall_score", 0.0)) for j in judged]
            final_verdict, agreement_ratio = majority_vote(verdicts)
            disagreement = score_disagreement(scores)
            final_score = sum(scores) / len(scores) if scores else 0.0
            result = {
                "judges": judged,
                "final_verdict": final_verdict,
                "final_score": final_score,
                "agreement_ratio": agreement_ratio,
                "disagreement": disagreement,
            }
            if self.metrics_cb:
                try:
                    self.metrics_cb(
                        {
                            "validator": self.id,
                            "task_type": task_type,
                            "final_verdict": final_verdict,
                            "final_score": final_score,
                            "agreement_ratio": agreement_ratio,
                            "disagreement": disagreement,
                            "judges": len(judged),
                        }
                    )
                except Exception:
                    pass
            results.append(result)
        return results

    def _run_judges(self, example: dict, rubric: RubricConfig) -> List[ValidationResult]:
        judged: List[ValidationResult] = []
        for judge in self.judges:
            res = judge.score_one(example, rubric)
            judged.append(res)
        return judged
