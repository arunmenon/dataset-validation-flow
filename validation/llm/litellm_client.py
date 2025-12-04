"""Litellm-based judge client for rubric scoring."""

from __future__ import annotations

import json
import time
from typing import Callable, Dict, List, Optional, Sequence

import litellm

from validation.core.rubrics import RubricConfig
from validation.core.templates import PromptTemplateLoader


class LitellmJudgeClient:
    """
    Thin wrapper around litellm to score examples against a rubric.
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        system_prompt: str | None = None,
        max_retries: int = 3,
        backoff_base: float = 1.0,
        metrics_cb: Optional[Callable[[Dict[str, object]], None]] = None,
        template_loader: Optional[PromptTemplateLoader] = None,
        template_name: Optional[str] = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or "You are a strict data quality judge. Respond with JSON only."
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.metrics_cb = metrics_cb
        self.template_loader = template_loader
        self.template_name = template_name

    def score_batch(self, examples: Sequence[dict], rubric: RubricConfig) -> List[Dict[str, object]]:
        return [self.score_one(ex, rubric) for ex in examples]

    def score_one(self, example: dict, rubric: RubricConfig) -> Dict[str, object]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self._build_user_prompt(example, rubric)},
        ]
        attempt = 0
        start = time.time()
        last_error: Optional[Exception] = None
        while attempt < self.max_retries:
            try:
                resp = litellm.completion(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                latency = time.time() - start
                content = resp.choices[0].message["content"]  # type: ignore[index]
                parsed = self._parse_response(content, rubric)
                parsed["model"] = self.model
                usage = getattr(resp, "usage", None)
                metrics = {
                    "model": self.model,
                    "latency_seconds": latency,
                    "tokens_prompt": getattr(usage, "prompt_tokens", None),
                    "tokens_completion": getattr(usage, "completion_tokens", None),
                    "overall_score": parsed.get("overall_score"),
                    "verdict": parsed.get("verdict"),
                    "attempt": attempt + 1,
                }
                if self.metrics_cb:
                    try:
                        self.metrics_cb(metrics)
                    except Exception:
                        pass
                parsed["_raw_metrics"] = metrics
                return parsed
            except Exception as exc:  # broad: litellm errors vary
                last_error = exc
                attempt += 1
                if attempt >= self.max_retries:
                    break
                time.sleep(self.backoff_base * (2 ** (attempt - 1)))
        # Fallback on failure
        return {
            "dimensions": {},
            "overall_score": 0.0,
            "verdict": "review",
            "notes": f"Judge call failed: {last_error}",
            "model": self.model,
        }

    def _build_user_prompt(self, example: dict, rubric: RubricConfig) -> str:
        dims_block = "\n".join(
            [
                f"- {name} (weight {dim.weight}): {dim.description}"
                for name, dim in rubric.dimensions.items()
            ]
        )
        variables = {
            "task_type": rubric.task_type,
            "dimensions_block": dims_block,
            "scale_min": rubric.scale_min,
            "scale_max": rubric.scale_max,
            "threshold_keep": rubric.thresholds.keep_min,
            "threshold_review": rubric.thresholds.review_min,
            "input_prompt": example.get("input", {}).get("prompt", ""),
            "context_json": json.dumps(example.get("input", {}).get("context", {})),
            "output_text": example.get("output", {}).get("primary", ""),
            "annotations_json": json.dumps(example.get("output", {}).get("annotations", {})),
        }
        if self.template_loader and self.template_name:
            return self.template_loader.render(self.template_name, variables)

        # Fallback simple prompt if no template provided.
        prompt_lines = [
            "Evaluate the following example against the rubric dimensions.",
            f"Task type: {variables['task_type']}",
            "Rubric dimensions:",
            dims_block,
            f"Score scale: {variables['scale_min']} to {variables['scale_max']}.",
            "Return JSON with keys: dimensions (per-dimension score and justification), overall_score (float), verdict (keep/review/drop), notes.",
            "---",
            f"Input prompt: {variables['input_prompt']}",
            f"Context: {variables['context_json']}",
            f"Output: {variables['output_text']}",
            f"Annotations: {variables['annotations_json']}",
        ]
        return "\n".join(prompt_lines)

    def _parse_response(self, content: str, rubric: RubricConfig) -> Dict[str, object]:
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return {
                "dimensions": {},
                "overall_score": 0.0,
                "verdict": "review",
                "notes": "Could not parse judge JSON.",
            }
        # Ensure required fields with fallbacks.
        return {
            "dimensions": data.get("dimensions", {}),
            "overall_score": float(data.get("overall_score", 0.0)),
            "verdict": data.get("verdict", "review"),
            "notes": data.get("notes", ""),
        }
