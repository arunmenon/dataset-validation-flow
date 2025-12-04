"""Simple rules validator (lengths, banned phrases)."""

from __future__ import annotations

from typing import List, Optional, Sequence

from validation.validators.base import BatchValidator, ValidationResult


class RulesValidator(BatchValidator):
    id = "rules"
    cost = "cheap"

    def __init__(
        self,
        *,
        min_prompt_tokens: int = 1,
        min_answer_tokens: int = 1,
        max_prompt_tokens: Optional[int] = None,
        max_answer_tokens: Optional[int] = None,
        banned_phrases: Optional[Sequence[str]] = None,
        hard_fail_on_banned: bool = True,
    ) -> None:
        self.min_prompt_tokens = min_prompt_tokens
        self.min_answer_tokens = min_answer_tokens
        self.max_prompt_tokens = max_prompt_tokens
        self.max_answer_tokens = max_answer_tokens
        self.banned_phrases = tuple(banned_phrases or [])
        self.hard_fail_on_banned = hard_fail_on_banned

    def validate_batch(self, examples: List[dict]) -> List[ValidationResult]:
        results: List[ValidationResult] = []
        for ex in examples:
            prompt = str(ex.get("input", {}).get("prompt", ""))
            answer = str(ex.get("output", {}).get("primary", ""))
            issues = []

            if len(prompt.split()) < self.min_prompt_tokens:
                issues.append("short_prompt")
            if len(answer.split()) < self.min_answer_tokens:
                issues.append("short_answer")
            if self.max_prompt_tokens and len(prompt.split()) > self.max_prompt_tokens:
                issues.append("long_prompt")
            if self.max_answer_tokens and len(answer.split()) > self.max_answer_tokens:
                issues.append("long_answer")
            banned_hit = None
            for phrase in self.banned_phrases:
                if phrase.lower() in prompt.lower() or phrase.lower() in answer.lower():
                    banned_hit = phrase
                    issues.append(f"banned:{phrase}")
                    break

            hard_fail = bool(issues) and (self.hard_fail_on_banned or banned_hit is not None)
            results.append({"ok": not issues, "issues": issues, "hard_fail": hard_fail})
        return results

