"""Simple validation pipeline runner."""

from __future__ import annotations

from typing import Dict, List, Sequence

from validation.validators.base import BatchValidator


class ValidationPipeline:
    """
    Executes validators in order and attaches their results to each example.
    """

    def __init__(self, validators: Sequence[BatchValidator]) -> None:
        self.validators = list(validators)

    def run_batch(self, examples: List[dict]) -> List[dict]:
        if not examples:
            return examples

        for validator in self.validators:
            results = validator.validate_batch(examples)
            if len(results) != len(examples):
                raise ValueError(
                    f"Validator {validator.id} returned {len(results)} results for {len(examples)} examples"
                )
            for ex, res in zip(examples, results):
                validation: Dict[str, dict] = ex.setdefault("validation", {})
                validation[validator.id] = res
        return examples

    def persist_validators(self) -> None:
        """Call `persist()` on validators that expose it."""
        for validator in self.validators:
            persist_fn = getattr(validator, "persist", None)
            if callable(persist_fn):
                persist_fn()

