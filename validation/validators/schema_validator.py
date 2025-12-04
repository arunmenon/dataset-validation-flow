"""Schema validator stub using pydantic for required fields."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, ValidationError, Field

from validation.validators.base import BatchValidator, ValidationResult


class ExampleSchema(BaseModel):
    id: str
    dataset: str
    task_type: str
    input: dict = Field(default_factory=dict)
    output: dict = Field(default_factory=dict)


class SchemaValidator(BatchValidator):
    id = "schema"
    cost = "cheap"

    def validate_batch(self, examples: List[dict]) -> List[ValidationResult]:
        results: List[ValidationResult] = []
        for ex in examples:
            try:
                ExampleSchema(**ex)
                results.append({"ok": True, "hard_fail": False})
            except ValidationError as ve:
                results.append({"ok": False, "hard_fail": True, "error": str(ve)})
        return results

