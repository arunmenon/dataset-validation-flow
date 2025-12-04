"""Shared validator interfaces."""

from __future__ import annotations

from typing import Any, Dict, List, Protocol


ValidationResult = Dict[str, Any]


class BatchValidator(Protocol):
    """Contract for validators that run on batches of examples."""

    id: str  # unique identifier for config/metrics
    cost: str  # "cheap" | "medium" | "expensive"

    def validate_batch(self, examples: List[dict]) -> List[ValidationResult]:
        """Return one ValidationResult per example."""
        ...


__all__ = ["BatchValidator", "ValidationResult"]

