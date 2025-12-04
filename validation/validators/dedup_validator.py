"""
DedupValidator wires semantic deduplication into the validation pipeline.

It relies on `DedupClient` (FAISS-backed) to search for near-duplicates and
adds non-duplicates to the index. Persist the index periodically or on shutdown
via `persist()`.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence

from validation.dedup.index_client import DedupClient, DuplicateResult
from validation.validators.base import BatchValidator, ValidationResult


def canonical_text(example: dict) -> str:
    """Build a canonical text representation for deduping."""
    prompt = str(example.get("input", {}).get("prompt", "")).strip()
    answer = str(example.get("output", {}).get("primary", "")).strip()
    return (prompt + "\n" + answer).strip()


def canonical_hash(text: str) -> str:
    """Stable SHA-256 hash of the canonical text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DedupValidator(BatchValidator):
    """
    Semantic deduplication validator.

    - Uses FAISS through DedupClient to flag near-duplicates.
    - Returns `hard_fail=True` when a duplicate is found.
    - Leaves persistence responsibility to caller via `persist()`.
    """

    id = "dedup"
    cost = "medium"

    def __init__(self, client: DedupClient, add_if_not_duplicate: bool = True) -> None:
        self.client = client
        self.add_if_not_duplicate = add_if_not_duplicate

    def validate_batch(self, examples: List[dict]) -> List[ValidationResult]:
        ids: List[str] = []
        texts: List[str] = []
        hashes: List[str] = []

        for ex in examples:
            ex_id = str(ex.get("id", ""))
            ids.append(ex_id)
            text = canonical_text(ex)
            texts.append(text)
            hashes.append(canonical_hash(text))

        semantic_results = self._semantic_check(texts=texts, ids=ids)

        results: List[ValidationResult] = []
        for dedup_res, h in zip(semantic_results, hashes):
            res: ValidationResult = {
                "mode": dedup_res.get("mode", "semantic"),
                "is_duplicate": dedup_res.get("is_duplicate", False),
                "duplicate_of": dedup_res.get("duplicate_of"),
                "similarity": dedup_res.get("similarity"),
                "hard_fail": dedup_res.get("hard_fail", False),
                "canonical_hash": h,
            }
            results.append(res)
        return results

    def persist(self) -> None:
        """Flush FAISS index and ID map to disk."""
        self.client.persist()

    def _semantic_check(self, *, texts: Sequence[str], ids: Sequence[str]) -> List[DuplicateResult]:
        return self.client.check_and_add_batch(
            texts=texts,
            ids=ids,
            add_if_not_duplicate=self.add_if_not_duplicate,
        )


__all__ = ["DedupValidator", "canonical_text", "canonical_hash"]

