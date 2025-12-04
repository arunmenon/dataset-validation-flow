"""
Example pipeline wiring DedupValidator with shutdown persistence.

This uses a deterministic hash-based embedder for demonstration only.
Replace `hash_embed` with your real embedding function.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import List

import numpy as np

from validation.core.pipeline import ValidationPipeline
from validation.core.shutdown import register_persist_on_shutdown
from validation.dedup.index_client import DedupClient
from validation.validators.dedup_validator import DedupValidator


def hash_embed(texts: List[str]) -> np.ndarray:
    """Deterministic toy embeddings from text content."""
    dim = 16
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        digest = hashlib.sha1(text.encode("utf-8")).digest()
        # Take the first `dim` bytes and scale to floats.
        out[i] = np.frombuffer(digest[:dim], dtype=np.uint8).astype(np.float32)
    return out


def main() -> int:
    index_path = Path("data/dedup/faiss.index")
    client = DedupClient(
        dim=16,
        index_path=index_path,
        index_description="Flat",
        metric="cosine",
        threshold=0.98,
        top_k=3,
        embed_fn=hash_embed,
    )
    dedup_validator = DedupValidator(client=client, add_if_not_duplicate=True)

    pipeline = ValidationPipeline([dedup_validator])
    register_persist_on_shutdown(pipeline.validators)

    examples = [
        {"id": "ex-1", "input": {"prompt": "Hello"}, "output": {"primary": "World"}},
        {"id": "ex-2", "input": {"prompt": "Hello"}, "output": {"primary": "World"}},  # near-duplicate
        {"id": "ex-3", "input": {"prompt": "Hi"}, "output": {"primary": "There"}},
    ]

    enriched = pipeline.run_batch(examples)
    for ex in enriched:
        print(ex)

    # Persist at end of run; shutdown hooks also handle SIGINT/SIGTERM.
    pipeline.persist_validators()
    return 0


if __name__ == "__main__":
    sys.exit(main())

