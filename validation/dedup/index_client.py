"""
FAISS-backed semantic deduplication client.

Responsibilities:
- Load or build a FAISS index (Flat/HNSW/IVF, cosine or L2).
- Search embeddings for near-duplicates and optionally add new points.
- Persist both the FAISS index and a sidecar ID map to disk.

Usage (skeleton):
    client = DedupClient(
        dim=768,
        index_path="data/dedup/faiss.index",
        index_description="Flat",  # later: "IVF1024,HNSW32,Flat"
        metric="cosine",
        threshold=0.98,
        top_k=5,
        embed_fn=your_embedding_fn,
    )
    results = client.check_and_add_batch(texts=batch_texts, ids=batch_ids)
    client.persist()  # periodically / on shutdown

You must supply:
- An embedding function that returns np.ndarray[float32] with shape (N, dim).
- A stable storage path for the index (and its sidecar ID map).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import faiss  # type: ignore
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise RuntimeError("faiss is required for semantic deduplication") from exc


EmbeddingFn = Callable[[Sequence[str]], np.ndarray]
DuplicateResult = Dict[str, Any]


class DedupClient:
    """
    Thin wrapper around a FAISS IndexIDMap2 with a persistent ID map.

    Notes:
    - Accepts string or int IDs; strings are hashed to int64 and round-tripped
      via the sidecar ID map on disk.
    - Cosine similarity is implemented via inner product with L2-normalized
      vectors; L2 distance uses FAISS defaults.
    """

    def __init__(
        self,
        *,
        dim: int,
        index_path: Union[str, Path],
        index_description: str = "Flat",
        metric: str = "cosine",
        threshold: float = 0.98,
        top_k: int = 5,
        embed_fn: Optional[EmbeddingFn] = None,
        id_map_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.dim = dim
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.id_map_path = Path(id_map_path) if id_map_path else self.index_path.with_suffix(".ids.jsonl")
        self.index_description = index_description
        self.metric = metric.lower()
        self.threshold = threshold
        self.top_k = top_k
        self.embed_fn = embed_fn

        self._use_cosine = self.metric in {"cosine", "ip", "inner_product"}
        self._metric_type = faiss.METRIC_INNER_PRODUCT if self._use_cosine else faiss.METRIC_L2

        self._external_to_internal: Dict[str, int] = {}
        self._internal_to_external: Dict[int, str] = {}

        self.index = self._load_or_create_index()
        self._load_id_map()

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def check_and_add_batch(
        self,
        *,
        texts: Sequence[str],
        ids: Sequence[Union[str, int]],
        embeddings: Optional[np.ndarray] = None,
        add_if_not_duplicate: bool = True,
    ) -> List[DuplicateResult]:
        """
        For each example, return duplicate info and optionally add to the index.

        Returns a list of dicts:
            {
                "is_duplicate": bool,
                "duplicate_of": Optional[str],
                "similarity": Optional[float],
                "mode": "semantic",
                "hard_fail": bool,
            }
        """
        if len(texts) != len(ids):
            raise ValueError("texts and ids must have the same length")

        if embeddings is None:
            if not self.embed_fn:
                raise ValueError("embed_fn is required when embeddings are not provided")
            embeddings = self.embed_fn(texts)

        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.shape != (len(texts), self.dim):
            raise ValueError(f"embeddings must have shape {(len(texts), self.dim)}; got {emb.shape}")

        if self._use_cosine:
            faiss.normalize_L2(emb)

        distances, neighbor_ids = self._search(emb)

        results: List[DuplicateResult] = []
        add_indices: List[int] = []
        add_embeddings: List[np.ndarray] = []
        add_int_ids: List[int] = []

        for idx, external_id in enumerate(ids):
            int_id = self._to_internal_id(external_id, allow_create=add_if_not_duplicate)
            best_neighbor = int(neighbor_ids[idx][0]) if self.top_k > 0 else -1
            best_distance = float(distances[idx][0]) if self.top_k > 0 else -1.0

            duplicate_of = self._internal_to_external.get(best_neighbor)
            is_duplicate = best_neighbor != -1 and best_distance >= self.threshold

            results.append(
                {
                    "is_duplicate": is_duplicate,
                    "duplicate_of": duplicate_of,
                    "similarity": best_distance if is_duplicate else None,
                    "mode": "semantic",
                    "hard_fail": is_duplicate,
                }
            )

            if not is_duplicate and add_if_not_duplicate:
                add_indices.append(idx)
                add_embeddings.append(emb[idx])
                add_int_ids.append(int_id)

        if add_embeddings:
            to_add = np.stack(add_embeddings, axis=0)
            self.index.add_with_ids(to_add, np.asarray(add_int_ids, dtype=np.int64))

        return results

    def persist(self) -> None:
        """Flush index + ID map to disk."""
        faiss.write_index(self.index, str(self.index_path))
        self._save_id_map()

    # --------------------------------------------------------------------- #
    # Internals
    # --------------------------------------------------------------------- #
    def _load_or_create_index(self) -> faiss.Index:
        if self.index_path.exists():
            return faiss.read_index(str(self.index_path))

        base = faiss.index_factory(self.dim, self.index_description, metric_type=self._metric_type)
        return faiss.IndexIDMap2(base)

    def _search(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.index.ntotal == 0:
            # FAISS returns -1 IDs when index is empty; mirror that for clarity.
            n = embeddings.shape[0]
            return (
                np.full((n, self.top_k), -1.0, dtype=np.float32),
                np.full((n, self.top_k), -1, dtype=np.int64),
            )
        return self.index.search(embeddings, self.top_k)

    def _to_internal_id(self, external_id: Union[str, int], allow_create: bool) -> int:
        if isinstance(external_id, int):
            return external_id

        if external_id in self._external_to_internal:
            return self._external_to_internal[external_id]

        if not allow_create:
            raise ValueError(f"ID {external_id} missing from ID map and creation disabled")

        hashed = _stable_int_id(external_id)
        if hashed in self._internal_to_external and self._internal_to_external[hashed] != external_id:
            raise ValueError(f"Hash collision for ID {external_id}")

        self._external_to_internal[external_id] = hashed
        self._internal_to_external[hashed] = external_id
        return hashed

    def _load_id_map(self) -> None:
        if not self.id_map_path.exists():
            return

        with self.id_map_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                int_id = int(record["int_id"])
                ext_id = str(record["ext_id"])
                self._internal_to_external[int_id] = ext_id
                self._external_to_internal[ext_id] = int_id

    def _save_id_map(self) -> None:
        self.id_map_path.parent.mkdir(parents=True, exist_ok=True)
        with self.id_map_path.open("w", encoding="utf-8") as f:
            for int_id, ext_id in self._internal_to_external.items():
                f.write(json.dumps({"int_id": int_id, "ext_id": ext_id}) + "\n")


def _stable_int_id(value: str) -> int:
    """Deterministic int64 from a string ID using SHA-1 modulo 2**63."""
    digest = hashlib.sha1(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & 0x7FFFFFFFFFFFFFFF


__all__ = ["DedupClient", "EmbeddingFn", "DuplicateResult"]

