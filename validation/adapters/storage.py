"""Storage adapters (local, GCS stub)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable


class StorageAdapter:
    """Minimal storage interface for reading/writing text/binary."""

    def open_reader(self, uri: str) -> Iterable[str]:
        raise NotImplementedError

    def write_lines(self, uri: str, lines: Iterable[str]) -> None:
        raise NotImplementedError


class LocalStorageAdapter(StorageAdapter):
    def __init__(self, base_path: str = ".") -> None:
        self.base_path = Path(base_path)

    def _resolve(self, uri: str) -> Path:
        p = Path(uri)
        if not p.is_absolute():
            p = self.base_path / p
        return p

    def open_reader(self, uri: str) -> Iterable[str]:
        path = self._resolve(uri)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                yield line.rstrip("\n")

    def write_lines(self, uri: str, lines: Iterable[str]) -> None:
        path = self._resolve(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for line in lines:
                f.write(line.rstrip("\n") + "\n")


class GCSStorageAdapter(StorageAdapter):
    """
    GCS adapter stub; requires google-cloud-storage.
    URI must be gs://bucket/path
    """

    def __init__(self, bucket: str, client=None) -> None:
        if client is None:
            from google.cloud import storage  # type: ignore

            client = storage.Client()
        self.client = client
        self.bucket = client.bucket(bucket)

    def open_reader(self, uri: str) -> Iterable[str]:
        blob = self._blob_from_uri(uri)
        content = blob.download_as_text()
        for line in content.splitlines():
            yield line

    def write_lines(self, uri: str, lines: Iterable[str]) -> None:
        blob = self._blob_from_uri(uri)
        blob.upload_from_string("\n".join([l.rstrip("\n") for l in lines]))

    def _blob_from_uri(self, uri: str):
        if not uri.startswith("gs://"):
            raise ValueError("GCSStorageAdapter expects gs:// URI")
        parts = uri[5:].split("/", 1)
        bucket = parts[0]
        path = parts[1] if len(parts) > 1 else ""
        if bucket != self.bucket.name:
            raise ValueError(f"Configured for bucket {self.bucket.name}, got {bucket}")
        return self.bucket.blob(path)


def make_storage_adapter(cfg: Dict[str, Any]) -> StorageAdapter:
    backend = cfg.get("backend", "local")
    if backend == "local":
        return LocalStorageAdapter(base_path=cfg.get("base_path", "."))
    if backend == "gcs":
        bucket = cfg.get("bucket")
        if not bucket:
            raise ValueError("GCS backend requires bucket")
        return GCSStorageAdapter(bucket=bucket)
    raise ValueError(f"Unsupported storage backend: {backend}")

