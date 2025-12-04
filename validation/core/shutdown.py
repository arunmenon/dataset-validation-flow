"""Graceful shutdown hooks for validator persistence."""

from __future__ import annotations

import signal
import threading
from typing import Iterable

from validation.validators.base import BatchValidator


def register_persist_on_shutdown(validators: Iterable[BatchValidator]) -> None:
    """
    Register SIGINT/SIGTERM handlers that call `persist()` on validators if present.
    """

    persistable = [v for v in validators if callable(getattr(v, "persist", None))]
    if not persistable:
        return

    lock = threading.Lock()
    triggered = {"done": False}

    def _handler(signum, frame) -> None:  # type: ignore[override]
        with lock:
            if triggered["done"]:
                return
            triggered["done"] = True
        for validator in persistable:
            try:
                validator.persist()  # type: ignore[attr-defined]
            except Exception:
                # Avoid crashing on shutdown; rely on logs for diagnostics.
                pass

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handler)

