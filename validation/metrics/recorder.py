"""
Metrics recorder for judge/jury validators.

Use as:
    recorder = MetricsRecorder(pg_dsn="postgresql://user:pass@host/db", table="llm_metrics")
    metrics_cb = recorder.callback()
    # pass metrics_cb into LitellmJudgeClient / RubricLLMValidator / JuryValidator

If `pg_dsn` is omitted, metrics are only logged. psycopg2 is optional; Postgres
writing is skipped if the library is unavailable.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("validation.metrics")

try:
    import psycopg2  # type: ignore
    import psycopg2.extras  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    psycopg2 = None  # type: ignore


class MetricsRecorder:
    def __init__(self, *, pg_dsn: Optional[str] = None, table: str = "llm_metrics") -> None:
        self.pg_dsn = pg_dsn
        self.table = table

    def callback(self) -> Callable[[Dict[str, object]], None]:
        return self.record

    def record(self, data: Dict[str, object]) -> None:
        payload = {**data, "timestamp": datetime.utcnow().isoformat() + "Z"}
        self._log(payload)
        self._write_pg(payload)

    def _log(self, payload: Dict[str, object]) -> None:
        try:
            logger.info("llm_metrics", extra={"metrics": payload})
        except Exception:
            pass

    def _write_pg(self, payload: Dict[str, object]) -> None:
        if not self.pg_dsn or psycopg2 is None:
            return
        try:
            conn = psycopg2.connect(self.pg_dsn)
            conn.autocommit = True
            cols = [
                "timestamp",
                "validator",
                "task_type",
                "model",
                "verdict",
                "overall_score",
                "latency_seconds",
                "tokens_prompt",
                "tokens_completion",
                "agreement_ratio",
                "disagreement",
                "attempt",
                "judges",
                "extra",
            ]
            values = {
                "timestamp": payload.get("timestamp"),
                "validator": payload.get("validator"),
                "task_type": payload.get("task_type"),
                "model": payload.get("model"),
                "verdict": payload.get("verdict"),
                "overall_score": payload.get("overall_score"),
                "latency_seconds": payload.get("latency_seconds"),
                "tokens_prompt": payload.get("tokens_prompt"),
                "tokens_completion": payload.get("tokens_completion"),
                "agreement_ratio": payload.get("agreement_ratio"),
                "disagreement": payload.get("disagreement"),
                "attempt": payload.get("attempt"),
                "judges": payload.get("judges"),
                "extra": {k: v for k, v in payload.items() if k not in cols},
            }
            placeholders = ", ".join(["%({})s".format(c) for c in cols])
            columns_sql = ", ".join(cols)
            sql = f"INSERT INTO {self.table} ({columns_sql}) VALUES ({placeholders})"
            with conn.cursor() as cur:
                cur.execute(sql, values)
            conn.close()
        except Exception:
            # Swallow to avoid breaking caller; rely on logs for diagnosis.
            pass


# Suggested DDL:
# CREATE TABLE llm_metrics (
#   id BIGSERIAL PRIMARY KEY,
#   timestamp TIMESTAMPTZ NOT NULL,
#   validator TEXT,
#   task_type TEXT,
#   model TEXT,
#   verdict TEXT,
#   overall_score DOUBLE PRECISION,
#   latency_seconds DOUBLE PRECISION,
#   tokens_prompt INT,
#   tokens_completion INT,
#   agreement_ratio DOUBLE PRECISION,
#   disagreement DOUBLE PRECISION,
#   attempt INT,
#   judges INT,
#   extra JSONB
# );

