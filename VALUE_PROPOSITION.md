# Value Proposition

- **Generic, task-agnostic**: Per-task rubrics and templates; personas choose model + style; same pipeline works for intent, QA, extraction, code.
- **Quality controls layered**: Schema/rules → exact + semantic dedup → rubric judge → jury for gray-band cases → task plugins → decision with confidence buckets.
- **LLM-as-critic with governance**: Rubric-driven prompts, retries/backoff, metrics, and disagreement tracking; easy to tune thresholds and personas via config.
- **Dedup that scales**: Exact hashes in Postgres; semantic FAISS index persisted on disk; incremental add/search to catch intra-batch dupes; ready to swap to IVF/HNSW or vector service later.
- **Ops-friendly**: venv + systemd on a single VM; structured logging and optional Postgres metrics sink; shutdown persistence to avoid state loss.
- **Config-first**: External YAML for datasets, rubrics, and personas; template library to standardize judge prompts; defaults in-repo but overridable via env.
- **Extendable**: Add storage/queue adapters (Redis/NATS, local/GCS), custom validators (classification consistency, extraction format, code compile), and richer metrics or Prometheus without changing core contracts.
