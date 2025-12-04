# Dataset Validator (LLM Judge/Jury + Dedup)

Generic validation stack for synthetic/annotated datasets: schema/rules, exact + semantic dedup (FAISS), rubric-based LLM judge, optional multi-judge jury with disagreement/confidence buckets, task plugins, and decisioning. Runs on a single VM (venv + systemd, Postgres, Redis) and is container-ready later.

## Layout
- `validation/core`: pipeline runner, decision logic, config loaders (datasets/rubrics/personas), prompt templates loader, shutdown hooks.
- `validation/validators`: dedup, rubric judge, jury; base protocol.
- `validation/dedup`: FAISS-backed semantic dedup client.
- `validation/llm`: litellm-backed judge client (retries, metrics).
- `validation/metrics`: recorder (logs + optional Postgres insert).
- `validation/prompts`: prompt template library (strict JSON, CoT, comparative, QA, extraction, code).
- `validation/adapters`: storage (local/GCS stub) and queue (Redis RQ, NATS stub) adapters.
- `config/`: sample datasets.yaml, personas.yaml, rubrics/ per task-type.
- `validation/run_dedup_pipeline.py`: toy wiring demo (hash embedder).

## Config (external preferred)
1) Set env to point to your configs:
   - `VALIDATION_CONFIG_PATH` (optional umbrella) or
   - `DATASETS_PATH=/etc/validation/datasets.yaml`
   - `RUBRICS_DIR=/etc/validation/rubrics`
   - `PERSONAS_PATH=/etc/validation/personas.yaml`
2) If unset, defaults fall back to `config/datasets.yaml`, `config/rubrics/`, `config/personas.yaml`.

## Rubrics
- One YAML per task-type under `rubrics/` (see `config/rubrics/*.yaml`).
- Loaded via `ConfigLoader.get_rubric(task_type)`.

## Personas & Templates
- Personas in `personas.yaml` map to `{model, system_prompt, template, temperature, ...}`.
- Templates live in `validation/prompts/*.txt`; select via persona `template`.
- Use `PromptTemplateLoader` to render templates into the judge prompt.

## Judge/Jury wiring (example)
```python
from pathlib import Path
from validation.core.config_loader import ConfigLoader
from validation.core.personas import PersonaLoader, build_judge_client
from validation.core.templates import PromptTemplateLoader
from validation.validators.rubric_llm_validator import RubricLLMValidator
from validation.validators.jury_validator import JuryValidator

loader = ConfigLoader(
    datasets_path=Path("config/datasets.yaml"),
    rubrics_dir=Path("config/rubrics"),
)
persona_loader = PersonaLoader(Path("config/personas.yaml"))
tpl_loader = PromptTemplateLoader(Path("validation/prompts"))

persona = persona_loader.get("strict_intent")
judge = build_judge_client(persona, tpl_loader)
rubric_validator = RubricLLMValidator(judge_client=judge, config_loader=loader)

jury_personas = [persona_loader.get("strict_intent"), persona_loader.get("diverse_intent")]
judges = [build_judge_client(p, tpl_loader) for p in jury_personas]
jury_validator = JuryValidator(judges=judges, config_loader=loader, score_band=(3.0, 3.8))
```

## Dedup wiring (semantic)
```python
from validation.dedup.index_client import DedupClient
from validation.validators.dedup_validator import DedupValidator

client = DedupClient(
    dim=768,
    index_path="data/dedup/faiss.index",
    index_description="Flat",
    metric="cosine",
    threshold=0.98,
    top_k=5,
    embed_fn=your_embedding_fn,
)
dedup_validator = DedupValidator(client=client)
```

## Pipeline usage
- Create validators per dataset config (schema/rules not included here; add them).
- Run batches with `ValidationPipeline([...]).run_batch(batch)`.
- After batch/interval/shutdown, call `persist_validators()` or register `register_persist_on_shutdown` to flush FAISS state.
- Use `finalize_decision(example, dataset_policy)` to set `verdict/score/weight/confidence_bucket`.

## Metrics
- `LitellmJudgeClient` and validators accept `metrics_cb`.
- `MetricsRecorder` can log + insert into Postgres (`llm_metrics` table; see recorder comments for DDL).

## Not included (wire yourself)
- Queue/storage adapters are provided as thin wrappers; wire them in your API/worker (`validation/adapters/queue.py`, `validation/adapters/storage.py`). NATS is a stub; add connect/loop handling as needed.
- Schema/rules validators included as simple stubs; extend them for your domains.

## Running a toy demo
- Install deps: `pip install -r requirements.txt`
- Run: `python validation/run_dedup_pipeline.py` (uses hash-based embedding demo).

## Tests
- Quick checks (unittest):
  - `python -m unittest tests/test_templates.py`
  - `python -m unittest tests/test_config_loader.py`
  - `python -m unittest tests/test_dedup_utils.py`

## Env hints for systemd
```
VALIDATION_CONFIG_PATH=/etc/validation/config.yaml
DATASETS_PATH=/etc/validation/datasets.yaml
RUBRICS_DIR=/etc/validation/rubrics
PERSONAS_PATH=/etc/validation/personas.yaml
```
