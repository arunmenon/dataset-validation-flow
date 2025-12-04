"""
Example worker wiring:
- Loads external config/env (datasets, rubrics, personas).
- Builds storage/queue adapters.
- Builds validators (schema, rules, dedup, rubric judge, jury).
- Processes a single job payload.

This is illustrative; adjust for your runtime (async NATS, real schema/rules).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

from validation.adapters.queue import make_queue_adapter
from validation.adapters.storage import make_storage_adapter
from validation.core.config_loader import ConfigLoader
from validation.core.decision import finalize_decision
from validation.core.personas import PersonaLoader, build_judge_client
from validation.core.pipeline import ValidationPipeline
from validation.core.shutdown import register_persist_on_shutdown
from validation.core.templates import PromptTemplateLoader
from validation.dedup.index_client import DedupClient
from validation.metrics.recorder import MetricsRecorder
from validation.validators.dedup_validator import DedupValidator
from validation.validators.jury_validator import JuryValidator
from validation.validators.rules_validator import RulesValidator
from validation.validators.rubric_llm_validator import RubricLLMValidator
from validation.validators.schema_validator import SchemaValidator


def build_pipeline(
    dataset_cfg,
    config_loader: ConfigLoader,
    persona_loader: PersonaLoader,
    template_loader: PromptTemplateLoader,
    metrics_cb=None,
):
    validators = []

    if "schema" in dataset_cfg.validators:
        validators.append(SchemaValidator())

    if "rules" in dataset_cfg.validators:
        validators.append(RulesValidator())

    if "dedup" in dataset_cfg.validators:
        dedup_client = DedupClient(
            dim=16,  # replace with your embedding dim
            index_path="data/dedup/faiss.index",
            index_description="Flat",
            metric="cosine",
            threshold=0.98,
            top_k=5,
            embed_fn=None,  # set your embedder
        )
        validators.append(DedupValidator(client=dedup_client))

    if "rubric_llm" in dataset_cfg.validators and dataset_cfg.judge_persona:
        persona = persona_loader.get(dataset_cfg.judge_persona)
        judge = build_judge_client(persona, template_loader, metrics_cb=metrics_cb)
        validators.append(RubricLLMValidator(judge_client=judge, config_loader=config_loader, metrics_cb=metrics_cb))

    if "jury" in dataset_cfg.validators and dataset_cfg.jury_personas:
        judges = [build_judge_client(persona_loader.get(name), template_loader, metrics_cb=metrics_cb) for name in dataset_cfg.jury_personas]
        validators.append(
            JuryValidator(
                judges=judges,
                config_loader=config_loader,
                score_band=dataset_cfg.jury_score_band,
                metrics_cb=metrics_cb,
            )
        )

    pipeline = ValidationPipeline(validators)
    register_persist_on_shutdown(validators)
    return pipeline


def process_job(job: Dict[str, Any], config_loader: ConfigLoader, persona_loader: PersonaLoader, template_loader: PromptTemplateLoader):
    dataset_name = job["dataset"]
    uri = job["uri"]
    dataset_cfg = config_loader.get_dataset(dataset_name)

    metrics_recorder = MetricsRecorder()
    metrics_cb = metrics_recorder.callback()

    pipeline = build_pipeline(dataset_cfg, config_loader, persona_loader, template_loader, metrics_cb=metrics_cb)

    storage_cfg = job.get("storage", {"backend": "local"})
    storage = make_storage_adapter(storage_cfg)

    # Reader: replace with streaming JSONL/Parquet as needed.
    examples: List[dict] = []
    for line in storage.open_reader(uri):
        try:
            import json
            examples.append(json.loads(line))
        except Exception:
            continue

    batch = examples  # simplify; real worker would batch
    enriched = pipeline.run_batch(batch)
    policy = dataset_cfg.decision_policy
    for ex in enriched:
        decision = finalize_decision(ex, policy)
        ex["final_decision"] = decision
    pipeline.persist_validators()
    return enriched


def main():
    datasets_path = Path(os.getenv("DATASETS_PATH", "config/datasets.yaml"))
    rubrics_dir = Path(os.getenv("RUBRICS_DIR", "config/rubrics"))
    personas_path = Path(os.getenv("PERSONAS_PATH", "config/personas.yaml"))
    prompts_dir = Path(os.getenv("PROMPTS_DIR", "validation/prompts"))

    config_loader = ConfigLoader(datasets_path=datasets_path, rubrics_dir=rubrics_dir)
    persona_loader = PersonaLoader(personas_path)
    template_loader = PromptTemplateLoader(prompts_dir)

    # Example job payload
    job = {"dataset": "intent_v1", "uri": "data/examples.jsonl", "storage": {"backend": "local"}}
    results = process_job(job, config_loader, persona_loader, template_loader)
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
