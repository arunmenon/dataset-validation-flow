"""Persona loader and helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import yaml

from validation.core.templates import PromptTemplateLoader
from validation.llm.litellm_client import LitellmJudgeClient


@dataclass(frozen=True)
class PersonaConfig:
    name: str
    model: str
    system_prompt: str
    template_name: str
    temperature: float = 0.0
    max_tokens: int = 512
    max_retries: int = 3
    backoff_base: float = 1.0


class PersonaLoader:
    """Loads personas from a YAML file with top-level key `personas`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cache: Optional[Dict[str, PersonaConfig]] = None

    def get(self, name: str) -> PersonaConfig:
        personas = self._load()
        if name not in personas:
            raise KeyError(f"persona {name} not found in {self.path}")
        return personas[name]

    def _load(self) -> Dict[str, PersonaConfig]:
        if self._cache is not None:
            return self._cache
        data = yaml.safe_load(self.path.read_text()) or {}
        personas_raw = data.get("personas", {})
        personas: Dict[str, PersonaConfig] = {}
        for name, cfg in personas_raw.items():
            personas[name] = PersonaConfig(
                name=name,
                model=cfg["model"],
                system_prompt=cfg.get("system_prompt", "You are a strict grader. Respond with JSON only."),
                template_name=cfg.get("template", cfg.get("template_name", "strict_json_generic.txt")),
                temperature=float(cfg.get("temperature", 0.0)),
                max_tokens=int(cfg.get("max_tokens", 512)),
                max_retries=int(cfg.get("max_retries", 3)),
                backoff_base=float(cfg.get("backoff_base", 1.0)),
            )
        self._cache = personas
        return personas


def build_judge_client(
    persona: PersonaConfig,
    template_loader: PromptTemplateLoader,
    metrics_cb=None,
) -> LitellmJudgeClient:
    """Construct a LitellmJudgeClient from persona config."""
    return LitellmJudgeClient(
        model=persona.model,
        system_prompt=persona.system_prompt,
        temperature=persona.temperature,
        max_tokens=persona.max_tokens,
        max_retries=persona.max_retries,
        backoff_base=persona.backoff_base,
        metrics_cb=metrics_cb,
        template_loader=template_loader,
        template_name=persona.template_name,
    )

