"""Prompt template loader."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional


class PromptTemplateLoader:
    """Loads text templates from a directory and renders with `.format(**vars)`."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    def render(self, name: str, variables: Dict[str, object]) -> str:
        path = self.base_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")
        template = path.read_text()
        return template.format(**variables)

