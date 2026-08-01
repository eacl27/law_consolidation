from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


DEFAULT_APPLICATION_SCOPE_CONFIG_PATH = Path(__file__).with_name(
    "canonical_application_scope.yaml"
)


class CanonicalApplicationScopeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["canonical_application_scope_v1"] = "canonical_application_scope_v1"
    description: str | None = None
    exclude_toc_for_laws: list[str] = Field(default_factory=list)
    exclude_annexes: bool = False

    def include_toc_for_law(self, law: str | None) -> bool:
        law_key = (law or "").strip().lower()
        excluded = {entry.strip().lower() for entry in self.exclude_toc_for_laws}
        return law_key not in excluded


def load_canonical_application_scope_config(
    path: Path | None = None,
) -> CanonicalApplicationScopeConfig:
    config_path = path or DEFAULT_APPLICATION_SCOPE_CONFIG_PATH
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"canonical application scope config must be a mapping: {config_path}")
    return CanonicalApplicationScopeConfig.model_validate(payload)
