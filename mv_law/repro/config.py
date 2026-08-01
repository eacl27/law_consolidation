from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mv_law.repro.routing import ModelRouteSpec


class ReviewerPaths(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    application_manifest: str = "../data/application.json"
    evaluation_manifest: str = "../data/evaluation.json"
    lag_manifest: str = "../data/lag.json"
    provider_profiles: str = "deepinfra.yaml"


class ReviewerRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_reviewer_config_v1"]
    jobs: int = Field(default=8, gt=0)
    plan_path_concurrency: int = Field(default=2, gt=0)
    response_protocol: Literal["bounded_structured_16k_v1"] = (
        "bounded_structured_16k_v1"
    )
    scoring_protocol: Literal["legacy_v6_batch_attribution"] = (
        "legacy_v6_batch_attribution"
    )
    paths: ReviewerPaths = Field(default_factory=ReviewerPaths)
    models: tuple[ModelRouteSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_models(self) -> ReviewerRunConfig:
        aliases = [model.alias for model in self.models]
        profiles = [model.profile for model in self.models]
        if len(aliases) != len(set(aliases)):
            raise ValueError("reviewer model aliases must be unique")
        if len(profiles) != len(set(profiles)):
            raise ValueError(
                "each mixed-run model must use a distinct provider profile"
            )
        return self


class ResolvedReviewerRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    source_path: Path
    config: ReviewerRunConfig
    application_manifest: Path
    evaluation_manifest: Path
    lag_manifest: Path
    provider_profiles: Path


def load_reviewer_config(path: Path) -> ResolvedReviewerRunConfig:
    source_path = path.resolve()
    if source_path.is_symlink() or not source_path.is_file():
        raise FileNotFoundError(source_path)
    with source_path.open("rb") as handle:
        raw = tomllib.load(handle)
    config = ReviewerRunConfig.model_validate(raw)
    base = source_path.parent
    return ResolvedReviewerRunConfig(
        source_path=source_path,
        config=config,
        application_manifest=_resolve_relative(base, config.paths.application_manifest),
        evaluation_manifest=_resolve_relative(base, config.paths.evaluation_manifest),
        lag_manifest=_resolve_relative(base, config.paths.lag_manifest),
        provider_profiles=_resolve_relative(base, config.paths.provider_profiles),
    )


def _resolve_relative(base: Path, raw: str) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        raise ValueError("reviewer configuration paths must be relative")
    # Normalize lexically without touching the target. In particular, loading
    # an application config must not stat withheld evaluation or lag inputs.
    resolved = Path(os.path.abspath(base / candidate))
    try:
        resolved.relative_to(base.parent.resolve())
    except ValueError as exc:
        raise ValueError(f"configured path escapes the repository: {raw}") from exc
    return resolved


__all__ = [
    "ResolvedReviewerRunConfig",
    "ReviewerPaths",
    "ReviewerRunConfig",
    "load_reviewer_config",
]
