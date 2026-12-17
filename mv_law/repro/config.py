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
    # What stands at the two places of the pipeline that ask a model:
    # "staged_llm" is the model of the selected profile, "rule_applier" the
    # rule-based baseline (no model, no provider, no credential), "direct_edit"
    # the direct-editing baseline (no planning request, one rewrite request per
    # affected section, no reflection; needs ``dependency_planner = false``),
    # "prior_prompt" direct editing with the published application prompts of
    # the closest related work: whole sections as LotI XML, free-text replies
    # (mv_law/baselines/prior_prompt.py; needs ``dependency_planner = false``),
    # "closed_book" the memory control: direct editing without the amendment
    # text (mv_law/baselines/closed_book.py; same requirement),
    # "node_direct_edit" single-step node-level canonical direct editing: one
    # request per amendment unit returning minimal affected node edits, no
    # planning request and no reflection (mv_law/baselines/node_direct_edit.py;
    # needs ``dependency_planner = false``),
    # "node_direct_edit_val_retry" same as ``node_direct_edit`` with up to two
    # validation-triggered revisions on deterministic XML/structure validation
    # failure (still omitting planning, dependency batching, and verification).
    executor: Literal[
        "staged_llm",
        "rule_applier",
        "direct_edit",
        "node_direct_edit",
        "node_direct_edit_val_retry",
        "prior_prompt",
        "closed_book",
    ] = "staged_llm"
    # "oracle_targets" supplies the reviewed target keys of every unit to the
    # planner and to the rewrite step. Such a run reads the evaluation manifest
    # before its seal; contract, seal and score carry the label.
    information_condition: Literal["blind", "oracle_targets"] = "blind"
    # Only with "oracle_targets": what happens when a change touches a node
    # that is no reviewed target of the units of its transaction. "record"
    # writes the transaction to the trace and keeps the change. "enforce"
    # treats such a rewrite like every other failed check of the rewrite step
    # (the model is told and may correct it); a transaction that still changes
    # such a node is rolled back, and its units are not applied.
    given_targets_check: Literal["off", "record", "enforce"] = "off"
    # Diagnostic, any condition: write the nodes that every transaction changed
    # to the trace (event transaction_changes). The run itself is unchanged.
    record_transaction_changes: bool = False
    # Ablation: with ``false`` every planned operation is its own transaction
    # in the order of the operations; no dependency is looked for.
    dependency_planner: bool = True
    # Direct-editing baseline only: the largest element, in characters, that
    # one request shows and takes back. Without it the bound is the one of the
    # shared response model (24,000 characters); a longer section then goes to
    # a named element inside it that fits, or the unit is not handled.
    direct_edit_max_characters: int | None = Field(default=None, gt=0)
    # SHA-256 of the ``run_seal.json`` of a sealed run whose plans this run
    # reuses instead of asking a model (see mv_law/repro/plan_donor.py).
    plan_donor_seal_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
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
        if self.plan_donor_seal_sha256 is not None and self.executor != "staged_llm":
            raise ValueError("a plan donor is used with the staged model executor only")
        if (
            self.executor
            in {
                "direct_edit",
                "node_direct_edit",
                "node_direct_edit_val_retry",
                "prior_prompt",
                "closed_book",
            }
            and self.dependency_planner
        ):
            raise ValueError(
                "the direct-editing baselines run without the dependency planner "
                "(set dependency_planner = false)"
            )
        if self.direct_edit_max_characters is not None and self.executor not in {
            "direct_edit",
            "closed_book",
        }:
            raise ValueError(
                "direct_edit_max_characters is used with the direct-editing "
                "baseline only"
            )
        if self.information_condition == "oracle_targets" and (
            self.executor != "staged_llm" or self.plan_donor_seal_sha256 is not None
        ):
            raise ValueError(
                "supplied targets are used with the staged model executor and "
                "without a plan donor"
            )
        if (
            self.given_targets_check != "off"
            and self.information_condition != "oracle_targets"
        ):
            raise ValueError(
                "given_targets_check needs the supplied-targets condition "
                '(information_condition = "oracle_targets")'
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
