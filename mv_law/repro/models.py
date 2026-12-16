from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mv_law.matcher_graph.application_provenance.models import ApplicationSourceUnit
from mv_law.repro.io import resolve_manifest_path


class BlindPathSignal(BaseModel):
    """The only path-signal fields exposed to blind application."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    raw_text: str = Field(min_length=1)
    selector: dict[str, Any]
    role_hints: list[str]
    signal_kind: str = Field(min_length=1)
    expected_change_kind_hint: str = Field(min_length=1)
    suppressed: bool


class BlindSourceUnit(BaseModel):
    """Application input that cannot carry reference target information."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str | None = None
    unit_id: str = Field(min_length=1)
    source_case_id: str | None = None
    published_at: str | None = None
    amendment_tree: str = Field(min_length=1)
    parent_context_text: str | None = None
    path_signals: list[BlindPathSignal] = Field(default_factory=list)

    def to_runtime(self, *, manifest_path: Path) -> ApplicationSourceUnit:
        tree_path = resolve_manifest_path(manifest_path, self.amendment_tree)
        rendered_graph_text = tree_path.read_text(encoding="utf-8")
        if not rendered_graph_text.strip():
            raise ValueError(f"empty amendment tree: {tree_path}")
        return ApplicationSourceUnit(
            document_id=self.document_id,
            unit_id=self.unit_id,
            source_case_id=self.source_case_id,
            published_at=self.published_at,
            rendered_graph_text=rendered_graph_text,
            parent_context_text=self.parent_context_text,
            path_signals=[
                signal.model_dump(mode="python")
                for signal in self.path_signals
            ],
            expected_target_keys=[],
            candidate_target_keys=[],
        )


class BlindApplicationWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    law: str = Field(min_length=1)
    from_date: str = Field(min_length=1)
    to_date: str = Field(min_length=1)
    earlier_snapshot: str = Field(min_length=1)
    source_units: list[BlindSourceUnit]

    @property
    def window_key(self) -> str:
        return f"{self.from_date}__{self.to_date}"

    @model_validator(mode="after")
    def require_linked_earlier_snapshot(self) -> BlindApplicationWindow:
        expected = f"snapshots/{self.law.lower()}/{self.from_date}.xml"
        if self.earlier_snapshot != expected:
            raise ValueError(
                "earlier_snapshot must be the retained from-date endpoint: "
                f"expected={expected!r}"
            )
        identities = [
            (unit.document_id, unit.unit_id)
            for unit in self.source_units
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("source unit identities must be unique per window")
        return self


class BlindApplicationManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_blind_application_v1"]
    description: str | None = None
    windows: list[BlindApplicationWindow]

    @model_validator(mode="after")
    def require_unique_windows(self) -> BlindApplicationManifest:
        identities = [
            (window.law, window.from_date, window.to_date)
            for window in self.windows
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("application window identities must be unique")
        return self


class EvaluationUnit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str | None = None
    unit_id: str = Field(min_length=1)
    expected_target_keys: list[str]


class EvaluationWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    law: str = Field(min_length=1)
    from_date: str = Field(min_length=1)
    to_date: str = Field(min_length=1)
    later_snapshot: str = Field(min_length=1)
    source_units: list[EvaluationUnit]

    @property
    def window_key(self) -> str:
        return f"{self.from_date}__{self.to_date}"

    @model_validator(mode="after")
    def require_linked_later_snapshot(self) -> EvaluationWindow:
        expected_snapshot = (
            f"snapshots/{self.law.lower()}/{self.to_date}.xml"
        )
        if self.later_snapshot != expected_snapshot:
            raise ValueError(
                "later_snapshot must be the retained to-date endpoint: "
                f"expected={expected_snapshot!r}"
            )
        identities = [
            (unit.document_id, unit.unit_id)
            for unit in self.source_units
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("source unit identities must be unique per window")
        return self


class EvaluationManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_application_evaluation_v1"]
    description: str | None = None
    windows: list[EvaluationWindow]

    @model_validator(mode="after")
    def require_unique_windows(self) -> EvaluationManifest:
        identities = [
            (window.law, window.from_date, window.to_date)
            for window in self.windows
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("evaluation window identities must be unique")
        return self


class LagCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    law: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    unit_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    published_at: str | None = None
    gold_date: str | None = None
    special_case: str | None = None
    window: str = Field(min_length=1)
    from_date: str = Field(min_length=1)
    to_date: str = Field(min_length=1)

    @model_validator(mode="after")
    def require_linked_window(self) -> LagCase:
        expected = f"{self.from_date}__{self.to_date}"
        if self.window != expected:
            raise ValueError(
                "window must match from_date and to_date: "
                f"expected={expected!r}"
            )
        return self


class LagManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_temporal_lag_inputs_v1"]
    description: str | None = None
    cases: list[LagCase]
    rules: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_unique_cases(self) -> LagManifest:
        identities = [(case.law, case.case_id) for case in self.cases]
        if len(identities) != len(set(identities)):
            raise ValueError("lag law/case_id identities must be unique")
        return self


# Compatibility names for the scoring module while the public data contract
# uses the clearer, result-free "evaluation" terminology.
ScoringUnit = EvaluationUnit
ScoringWindow = EvaluationWindow
ScoringManifest = EvaluationManifest


class RunSeal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_run_seal_v1"] = "mv_law_run_seal_v1"
    information_condition: Literal["blind", "oracle_targets"]
    llm_profile: str = Field(min_length=1)
    input_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_closure_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    application_reports: dict[str, str]
    application_report_sha256: dict[str, str]
    artifact_sha256: dict[str, str]


__all__ = [
    "BlindApplicationManifest",
    "BlindApplicationWindow",
    "BlindPathSignal",
    "BlindSourceUnit",
    "EvaluationManifest",
    "EvaluationUnit",
    "EvaluationWindow",
    "LagCase",
    "LagManifest",
    "RunSeal",
    "ScoringManifest",
    "ScoringUnit",
    "ScoringWindow",
]
