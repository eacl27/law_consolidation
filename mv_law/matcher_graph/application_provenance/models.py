from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mv_law.llm.trace_metrics import TokenCostAggregate


PathApplicationStatus = Literal[
    "planned",
    "plan_failed",
    "planning_failed",
    "applied",
    "applied_no_effect",
    "covered_by_other_path",
    "true_no_effect",
    "not_applicable",
    "skipped_no_diff",
    "skipped_no_diff_error",
    "partial_applied",
    "needs_review",
    "failed_rolled_back",
    "exception_rolled_back",
]


class ApplicationSourceUnit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str | None = None
    unit_id: str = Field(min_length=1)
    source_case_id: str | None = None
    published_at: str | None = None
    rendered_graph_text: str = Field(min_length=1)
    parent_context_text: str | None = None
    path_signals: list[dict[str, Any]] = Field(default_factory=list)
    expected_target_keys: list[str] = Field(default_factory=list)
    candidate_target_keys: list[str] = Field(default_factory=list)


class ApplicationWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    law: str = Field(min_length=1)
    from_date: str = Field(min_length=1)
    to_date: str = Field(min_length=1)
    diff_path: str = Field(min_length=1)
    source_units: list[ApplicationSourceUnit] = Field(default_factory=list)

    @property
    def window_key(self) -> str:
        return f"{self.from_date}__{self.to_date}"


class ApplicationOpTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int
    source_op_indices: list[int] = Field(default_factory=list)
    source_ops: list[dict[str, Any]] = Field(default_factory=list)
    action: str
    target: dict[str, Any]
    applied: bool
    skipped_reason: str | None = None
    error: dict[str, Any] | None = None
    local_diff: dict[str, str] = Field(default_factory=dict)
    local_diff_counts: dict[str, int] = Field(default_factory=dict)


class ApplicationPathTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str | None = None
    unit_id: str
    status: PathApplicationStatus
    expected_target_keys: list[str] = Field(default_factory=list)
    candidate_target_keys: list[str] = Field(default_factory=list)
    plan_op_count: int = 0
    plan_ops: list[dict[str, Any]] = Field(default_factory=list)
    applied_op_count: int = 0
    apply_failure_count: int = 0
    op_failure_count: int = 0
    status_reason: str | None = None
    step1_warnings: list[dict[str, Any]] = Field(default_factory=list)
    predicted_diff_path: str | None = None
    application_metrics: dict[str, Any] = Field(default_factory=dict)
    path_local_diff: dict[str, str] = Field(default_factory=dict)
    path_local_diff_counts: dict[str, int] = Field(default_factory=dict)
    path_local_evidence: dict[str, dict[str, Any]] = Field(default_factory=dict)
    op_traces: list[ApplicationOpTrace] = Field(default_factory=list)
    error: dict[str, Any] | None = None


class ApplicationWindowTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window: ApplicationWindow
    path_traces: list[ApplicationPathTrace] = Field(default_factory=list)
    predicted_diff_path: str | None = None
    predicted_diff: dict[str, str] = Field(default_factory=dict)
    actual_diff: dict[str, str] = Field(default_factory=dict)
    predicted_only_keys: list[str] = Field(default_factory=list)
    actual_only_keys: list[str] = Field(default_factory=list)
    overlapping_keys: list[str] = Field(default_factory=list)
    application_metrics: dict[str, Any] = Field(default_factory=dict)


class ApplicationRunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_count: int
    executed_window_count: int
    planned_path_count: int
    applied_path_count: int
    no_effect_path_count: int = 0
    not_applicable_path_count: int = 0
    skipped_no_diff_path_count: int = 0
    partial_applied_path_count: int = 0
    skipped_path_missing_count: int = 0
    skipped_multi_window_unit_count: int = 0
    failed_path_count: int
    exception_path_count: int
    dry_run: bool = False
    usage_cost: TokenCostAggregate = Field(default_factory=TokenCostAggregate)


class ApplicationRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    goldset_path: str | None = None
    assignment_report_path: str | None = None
    source_run_dir: str
    output_dir: str
    trace_file_path: str | None = None
    llm_usage_file: str | None = None
    summary: ApplicationRunSummary
    windows: list[ApplicationWindowTrace] = Field(default_factory=list)
