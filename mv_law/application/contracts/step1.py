from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .targets import InsertAnchor, VisibleTargetPath


class NormalizationAction(str, Enum):
    ADD = "add"
    UPDATE = "update"
    DELETE = "delete"
    RENAME = "rename"
    MOVE = "move"
    RECAST = "recast"


class OperationScope(str, Enum):
    CONTENT = "content"
    HEADING = "heading"
    STRUCTURE = "structure"
    TOC = "toc"
    CONTAINER = "container"


class PlanningIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    severity: Literal["warning", "error"] = "error"
    message: str = Field(min_length=1)
    op_index: int | None = None


# Step 1 uses a deliberately compact LLM wire contract.  The richer
# ``CleanStep1*`` models below are hydrated locally after validation; fields
# such as source quotes and provenance identities must never be copied by the
# model for every operation.
Step1WireTargetKey = Annotated[str, Field(min_length=1, max_length=256)]
Step1WireRationale = Annotated[str, Field(max_length=320)]
Step1WireIssueCode = Annotated[str, Field(min_length=1, max_length=64)]
Step1WireIssueMessage = Annotated[str, Field(min_length=1, max_length=320)]
Step1WireEvidenceRef = Annotated[int, Field(ge=1, le=999_999)]


class Step1WireInsertAnchor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relation: Literal["before", "after", "inside_start", "inside_end"]
    target_key: Step1WireTargetKey


class Step1WireOp(BaseModel):
    """Bounded model-facing form of one Step-1 operation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: NormalizationAction
    affected_target_keys: list[Step1WireTargetKey] = Field(
        default_factory=list,
        max_length=4,
    )
    result_target_keys: list[Step1WireTargetKey] = Field(
        default_factory=list,
        max_length=4,
    )
    scope: OperationScope = OperationScope.STRUCTURE
    insert_anchor: Step1WireInsertAnchor | None = None
    evidence_line_refs: list[Step1WireEvidenceRef] = Field(
        default_factory=list,
        max_length=8,
    )
    rationale: Step1WireRationale = ""


class Step1WirePlanningIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: Step1WireIssueCode
    severity: Literal["warning", "error"] = "error"
    message: Step1WireIssueMessage
    op_index: int | None = Field(default=None, ge=1, le=24)


class Step1WirePlan(BaseModel):
    """Strictly bounded Step-1 response hydrated into ``CleanStep1Plan``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ops: list[Step1WireOp] = Field(default_factory=list, max_length=24)
    planning_issues: list[Step1WirePlanningIssue] = Field(
        default_factory=list,
        max_length=8,
    )


class CleanStep1Op(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op_id: str
    action: NormalizationAction
    affected_targets: list[VisibleTargetPath] = Field(default_factory=list)
    result_targets: list[VisibleTargetPath] = Field(default_factory=list)
    scope: OperationScope = OperationScope.STRUCTURE
    insert_anchor: InsertAnchor | None = None
    source_quote: str | None = None
    evidence_line_refs: list[int] = Field(default_factory=list)
    rationale: str = ""
    source_order: int = 0
    document_id: str | None = None
    unit_id: str | None = None
    source_op_indices: list[int] = Field(default_factory=list)


class CleanStep1Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ops: list[CleanStep1Op] = Field(default_factory=list)
    planning_issues: list[PlanningIssue] = Field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" for issue in self.planning_issues)
