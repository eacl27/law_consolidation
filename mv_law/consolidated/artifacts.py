from __future__ import annotations


from pydantic import BaseModel, ConfigDict, Field, model_validator

from mv_law.consolidated.elements import LawElementDifference


class PreparedDiffTargetEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    change_kind: LawElementDifference
    before_text: str | None = None
    after_text: str | None = None
    before_title: str | None = None
    after_title: str | None = None
    before_own_text: str | None = None
    after_own_text: str | None = None
    visible_change: bool | None = None

    @model_validator(mode="after")
    def _derive_visible_change(self) -> "PreparedDiffTargetEvidence":
        if self.visible_change is None:
            self.visible_change = _has_visible_change(
                before_text=_own_evidence_text(
                    self,
                    own_field="before_own_text",
                    full_field="before_text",
                ),
                after_text=_own_evidence_text(
                    self,
                    own_field="after_own_text",
                    full_field="after_text",
                ),
                before_title=self.before_title,
                after_title=self.after_title,
            )
        return self


class PreparedConsolidatedDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    law: str
    from_date: str
    to_date: str
    from_structure_path: str
    to_structure_path: str
    changed_target_keys: list[str] = Field(default_factory=list)
    target_evidence: dict[str, PreparedDiffTargetEvidence] = Field(default_factory=dict)


def _own_evidence_text(
    evidence: PreparedDiffTargetEvidence,
    *,
    own_field: str,
    full_field: str,
) -> str | None:
    if own_field in evidence.model_fields_set:
        return getattr(evidence, own_field)
    return getattr(evidence, full_field)


def _has_visible_change(
    *,
    before_text: str | None,
    after_text: str | None,
    before_title: str | None,
    after_title: str | None,
) -> bool:
    return (before_text or "") != (after_text or "") or (before_title or "") != (after_title or "")


__all__ = [
    "PreparedConsolidatedDiff",
    "PreparedDiffTargetEvidence",
]
