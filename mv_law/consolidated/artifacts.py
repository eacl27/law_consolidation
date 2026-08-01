from __future__ import annotations

from collections import OrderedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mv_law.consolidated.elements import LawElement, LawElementDifference
from mv_law.consolidated.structure import ConsolidatedLawStructure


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


class PreparedConsolidatedVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str
    xml_path: str
    structure_path: str


class PreparedConsolidatedWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_date: str
    to_date: str
    diff_path: str
    changed_target_keys: list[str] = Field(default_factory=list)


class PreparedConsolidatedWindowIndex(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    law: str
    versions: list[PreparedConsolidatedVersion] = Field(default_factory=list)
    windows: list[PreparedConsolidatedWindow] = Field(default_factory=list)


def build_prepared_diff(
    *,
    law: str,
    previous: ConsolidatedLawStructure,
    current: ConsolidatedLawStructure,
    previous_structure_path: str,
    current_structure_path: str,
    diff_map: OrderedDict[str, LawElementDifference],
) -> PreparedConsolidatedDiff:
    previous_index = previous.key_index()
    current_index = current.key_index()
    changed_target_keys = list(diff_map.keys())
    evidence: dict[str, PreparedDiffTargetEvidence] = {}
    for key, change in diff_map.items():
        before = previous_index.get(key)
        after = current_index.get(key)
        evidence[key] = build_prepared_target_evidence(
            change_kind=change,
            before=before,
            after=after,
        )
    return PreparedConsolidatedDiff(
        law=law,
        from_date=previous.date or "",
        to_date=current.date or "",
        from_structure_path=previous_structure_path,
        to_structure_path=current_structure_path,
        changed_target_keys=changed_target_keys,
        target_evidence=evidence,
    )


def build_prepared_target_evidence(
    *,
    change_kind: LawElementDifference,
    before: LawElement | None,
    after: LawElement | None,
) -> PreparedDiffTargetEvidence:
    before_text = before.text if before else None
    after_text = after.text if after else None
    before_title = before.titel if before else None
    after_title = after.titel if after else None
    before_own_text = _element_own_text(before)
    after_own_text = _element_own_text(after)
    return PreparedDiffTargetEvidence(
        change_kind=change_kind,
        before_text=before_text,
        after_text=after_text,
        before_title=before_title,
        after_title=after_title,
        before_own_text=before_own_text,
        after_own_text=after_own_text,
        visible_change=_has_visible_change(
            before_text=before_own_text,
            after_text=after_own_text,
            before_title=before_title,
            after_title=after_title,
        ),
    )


def _element_own_text(element: LawElement | None) -> str | None:
    if element is None:
        return None
    if "own_text" in element.model_fields_set:
        return element.own_text
    return element.text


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
    "PreparedConsolidatedVersion",
    "PreparedConsolidatedWindow",
    "PreparedConsolidatedWindowIndex",
    "PreparedDiffTargetEvidence",
    "build_prepared_target_evidence",
    "build_prepared_diff",
]
