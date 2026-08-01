from __future__ import annotations

from collections import OrderedDict

from mv_law.application.canonical.models import CanonicalContentKind, CanonicalLawDocument, CanonicalNode
from mv_law.consolidated.artifacts import PreparedConsolidatedDiff, PreparedDiffTargetEvidence
from mv_law.consolidated.elements import LawElementDifference


def build_canonical_prepared_diff(
    *,
    law: str,
    previous: CanonicalLawDocument,
    current: CanonicalLawDocument,
    previous_structure_path: str = "",
    current_structure_path: str = "",
    diff_map: OrderedDict[str, LawElementDifference] | None = None,
) -> PreparedConsolidatedDiff:
    diff_map = diff_map if diff_map is not None else previous.difference(current)
    previous_index = previous.key_index()
    current_index = current.key_index()
    return PreparedConsolidatedDiff(
        law=law,
        from_date=previous.date or "",
        to_date=current.date or "",
        from_structure_path=previous_structure_path,
        to_structure_path=current_structure_path,
        changed_target_keys=list(diff_map.keys()),
        target_evidence={
            key: _evidence(change_kind=change, before=previous_index.get(key), after=current_index.get(key))
            for key, change in diff_map.items()
        },
    )


def _evidence(
    *,
    change_kind: LawElementDifference,
    before: CanonicalNode | None,
    after: CanonicalNode | None,
) -> PreparedDiffTargetEvidence:
    return PreparedDiffTargetEvidence(
        change_kind=change_kind,
        before_text=_full_text(before) if before else None,
        after_text=_full_text(after) if after else None,
        before_title=before.title if before else None,
        after_title=after.title if after else None,
        before_own_text=before.direct_text() if before else None,
        after_own_text=after.direct_text() if after else None,
    )


def _full_text(node: CanonicalNode) -> str:
    direct = _direct_text_without_subtree_cache(node)
    child_parts = [_full_text(child) for child in node.children]
    child_text = " ".join(part for part in child_parts if part).strip()
    text = " ".join(part for part in [direct, child_text] if part).strip()
    if text:
        return text
    return node.text or node.title or ""


def _direct_text_without_subtree_cache(node: CanonicalNode) -> str:
    if node.own_text is not None:
        return node.own_text
    if node.content:
        return " ".join(
            part.text or ""
            for part in node.content
            if part.kind == CanonicalContentKind.TEXT and part.text
        ).strip()
    if node.children:
        return ""
    return node.text or ""
