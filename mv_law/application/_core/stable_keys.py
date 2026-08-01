from __future__ import annotations

from dataclasses import dataclass

from mv_law.application._core.cutouts_core import cutout_anchor_el
from mv_law.application._core.relative_position import RelativeHexPosition
from mv_law.consolidated.patch_engine import PatchTarget, PatchTargetPathSegment
from mv_law.consolidated.structure_view import iter_keyed_elements


def patch_target_from_stable_key(stable_key: str) -> PatchTarget | None:
    parts = [part for part in str(stable_key or "").split("/") if part]
    path: list[PatchTargetPathSegment] = []
    for segment in parts:
        if ":" not in segment:
            continue
        type_name, index = segment.split(":", 1)
        path.append(PatchTargetPathSegment(type=type_name, index=index))
    return PatchTarget(path=path) if path else None


def stable_key_for_element(doc, element) -> str | None:
    expected_xpath = getattr(element, "xpath", None)
    expected_type = getattr(element, "type", None)
    expected_identifier = str(getattr(element, "identifier", ""))
    for keyed in iter_keyed_elements(doc.structure):
        if getattr(keyed.element, "xpath", None) != expected_xpath:
            continue
        if getattr(keyed.element, "type", None) != expected_type:
            continue
        if str(getattr(keyed.element, "identifier", "")) != expected_identifier:
            continue
        return keyed.key
    return None


@dataclass(frozen=True)
class AnchorTargets:
    insert_after: PatchTarget
    anchor_debug: dict[str, str] | None = None


def insert_after_from_relative_position(
    *,
    doc,
    cutout_el_by_hex: dict[str, object],
    rel: RelativeHexPosition,
    fallback_insert_after: PatchTarget,
) -> AnchorTargets:
    """
    Resolve a model-selected hex cutout position into a patch-engine insert-after target.

    - `rel.after` means insert after that cutout anchor.
    - `rel.before` means insert before that cutout anchor, represented as insert-after predecessor.
    """
    if rel.after:
        anchor = cutout_anchor_el(cutout_el_by_hex, rel.after)
        if anchor is None:
            return AnchorTargets(insert_after=fallback_insert_after, anchor_debug={"mode": "after_invalid"})
        stable_key = stable_key_for_element(doc, anchor)
        target = patch_target_from_stable_key(stable_key) if stable_key else None
        if target is None:
            return AnchorTargets(insert_after=fallback_insert_after, anchor_debug={"mode": "after_unresolvable"})
        return AnchorTargets(insert_after=target, anchor_debug={"mode": "after", "hex": str(rel.after)})

    anchor = cutout_anchor_el(cutout_el_by_hex, rel.before)
    if anchor is None:
        return AnchorTargets(insert_after=fallback_insert_after, anchor_debug={"mode": "before_invalid"})

    ordered_items: list[tuple[int, object]] = []
    for key, value in cutout_el_by_hex.items():
        try:
            index = int(str(key), 16)
        except Exception:
            continue
        ordered_items.append((index, value))
    ordered_items.sort(key=lambda item: item[0])
    ordered = [value for _index, value in ordered_items]

    try:
        anchor_index = next(index for index, item in enumerate(ordered) if item is anchor)
    except StopIteration:
        return AnchorTargets(insert_after=fallback_insert_after, anchor_debug={"mode": "before_not_found"})

    if anchor_index <= 0:
        return AnchorTargets(insert_after=fallback_insert_after, anchor_debug={"mode": "before_at_start"})

    predecessor = ordered[anchor_index - 1]
    stable_key = stable_key_for_element(doc, predecessor)
    target = patch_target_from_stable_key(stable_key) if stable_key else None
    if target is None:
        return AnchorTargets(insert_after=fallback_insert_after, anchor_debug={"mode": "before_pred_unresolvable"})
    return AnchorTargets(insert_after=target, anchor_debug={"mode": "before", "hex": str(rel.before)})


__all__ = [
    "AnchorTargets",
    "insert_after_from_relative_position",
    "patch_target_from_stable_key",
    "stable_key_for_element",
]
