from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, TypeVar

from mv_law.consolidated.identifiers import paragraph_identifier_segment, split_occurrence_suffix
from mv_law.consolidated.structure import ChapterIdentifier, LawElement, LawStructureType, ParagraphIdentifier

ChapterMatchMode = Literal["kennzahl_only", "kennzahl_or_bez"]


class PathSegment(Protocol):
    def to_law_type(self) -> LawStructureType: ...

    @property
    def index(self) -> str: ...


S = TypeVar("S", bound=PathSegment)


def matches_identifier(
    el: LawElement,
    idx: str,
    *,
    allow_toc_sentinel: bool = False,
    chapter_match_mode: ChapterMatchMode = "kennzahl_or_bez",
) -> bool:
    idx_base, _idx_occurrence = split_occurrence_suffix(str(idx))
    ident = getattr(el, "identifier", "")
    if isinstance(ident, ParagraphIdentifier):
        return paragraph_identifier_segment(ident) == idx_base

    if isinstance(ident, ChapterIdentifier):
        k = str(ident.kennzahl or "").strip()
        if chapter_match_mode == "kennzahl_only":
            return bool(k) and k == idx_base

        # Best-effort: accept either kennzahl or bez (older behavior in patch engine).
        base = ident.kennzahl or ident.bez or "CHAPTER"
        return str(base) == idx_base or str(ident.bez or "") == idx_base

    if allow_toc_sentinel and getattr(el, "type", None) == LawStructureType.TOC and idx_base.strip().upper() == "TOC":
        # Allow stable targeting by "TOC" even if the underlying identifier is free text (e.g. "Inhaltsübersicht").
        return True

    return str(ident) == idx_base


def _find_matching_element_by_occurrence(
    elements: list[LawElement],
    *,
    element_type: LawStructureType,
    requested_index: str,
    allow_toc_sentinel: bool,
    chapter_match_mode: ChapterMatchMode,
) -> LawElement | None:
    _base_index, requested_occurrence = split_occurrence_suffix(requested_index)
    match_count = 0
    for element in elements:
        if getattr(element, "type", None) != element_type:
            continue
        if not matches_identifier(
            element,
            requested_index,
            allow_toc_sentinel=allow_toc_sentinel,
            chapter_match_mode=chapter_match_mode,
        ):
            continue
        match_count += 1
        if requested_occurrence is None or match_count == requested_occurrence:
            return element
    return None


def iter_children(el: LawElement) -> list[LawElement]:
    return list(getattr(el, "children", []) or [])


def iter_all_elements(elements: list[LawElement]) -> list[LawElement]:
    """
    Depth-first traversal over all LawElements.
    """
    out: list[LawElement] = []
    stack: list[LawElement] = list(reversed(elements))
    while stack:
        cur = stack.pop()
        out.append(cur)
        kids = iter_children(cur)
        if kids:
            stack.extend(reversed(kids))
    return out


def resolve_deepest_path(
    structure,
    path: Sequence[S],
    *,
    allow_toc_sentinel: bool = False,
    chapter_match_mode: ChapterMatchMode = "kennzahl_or_bez",
) -> tuple[LawElement | None, list[S]]:
    """
    Resolve `path` in the given structure tree, truncating silently to the deepest existing prefix.

    Returns:
    - resolved_element_or_None
    - resolved_path (a prefix of the input segments, using the same segment instances)
    """
    if not path:
        return None, []

    # Strategy:
    # - Find the first segment anywhere in the structure tree (paragraphs are typically nested under chapters).
    # - Then resolve remaining segments as direct children, truncating silently on first miss.
    cur: LawElement | None = None
    resolved: list[S] = []

    first = path[0]
    first_t = first.to_law_type()
    universe = iter_all_elements(list(getattr(structure, "elements", None) or []))
    cur = _find_matching_element_by_occurrence(
        universe,
        element_type=first_t,
        requested_index=first.index,
        allow_toc_sentinel=allow_toc_sentinel,
        chapter_match_mode=chapter_match_mode,
    )
    if cur is not None:
        resolved.append(first)

    if cur is None:
        return None, list(path)

    cur_children = iter_children(cur)
    for seg in path[1:]:
        t = seg.to_law_type()
        found = _find_matching_element_by_occurrence(
            cur_children,
            element_type=t,
            requested_index=seg.index,
            allow_toc_sentinel=allow_toc_sentinel,
            chapter_match_mode=chapter_match_mode,
        )
        if found is None:
            break
        cur = found
        resolved.append(seg)
        cur_children = iter_children(found)

    return cur, resolved


__all__ = [
    "ChapterMatchMode",
    "PathSegment",
    "iter_all_elements",
    "iter_children",
    "matches_identifier",
    "paragraph_identifier_segment",
    "resolve_deepest_path",
]
