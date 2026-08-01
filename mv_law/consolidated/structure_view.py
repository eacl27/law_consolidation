from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from lxml import etree

from mv_law.consolidated.structure import (
    ConsolidatedLawStructure,
    LawElement,
    LawStructureType,
    stable_key_segment as _stable_key_segment,
)


@dataclass(frozen=True)
class KeyedElement:
    key: str
    element: LawElement


def stable_key_segment(el: LawElement) -> str:
    return _stable_key_segment(el)


def _keyed_sibling_segments(children: list[LawElement]) -> list[tuple[str, LawElement]]:
    counts: dict[str, int] = {}
    result: list[tuple[str, LawElement]] = []
    for child in children:
        base_segment = stable_key_segment(child)
        occurrence = counts.get(base_segment, 0) + 1
        counts[base_segment] = occurrence
        segment = base_segment if occurrence == 1 else f"{base_segment}#{occurrence}"
        result.append((segment, child))
    return result


def iter_keyed_elements(struct: ConsolidatedLawStructure) -> Iterable[KeyedElement]:
    """
    Yield all LawElements with stable path keys in pre-order traversal.
    """

    def walk(nodes: list[LawElement], parent_key: str | None):
        for seg, el in _keyed_sibling_segments(nodes):
            key = f"{parent_key}/{seg}" if parent_key else seg
            yield KeyedElement(key=key, element=el)
            children = getattr(el, "children", []) or []
            if children:
                yield from walk(children, key)

    yield from walk(struct.elements or [], None)


def key_index(struct: ConsolidatedLawStructure, *, include_types: set[LawStructureType]) -> dict[str, LawElement]:
    idx: dict[str, LawElement] = {}
    for ke in iter_keyed_elements(struct):
        if getattr(ke.element, "type", None) in include_types:
            idx[ke.key] = ke.element
    return idx


def element_text(struct: ConsolidatedLawStructure, el: LawElement) -> str:
    """
    Prefer extracted `LawElement.text` (fast, already normalized), otherwise fall back to XML text of el.xpath.
    """
    txt = getattr(el, "text", None)
    if isinstance(txt, str) and txt.strip():
        return txt.strip()

    # Fallback: resolve xml snippet and flatten
    xml = struct.xml_content(el)
    if not xml:
        return ""
    try:
        node = etree.fromstring(xml.encode("utf-8"))
    except Exception:
        return ""
    raw = etree.tostring(node, encoding="unicode", method="text")
    return " ".join(raw.split()).strip()


__all__ = ["KeyedElement", "element_text", "iter_keyed_elements", "key_index", "stable_key_segment"]
