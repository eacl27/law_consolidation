from __future__ import annotations

from mv_law.consolidated.elements import LawElement, LawStructureType
from mv_law.consolidated.toc.models import ParsedTocNode


def build_toc_children(nodes: list[ParsedTocNode]) -> list[LawElement]:
    roots: list[LawElement] = []
    stack: list[tuple[int, LawElement]] = []

    for node in nodes:
        if node.kind == "heading":
            while stack and stack[-1][0] >= node.level:
                stack.pop()
            siblings = stack[-1][1].children if stack else roots
            heading = _append_unique(siblings, _element_from_node(node, LawStructureType.TOC_HEADING))
            stack.append((node.level, heading))
            continue

        siblings = stack[-1][1].children if stack else roots
        _append_unique(siblings, _element_from_node(node, LawStructureType.TOC_ENTRY))

    return roots


def _element_from_node(node: ParsedTocNode, element_type: LawStructureType) -> LawElement:
    text = node.visible_text
    return LawElement(
        type=element_type,
        identifier=node.identifier,
        xpath=node.xpath,
        xml_kind=node.output_fragment_kind,
        xml_node_xpaths=node.xml_node_xpaths or None,
        xml_shape=node.xml_shape,
        output_fragment_kind=node.output_fragment_kind,
        example_key=node.example_key,
        titel=node.title,
        text=text,
        own_text=text,
    )


def _append_unique(siblings: list[LawElement], element: LawElement) -> LawElement:
    segment = _segment(element)
    for existing in siblings:
        if _segment(existing) != segment:
            continue
        if (existing.own_text or "") == (element.own_text or ""):
            return existing
        element.identifier = _next_disambiguated_identifier(siblings, str(element.identifier))
        siblings.append(element)
        return element
    siblings.append(element)
    return element


def _segment(element: LawElement) -> str:
    return f"{element.type.value}:{element.identifier}"


def _next_disambiguated_identifier(siblings: list[LawElement], identifier: str) -> str:
    used = {str(sibling.identifier) for sibling in siblings}
    index = 2
    while f"{identifier}#{index}" in used:
        index += 1
    return f"{identifier}#{index}"
