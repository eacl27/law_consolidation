from __future__ import annotations

import re
from itertools import count
from pathlib import Path

from lxml import etree

from mv_law.application.canonical.models import (
    CanonicalLawDocument,
    CanonicalNode,
    CanonicalContentKind,
    child_part,
    text_part,
)
from mv_law.application.canonical.scope_config import (
    CanonicalApplicationScopeConfig,
    load_canonical_application_scope_config,
)
from mv_law.application.contracts.document import ApplicationDocument
from mv_law.consolidated.document import ConsolidatedLawDocument
from mv_law.consolidated.elements import LawElement
from mv_law.consolidated.identifiers import (
    ChapterIdentifier,
    ParagraphIdentifier,
    paragraph_identifier_segment,
)
from mv_law.consolidated.structure import ConsolidatedLawStructure, stable_key_segment
from mv_law.consolidated.toc import build_toc_children, parse_toc_nodes


_ABSATZ_RE = re.compile(r"^\s*\((\d+[a-zA-Z]?)\)\s*")
_TMP_COUNTER = count(1)


def from_xml_path(
    xml_path: Path,
    *,
    law: str | None = None,
    date: str | None = None,
    scope_config: CanonicalApplicationScopeConfig | None = None,
) -> CanonicalLawDocument:
    parser = etree.XMLParser(remove_blank_text=True)
    tree = etree.parse(str(xml_path), parser)
    return from_tree(tree, law=law, date=date, scope_config=scope_config)


def from_tree(
    tree: etree._ElementTree,
    *,
    law: str | None = None,
    date: str | None = None,
    scope_config: CanonicalApplicationScopeConfig | None = None,
) -> CanonicalLawDocument:
    scope = _resolve_scope_config(scope_config)
    nodes = _parse_document_nodes(tree, law=law, scope_config=scope)
    nodes = _nest_chapters(nodes)
    nodes = _drop_excluded_nodes(nodes, law=law, scope_config=scope)
    _assign_stable_keys(nodes)
    _refresh_text_fields(nodes)
    return CanonicalLawDocument(law=law, date=date, nodes=nodes)


def canonical_document_from_application_document(
    document: ApplicationDocument,
    *,
    scope_config: CanonicalApplicationScopeConfig | None = None,
) -> CanonicalLawDocument:
    if isinstance(document, ConsolidatedLawDocument):
        tree = document.structure.tree
        if tree is not None:
            return from_tree(
                tree,
                law=document.structure.law,
                date=document.structure.date,
                scope_config=scope_config,
            )
        return from_consolidated_structure(document.structure, scope_config=scope_config)
    if isinstance(document, ConsolidatedLawStructure):
        tree = document.tree
        if tree is not None:
            return from_tree(tree, law=document.law, date=document.date, scope_config=scope_config)
        return from_consolidated_structure(document, scope_config=scope_config)
    raise TypeError(f"unsupported application document for canonical import: {type(document).__name__}")


def from_consolidated_structure(
    structure: ConsolidatedLawStructure,
    *,
    scope_config: CanonicalApplicationScopeConfig | None = None,
) -> CanonicalLawDocument:
    scope = _resolve_scope_config(scope_config)
    nodes = _convert_law_elements(structure.elements, scope_config=scope)
    nodes = _drop_excluded_nodes(nodes, law=structure.law, scope_config=scope)
    _assign_stable_keys(nodes)
    _refresh_text_fields(nodes)
    return CanonicalLawDocument(law=structure.law, date=structure.date, nodes=nodes)


def _parse_document_nodes(
    tree: etree._ElementTree,
    *,
    law: str | None,
    scope_config: CanonicalApplicationScopeConfig,
) -> list[CanonicalNode]:
    norms = [
        norm
        for norm in tree.xpath("/dokumente/norm")
        if isinstance(norm, etree._Element)
    ]
    canonical_toc_ids = _canonical_toc_norm_ids(norms)
    nodes: list[CanonicalNode] = []
    for norm in norms:
        glied = norm.find(".//metadaten/gliederungseinheit")
        if glied is not None:
            nodes.append(_parse_chapter_norm(glied))
            continue
        if _is_toc_like_norm(norm):
            if scope_config.include_toc_for_law(law) and id(norm) in canonical_toc_ids:
                nodes.append(_parse_toc_norm(norm, tree, scope_config=scope_config))
            continue
        enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
        if enbez and not _is_excluded_identifier(enbez, scope_config=scope_config):
            nodes.append(_parse_paragraph_norm(norm))
    return nodes


def _parse_chapter_norm(glied: etree._Element) -> CanonicalNode:
    identifier = ChapterIdentifier.from_gliederungseinheit(glied)
    node_id = identifier.kennzahl or identifier.bez or identifier.titel or "unknown"
    return _node(
        "Chapter",
        node_id,
        title=identifier.titel,
    )


def _parse_toc_norm(
    norm: etree._Element,
    tree: etree._ElementTree,
    *,
    scope_config: CanonicalApplicationScopeConfig,
) -> CanonicalNode:
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip() or "Inhaltsübersicht"
    toc = _node("TOC", enbez)
    toc_children = build_toc_children(parse_toc_nodes(norm, tree))
    children = _drop_excluded_nodes(
        _convert_law_elements(toc_children, scope_config=scope_config),
        scope_config=scope_config,
    )
    toc.children = children
    toc.content = [child_part(child.key) for child in children]
    return toc


def _parse_paragraph_norm(norm: etree._Element) -> CanonicalNode:
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
    title = norm.findtext(".//metadaten/titel")
    paragraph_id = paragraph_identifier_segment(ParagraphIdentifier.from_enbez(enbez)) or enbez or "unknown"
    paragraph = _node("Paragraph", paragraph_id, title=title)
    paragraphs = [
        p
        for p in norm.findall("./textdaten/text/Content/P")
        if isinstance(p, etree._Element)
    ]
    if len(paragraphs) == 1:
        _fill_mixed_content(paragraph, paragraphs[0], strip_absatz_prefix=False)
        return paragraph

    for index, paragraph_xml in enumerate(paragraphs, start=1):
        paragraph_text = _node_text(paragraph_xml)
        match = _ABSATZ_RE.match(paragraph_text)
        absatz_id = match.group(1) if match else str(index)
        absatz = _node("Absatz", absatz_id)
        _fill_mixed_content(absatz, paragraph_xml, strip_absatz_prefix=True)
        if absatz.content or absatz.children:
            _append_child(paragraph, absatz)
    return paragraph


def _fill_mixed_content(
    node: CanonicalNode,
    xml: etree._Element,
    *,
    strip_absatz_prefix: bool,
) -> None:
    events = _iter_events_with_rec_and_dl(xml)
    first_text = True
    for kind, value in events:
        if kind == "text" and isinstance(value, str):
            text = _normalize_plain_text(value)
            if first_text and strip_absatz_prefix:
                text = _strip_absatz_prefix(text)
            first_text = False
            if text:
                node.content.append(text_part(text))
            continue
        if kind == "dl" and isinstance(value, etree._Element):
            for child in _parse_dl(value):
                _append_child(node, child)


def _parse_dl(dl: etree._Element) -> list[CanonicalNode]:
    items: list[CanonicalNode] = []
    for dt, dd in _dl_items(dl):
        node_type, identifier = _dl_dt_to_type_and_identifier(dt.text)
        item = _node(node_type, identifier)
        _fill_mixed_content(item, dd, strip_absatz_prefix=False)
        items.append(item)
    return items


def _iter_events_with_rec_and_dl(root: etree._Element) -> list[tuple[str, object]]:
    events: list[tuple[str, object]] = []

    def append_text(chunk: str | None) -> None:
        if not chunk:
            return
        chunk = re.sub(r"\s+", " ", chunk)
        if not chunk.strip():
            return
        if events and events[-1][0] == "text" and isinstance(events[-1][1], str):
            previous = events[-1][1]
            boundary = " " if _needs_boundary_space(previous, chunk) else ""
            events[-1] = ("text", previous + boundary + chunk)
            return
        events.append(("text", chunk))

    def walk(node: etree._Element) -> None:
        append_text(node.text)
        for child in node:
            if child.tag == "SUP" and (child.get("class") or "") == "Rec":
                rec_number = (child.text or "").strip() or _node_text(child)
                events.append(("rec", rec_number))
                append_text(child.tail)
                continue
            if child.tag == "DL":
                events.append(("dl", child))
                append_text(child.tail)
                continue
            walk(child)
            append_text(child.tail)

    walk(root)
    return events


def _node(node_type: str, identifier: str, *, title: str | None = None) -> CanonicalNode:
    return CanonicalNode(
        node_type=node_type,
        identifier=identifier or "unknown",
        key=f"_tmp{next(_TMP_COUNTER)}",
        title=title,
    )


def _append_child(parent: CanonicalNode, child: CanonicalNode) -> None:
    parent.children.append(child)
    parent.content.append(child_part(child.key))


def _convert_law_elements(
    elements: list[LawElement],
    *,
    scope_config: CanonicalApplicationScopeConfig,
) -> list[CanonicalNode]:
    nodes: list[CanonicalNode] = []
    for element in elements:
        base_segment = stable_key_segment(element)
        if _is_excluded_segment(base_segment, title=element.titel, scope_config=scope_config):
            continue
        children = _convert_law_elements(element.children, scope_config=scope_config)
        node = CanonicalNode(
            node_type=element.type.value,
            identifier=base_segment.split(":", 1)[1],
            key=f"_tmp{next(_TMP_COUNTER)}",
            title=element.titel,
            text=element.text,
            own_text=element.own_text,
            content=[],
            children=children,
        )
        if element.own_text:
            node.content.append(text_part(element.own_text))
        node.content.extend(child_part(child.key) for child in children)
        nodes.append(node)
    return nodes


def _drop_excluded_nodes(
    nodes: list[CanonicalNode],
    *,
    law: str | None = None,
    scope_config: CanonicalApplicationScopeConfig,
) -> list[CanonicalNode]:
    kept: list[CanonicalNode] = []
    for node in nodes:
        if node.node_type == "TOC" and not scope_config.include_toc_for_law(law):
            continue
        if _is_excluded_segment(
            f"{node.node_type}:{node.identifier}",
            title=node.title,
            scope_config=scope_config,
        ):
            continue
        node.children = _drop_excluded_nodes(node.children, law=law, scope_config=scope_config)
        child_keys = {child.key for child in node.children}
        node.content = [
            part
            for part in node.content
            if part.kind != CanonicalContentKind.CHILD or part.child_key in child_keys
        ]
        if _is_empty_excluded_container(node, scope_config=scope_config):
            continue
        kept.append(node)
    return kept


def _nest_chapters(nodes: list[CanonicalNode]) -> list[CanonicalNode]:
    nested: list[CanonicalNode] = []
    stack: list[tuple[int, CanonicalNode]] = []
    for node in nodes:
        if node.node_type != "Chapter":
            if stack:
                _append_child(stack[-1][1], node)
            else:
                nested.append(node)
            continue
        level = _chapter_level(node.identifier)
        while len(stack) >= level:
            stack.pop()
        if stack:
            _append_child(stack[-1][1], node)
        else:
            nested.append(node)
        stack.append((level, node))
    return nested


def _assign_stable_keys(nodes: list[CanonicalNode], *, parent_key: str | None = None) -> None:
    old_to_new: dict[str, str] = {}

    def assign(siblings: list[CanonicalNode], parent: str | None) -> None:
        counts: dict[str, int] = {}
        for node in siblings:
            old_key = node.key
            base_segment = f"{node.node_type}:{node.identifier}"
            occurrence = counts.get(base_segment, 0) + 1
            counts[base_segment] = occurrence
            segment = base_segment if occurrence == 1 or _has_occurrence_suffix(node.identifier) else f"{base_segment}#{occurrence}"
            node.key = segment if parent is None else f"{parent}/{segment}"
            old_to_new[old_key] = node.key
            assign(node.children, node.key)

    assign(nodes, parent_key)

    for node in _iter_nodes(nodes):
        for part in node.content:
            if part.kind == CanonicalContentKind.CHILD and part.child_key in old_to_new:
                part.child_key = old_to_new[part.child_key]


def _refresh_text_fields(nodes: list[CanonicalNode]) -> None:
    for node in reversed(list(_iter_nodes(nodes))):
        own = " ".join(
            part.text or ""
            for part in node.content
            if part.kind == CanonicalContentKind.TEXT and part.text
        ).strip()
        child_text = " ".join(child.text or "" for child in node.children if child.text).strip()
        node.own_text = own or None
        node.text = " ".join(part for part in [own, child_text] if part).strip() or node.title


def _iter_nodes(nodes: list[CanonicalNode]):
    for node in nodes:
        yield node
        yield from _iter_nodes(node.children)


def _chapter_level(identifier: str) -> int:
    return max(1, len(identifier) // 3) if identifier.isdigit() else 1


def _node_text(element: etree._Element) -> str:
    text = etree.tostring(element, encoding="unicode", method="text")
    return _normalize_plain_text(text)


def _normalize_plain_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.replace("\xa0", " ")).strip()


def _strip_absatz_prefix(text: str) -> str:
    match = _ABSATZ_RE.match(text)
    return text[match.end() :].lstrip() if match else text


def _needs_boundary_space(previous: str, nxt: str) -> bool:
    if not previous or not nxt:
        return False
    if previous[-1].isspace() or nxt[0].isspace():
        return False
    return (previous[-1].isalnum() or previous[-1] in ")]}%.,;:!?") and (
        nxt[0].isalnum() or nxt[0] in "([§"
    )


def _dl_items(dl: etree._Element) -> list[tuple[etree._Element, etree._Element]]:
    dts = dl.xpath("./DT")
    dds = dl.xpath("./DD")
    return [
        (dt, dd)
        for dt, dd in zip(dts, dds, strict=False)
        if isinstance(dt, etree._Element) and isinstance(dd, etree._Element)
    ]


def _dl_dt_to_type_and_identifier(dt_text: str | None) -> tuple[str, str]:
    text = (dt_text or "").strip()
    letter_match = re.match(r"^([a-zA-Z]+)\)", text)
    if letter_match:
        marker = letter_match.group(1)
        if len(marker) == 1:
            return "Buchstabe", marker
        if len(marker) == 2:
            return "Doppelbuchstabe", marker
        return "Dreifachbuchstabe", marker
    return "Nummer", text.rstrip(".").strip() or text


def _is_toc_like_norm(norm: etree._Element) -> bool:
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
    return (
        enbez == "Inhaltsübersicht"
        or norm.find("./textdaten/text/TOC") is not None
        or bool(norm.xpath("./textdaten/text/Content/TOC"))
    )


def _toc_group_key(norm: etree._Element) -> str:
    return (norm.findtext(".//metadaten/enbez") or "").strip() or "TOC"


def _toc_priority(norm: etree._Element) -> int:
    if norm.xpath("./textdaten/text/Content/TOC"):
        return 0
    if norm.find("./textdaten/text/TOC") is not None:
        return 1
    if norm.xpath("./textdaten/text/Content//table[not(ancestor::TOC)]"):
        return 2
    return 3


def _canonical_toc_norm_ids(norms: list[etree._Element]) -> set[int]:
    selected: dict[str, tuple[int, int]] = {}
    for index, norm in enumerate(norms):
        if not _is_toc_like_norm(norm):
            continue
        key = _toc_group_key(norm)
        candidate = (_toc_priority(norm), index)
        if key not in selected or candidate < selected[key]:
            selected[key] = candidate
    return {id(norms[index]) for _priority, index in selected.values()}


def _resolve_scope_config(
    scope_config: CanonicalApplicationScopeConfig | None,
) -> CanonicalApplicationScopeConfig:
    return scope_config or load_canonical_application_scope_config()


def _is_excluded_segment(
    segment: str,
    *,
    title: str | None,
    scope_config: CanonicalApplicationScopeConfig,
) -> bool:
    if not scope_config.exclude_annexes:
        return False
    node_type, _, identifier = segment.partition(":")
    if node_type in {"Paragraph", "TOCEntry"} and _is_anlage_identifier(identifier):
        return True
    if node_type in {"Chapter", "TOCHeading"} and _is_anlage_title(title):
        return True
    return False


def _is_excluded_identifier(
    identifier: str,
    *,
    scope_config: CanonicalApplicationScopeConfig,
) -> bool:
    return scope_config.exclude_annexes and _is_anlage_identifier(identifier)


def _is_empty_excluded_container(
    node: CanonicalNode,
    *,
    scope_config: CanonicalApplicationScopeConfig,
) -> bool:
    if not scope_config.exclude_annexes:
        return False
    if node.node_type not in {"Chapter", "TOCHeading"}:
        return False
    if not _is_anlage_title(node.title):
        return False
    return not node.children and not any(
        part.kind == CanonicalContentKind.TEXT and part.text and part.text.strip()
        for part in node.content
    )


def _is_anlage_identifier(identifier: str) -> bool:
    normalized = identifier.strip().replace("-", " ")
    return bool(re.match(r"^Anlage(?:\s+\w+)?$", normalized, flags=re.IGNORECASE))


def _is_anlage_title(title: str | None) -> bool:
    normalized = (title or "").strip()
    return normalized.lower() in {"anlage", "anlagen"}


def _has_occurrence_suffix(value: str) -> bool:
    head, sep, suffix = value.rpartition("#")
    return bool(head and sep and suffix.isdigit())
