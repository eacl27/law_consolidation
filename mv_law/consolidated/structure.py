from __future__ import annotations

import re
from collections import OrderedDict
from typing import Iterator

from lxml import etree
from pydantic import BaseModel, ConfigDict, Field

from mv_law.consolidated.elements import LawElement, LawElementDifference, LawStructureType
from mv_law.consolidated.identifiers import (
    ChapterIdentifier,
    ParagraphIdentifier,
    paragraph_identifier_segment,
    split_occurrence_suffix,
)
from mv_law.consolidated.toc import build_toc_children, parse_toc_nodes

_ABSATZ_RE = re.compile(r"^\s*\((\d+[a-zA-Z]?)\)\s*")
def _node_text(element: etree._Element) -> str:
    def needs_boundary_space(previous: str, nxt: str) -> bool:
        if not previous or not nxt:
            return False
        if previous[-1].isspace() or nxt[0].isspace():
            return False
        return (previous[-1].isalnum() or previous[-1] in ")]}%.,;:!?") and (
            nxt[0].isalnum() or nxt[0] in "([§"
        )

    parts: list[str] = []

    def append_chunk(chunk: str | None) -> None:
        if not chunk:
            return
        if parts and needs_boundary_space(parts[-1], chunk):
            parts.append(" ")
        parts.append(chunk)

    def walk(node: etree._Element) -> None:
        append_chunk(node.text)
        for child in node:
            walk(child)
            append_chunk(child.tail)

    walk(element)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _normalize_plain_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.replace("\xa0", " ")).strip()


def _toc_table_text(table: etree._Element) -> str | None:
    lines: list[str] = []
    rows = table.xpath(".//row")
    for row in rows:
        if not isinstance(row, etree._Element):
            continue
        cells = [
            _normalize_plain_text(_node_text(entry))
            for entry in row.xpath("./entry")
            if isinstance(entry, etree._Element)
        ]
        cells = [cell for cell in cells if cell]
        if not cells:
            continue
        line = " | ".join(cells)
        if line:
            lines.append(line)
    if lines:
        return "\n".join(lines)
    fallback = _normalize_plain_text(_node_text(table))
    return fallback or None


def _toc_content_text(content: etree._Element) -> str | None:
    parts: list[str] = []
    tables = content.xpath(".//table")
    for table in tables:
        if not isinstance(table, etree._Element):
            continue
        table_text = _toc_table_text(table)
        if table_text:
            parts.append(table_text)
    if parts:
        return "\n".join(parts)
    fallback = _normalize_plain_text(_node_text(content))
    return fallback or None


def _toc_text_from_norm(norm: etree._Element) -> str | None:
    toc = norm.find("./textdaten/text/TOC")
    if toc is not None:
        text = _normalize_plain_text(_node_text(toc))
        return text or None
    content = norm.find("./textdaten/text/Content")
    if content is not None:
        return _toc_content_text(content)
    text_node = norm.find("./textdaten/text")
    if text_node is not None:
        text = _normalize_plain_text(_node_text(text_node))
        return text or None
    return None


def _iter_events_with_rec_and_dl(root: etree._Element) -> list[tuple[str, object]]:
    events: list[tuple[str, object]] = []

    def needs_boundary_space(previous: str, nxt: str) -> bool:
        if not previous or not nxt:
            return False
        if previous[-1].isspace() or nxt[0].isspace():
            return False
        return (previous[-1].isalnum() or previous[-1] in ")]}%.,;:!?") and (
            nxt[0].isalnum() or nxt[0] in "([§"
        )

    def append_text(chunk: str | None) -> None:
        if not chunk:
            return
        chunk = re.sub(r"\s+", " ", chunk)
        if not chunk.strip():
            return
        if events and events[-1][0] == "text" and isinstance(events[-1][1], str):
            previous = events[-1][1]
            if needs_boundary_space(previous, chunk):
                events[-1] = ("text", previous + " " + chunk)
            else:
                events[-1] = ("text", previous + chunk)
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


def _event_text(events: list[tuple[str, object]]) -> str | None:
    text = "".join(
        value for kind, value in events if kind == "text" and isinstance(value, str)
    )
    normalized = re.sub(r"\s+", " ", text).strip()
    return normalized or None


def _dl_items(dl: etree._Element) -> list[tuple[etree._Element, etree._Element]]:
    dts = dl.xpath("./DT")
    dds = dl.xpath("./DD")
    return list(zip(dts, dds))


def _dl_to_plaintext(dl: etree._Element) -> str:
    parts: list[str] = []
    for dt, dd in _dl_items(dl):
        label = " ".join((dt.text or "").split())
        dd_text = _node_text(dd)
        parts.append(f"{label} {dd_text}".strip() if label else dd_text)
    return " ".join(part for part in parts if part).strip()


def _parse_nummer_dt(dt_text: str | None) -> str:
    text = (dt_text or "").strip()
    return text.rstrip(".") or text


def _parse_buchstabe_dt(dt_text: str | None) -> str:
    text = (dt_text or "").strip()
    match = re.match(r"^([a-zA-Z]+)\)", text)
    return match.group(1) if match else text.rstrip(")")


def _dl_dt_to_type_and_identifier(dt_text: str | None) -> tuple[LawStructureType, str]:
    text = (dt_text or "").strip()
    if re.match(r"^[a-zA-Z]+\)", text):
        return LawStructureType.BUCHSTABE, _parse_buchstabe_dt(dt_text)
    return LawStructureType.NUMMER, _parse_nummer_dt(dt_text)


def _parse_dl_recursive(dl: etree._Element, tree: etree._ElementTree) -> list[LawElement]:
    items: list[LawElement] = []
    for dt, dd in _dl_items(dl):
        item_type, identifier = _dl_dt_to_type_and_identifier(dt.text)
        dd_xpath = tree.getpath(dd)
        events = _iter_events_with_rec_and_dl(dd)

        item = LawElement(
            type=item_type,
            identifier=identifier,
            xpath=dd_xpath,
            text=_node_text(dd) or None,
            own_text=_event_text(events),
            xml_kind="DD",
        )
        for kind, value in events:
            if kind == "dl" and isinstance(value, etree._Element):
                item.children.extend(_parse_dl_recursive(value, tree))
        items.append(item)
    return items


def parse_paragraph_norm(norm: etree._Element, tree: etree._ElementTree) -> LawElement:
    norm_xpath = tree.getpath(norm)
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
    titel = norm.findtext(".//metadaten/titel")
    paragraph = LawElement(
        type=LawStructureType.PARAGRAPH,
        identifier=ParagraphIdentifier.from_enbez(enbez),
        xpath=norm_xpath,
        titel=titel,
        xml_kind="norm",
    )
    paragraphs = norm.findall("./textdaten/text/Content/P")

    def parse_p(p: etree._Element, parent_xpath: str) -> tuple[list[LawElement], str | None]:
        _ = parent_xpath
        events = _iter_events_with_rec_and_dl(p)
        children: list[LawElement] = []
        for kind, value in events:
            if kind == "dl" and isinstance(value, etree._Element):
                children.extend(_parse_dl_recursive(value, tree))
        return children, _event_text(events)

    if len(paragraphs) == 1:
        paragraph_xml = paragraphs[0]
        paragraph.text = _node_text(paragraph_xml)
        children, own_text = parse_p(paragraph_xml, tree.getpath(paragraph_xml))
        paragraph.own_text = own_text
        paragraph.children.extend(children)
        return paragraph

    paragraph.text = " ".join(_node_text(p) for p in paragraphs if _node_text(p))
    paragraph.own_text = None
    for index, paragraph_xml in enumerate(paragraphs, start=1):
        absatz_xpath = tree.getpath(paragraph_xml)
        paragraph_text = _node_text(paragraph_xml)
        children, own_text = parse_p(paragraph_xml, absatz_xpath)
        if not paragraph_text and own_text is None and not children:
            continue
        match = _ABSATZ_RE.match(paragraph_text)
        absatz_id = match.group(1) if match else str(index)
        absatz = LawElement(
            type=LawStructureType.ABSATZ,
            identifier=absatz_id,
            xpath=absatz_xpath,
            text=paragraph_text or None,
            own_text=own_text,
            xml_kind="P",
        )
        absatz.children.extend(children)
        paragraph.children.append(absatz)
    return paragraph


def parse_chapter_norm(norm: etree._Element, tree: etree._ElementTree) -> LawElement:
    norm_xpath = tree.getpath(norm)
    glied = norm.find(".//metadaten/gliederungseinheit")
    assert glied is not None
    identifier = ChapterIdentifier.from_gliederungseinheit(glied)
    return LawElement(
        type=LawStructureType.CHAPTER,
        identifier=identifier,
        xpath=norm_xpath,
        titel=identifier.titel,
        text=identifier.titel,
        own_text=identifier.titel,
        xml_kind="norm",
    )


def parse_toc_norm(norm: etree._Element, tree: etree._ElementTree) -> LawElement:
    norm_xpath = tree.getpath(norm)
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip() or "TOC"
    toc_text = _toc_text_from_norm(norm)
    toc = LawElement(
        type=LawStructureType.TOC,
        identifier=enbez,
        xpath=norm_xpath,
        text=toc_text or None,
        own_text=toc_text or None,
        xml_kind="norm",
    )
    toc.children.extend(build_toc_children(parse_toc_nodes(norm, tree)))
    return toc


def parse_block_norm(norm: etree._Element, tree: etree._ElementTree, fallback_index: int) -> LawElement:
    norm_xpath = tree.getpath(norm)
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
    identifier = enbez or f"block_{fallback_index}"
    content = norm.find("./textdaten/text/Content")
    text = _node_text(content) if content is not None else None
    return LawElement(
        type=LawStructureType.BLOCK,
        identifier=identifier,
        xpath=norm_xpath,
        text=text,
        own_text=text,
        xml_kind="norm",
    )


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
    return {
        id(norms[index])
        for _priority, index in selected.values()
    }


def _parse_raw_elements(tree: etree._ElementTree) -> list[LawElement]:
    raw_elements: list[LawElement] = []
    block_index = 0
    norms = [
        norm
        for norm in tree.xpath("/dokumente/norm")
        if isinstance(norm, etree._Element)
    ]
    canonical_toc_norm_ids = _canonical_toc_norm_ids(norms)
    for norm in norms:
        if norm.find(".//metadaten/gliederungseinheit") is not None:
            raw_elements.append(parse_chapter_norm(norm, tree))
            continue
        enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
        if _is_toc_like_norm(norm):
            if id(norm) in canonical_toc_norm_ids:
                raw_elements.append(parse_toc_norm(norm, tree))
            continue
        if enbez:
            raw_elements.append(parse_paragraph_norm(norm, tree))
            continue
        block_index += 1
        raw_elements.append(parse_block_norm(norm, tree, block_index))
    return raw_elements


def _nest_chapter_stream(elements: list[LawElement]) -> list[LawElement]:
    nested: list[LawElement] = []
    chapter_stack: list[LawElement] = []
    for element in elements:
        if element.type == LawStructureType.CHAPTER and isinstance(element.identifier, ChapterIdentifier):
            while len(chapter_stack) >= element.identifier.level:
                chapter_stack.pop()
            if chapter_stack:
                chapter_stack[-1].children.append(element)
            else:
                nested.append(element)
            chapter_stack.append(element)
            continue
        if chapter_stack:
            chapter_stack[-1].children.append(element)
        else:
            nested.append(element)
    return nested


def _stable_identifier_segment(identifier: str | ParagraphIdentifier | ChapterIdentifier) -> str:
    if isinstance(identifier, ParagraphIdentifier):
        return paragraph_identifier_segment(identifier) or "unknown"
    if isinstance(identifier, ChapterIdentifier):
        return identifier.kennzahl or identifier.bez or identifier.titel or "unknown"
    return identifier or "unknown"


def stable_key_segment(element: LawElement) -> str:
    return f"{element.type.value}:{_stable_identifier_segment(element.identifier)}"


def _iter_keyed_elements(
    elements: list[LawElement],
    parent_key: str | None = None,
) -> Iterator[tuple[str, LawElement]]:
    for segment, element in _keyed_sibling_segments(elements):
        key = segment if parent_key is None else f"{parent_key}/{segment}"
        yield key, element
        yield from _iter_keyed_elements(element.children, key)


def build_key_index(elements: list[LawElement]) -> dict[str, LawElement]:
    return dict(_iter_keyed_elements(elements))


def _element_fragment(tree: etree._ElementTree | None, element: LawElement) -> str | None:
    if tree is None or element.xml_kind == "REC_SLICE":
        return None
    try:
        matches = tree.xpath(element.xpath)
    except Exception:
        return None
    if not matches:
        return None
    return etree.tostring(matches[0], encoding="unicode")


def _combined_child_segments(
    left_children: list[LawElement],
    right_children: list[LawElement],
) -> list[str]:
    ordered: list[str] = []
    for segment, _child in _keyed_sibling_segments(left_children) + _keyed_sibling_segments(
        right_children
    ):
        if segment not in ordered:
            ordered.append(segment)
    return ordered


def _children_by_segment(children: list[LawElement]) -> dict[str, LawElement]:
    return {segment: child for segment, child in _keyed_sibling_segments(children)}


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


def _direct_text(element: LawElement) -> str:
    if "own_text" in element.model_fields_set:
        return element.own_text or ""
    return element.text or ""


class ConsolidatedLawStructure(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    schema_version: int = 1
    law: str | None = None
    date: str | None = None
    source_xml_path: str | None = None
    elements: list[LawElement] = Field(default_factory=list)
    source_tree: etree._ElementTree | None = Field(default=None, exclude=True, repr=False)

    @classmethod
    def from_tree(
        cls,
        tree: etree._ElementTree,
        *,
        source_path: str | None = None,
        law: str | None = None,
        date: str | None = None,
    ) -> "ConsolidatedLawStructure":
        return cls(
            law=law,
            date=date,
            source_xml_path=source_path,
            elements=_nest_chapter_stream(_parse_raw_elements(tree)),
            source_tree=tree,
        )

    @property
    def tree(self) -> etree._ElementTree | None:
        return self.source_tree

    def iter_keyed_elements(self) -> Iterator[tuple[str, LawElement]]:
        yield from _iter_keyed_elements(self.elements)

    def key_index(self) -> dict[str, LawElement]:
        return build_key_index(self.elements)

    def find_element_by_key(self, key: str) -> LawElement | None:
        return self.key_index().get(key)

    def xml_content(self, element: LawElement) -> str | None:
        tree = self.tree
        if tree is None:
            return None
        node = element.xml_element_from_tree(tree)
        if node is None:
            return None
        return etree.tostring(node, encoding="unicode", pretty_print=False)

    def xml_fragment(self, element: LawElement) -> str | None:
        return self.xml_content(element)

    def replace_xml_fragment(self, element: LawElement, new_fragment_xml: str) -> bool:
        tree = self.tree
        if tree is None:
            return False
        target = element.xml_element_from_tree(tree)
        if target is None:
            return False
        parent = target.getparent()
        if parent is None:
            return False
        try:
            new_node = etree.fromstring(new_fragment_xml.encode("utf-8"))
        except Exception:
            return False
        if new_node.tag != target.tag:
            return False
        new_node.tail = target.tail
        parent.replace(target, new_node)
        return True

    @property
    def paragraphs(self) -> list[LawElement]:
        return [
            element
            for _key, element in self.iter_keyed_elements()
            if element.type == LawStructureType.PARAGRAPH
        ]

    @property
    def toc(self) -> LawElement | None:
        for _key, element in self.iter_keyed_elements():
            if element.type == LawStructureType.TOC:
                return element
        return None

    def difference(
        self,
        other: "ConsolidatedLawStructure",
        *,
        ignored_attrs: list[str] | None = None,
    ) -> "OrderedDict[str, LawElementDifference]":
        _ = ignored_attrs

        diffs: "OrderedDict[str, LawElementDifference]" = OrderedDict()

        def mark_subtree(
            element: LawElement,
            *,
            key: str,
            change: LawElementDifference,
        ) -> None:
            diffs[key] = change
            for child_segment, child in _keyed_sibling_segments(element.children):
                child_key = f"{key}/{child_segment}"
                mark_subtree(child, key=child_key, change=change)

        def direct_changed(left: LawElement, right: LawElement) -> bool:
            if left.type != right.type:
                return True
            if _stable_identifier_segment(left.identifier) != _stable_identifier_segment(right.identifier):
                return True
            granular_toc = left.type == LawStructureType.TOC and (left.children or right.children)
            if granular_toc:
                return False
            if (left.titel or "") != (right.titel or ""):
                return True
            if _direct_text(left) != _direct_text(right):
                return True
            return False

        def compare(
            left: LawElement | None,
            right: LawElement | None,
            *,
            key: str,
        ) -> bool:
            if left is None and right is None:
                return False
            if left is None:
                assert right is not None
                mark_subtree(right, key=key, change=LawElementDifference.ADDED)
                return True
            if right is None:
                mark_subtree(left, key=key, change=LawElementDifference.REMOVED)
                return True

            subtree_changed = False
            left_children = _children_by_segment(left.children)
            right_children = _children_by_segment(right.children)
            for child_segment in _combined_child_segments(left.children, right.children):
                child_key = f"{key}/{child_segment}"
                if compare(left_children.get(child_segment), right_children.get(child_segment), key=child_key):
                    subtree_changed = True

            if direct_changed(left, right):
                diffs[key] = LawElementDifference.MODIFIED_DIRECTLY
                return True
            if subtree_changed:
                diffs[key] = LawElementDifference.MODIFIED_INDIRECTLY
                return True
            return False

        left_roots = _children_by_segment(self.elements)
        right_roots = _children_by_segment(other.elements)
        for root_segment in _combined_child_segments(self.elements, other.elements):
            compare(left_roots.get(root_segment), right_roots.get(root_segment), key=root_segment)
        return diffs


__all__ = [
    "ConsolidatedLawStructure",
    "build_key_index",
    "parse_paragraph_norm",
    "stable_key_segment",
    "split_occurrence_suffix",
]
