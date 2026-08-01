from __future__ import annotations

import re
from typing import Protocol

from lxml import etree

from mv_law.consolidated.toc.models import ParsedTocNode
from mv_law.consolidated.toc.normalization import (
    fallback_heading,
    normalize_text,
    parse_toc_label,
)


class TocParser(Protocol):
    parser_name: str

    def matches(self, norm: etree._Element, tree: etree._ElementTree) -> bool: ...

    def parse(self, norm: etree._Element, tree: etree._ElementTree) -> list[ParsedTocNode]: ...


def _node_text(element: etree._Element) -> str:
    text = etree.tostring(element, encoding="unicode", method="text")
    return normalize_text(text)


def _row_cells(row: etree._Element) -> list[str]:
    return [
        normalize_text(_node_text(entry))
        for entry in row.xpath("./entry")
        if isinstance(entry, etree._Element)
    ]


def _visible_cells(row: etree._Element) -> list[str]:
    return [cell for cell in _row_cells(row) if cell]


def _single_unclassified_row(row: etree._Element) -> str | None:
    cells = _visible_cells(row)
    if len(cells) != 1:
        return None
    if parse_toc_label(cells[0]) is not None:
        return None
    return cells[0]


class ContentTableTocParser:
    parser_name = "ContentTableTocParser"
    xml_shape = "content_table_row"
    output_fragment_kind = "row"
    example_key = "toc_table_content_v1"

    def matches(self, norm: etree._Element, tree: etree._ElementTree) -> bool:
        _ = tree
        enbez = normalize_text(norm.findtext(".//metadaten/enbez"))
        return enbez == "Inhaltsübersicht" and bool(_content_table_rows(norm))

    def parse(self, norm: etree._Element, tree: etree._ElementTree) -> list[ParsedTocNode]:
        rows = _content_table_rows(norm)
        return _parse_table_rows(
            rows,
            tree,
            parser_name=self.parser_name,
            xml_shape=self.xml_shape,
            output_fragment_kind=self.output_fragment_kind,
            example_key=self.example_key,
        )


class ContentEmbeddedTocParser:
    parser_name = "ContentEmbeddedTocParser"
    pair_xml_shape = "toc_ident_title_pair"
    pair_fragment_kind = "ident_title_pair"
    pair_example_key = "toc_ident_title_v1"
    row_xml_shape = "content_embedded_toc_row"
    row_fragment_kind = "row"
    row_example_key = "toc_content_embedded_v1"

    def matches(self, norm: etree._Element, tree: etree._ElementTree) -> bool:
        _ = tree
        return bool(norm.xpath("./textdaten/text/Content/TOC"))

    def parse(self, norm: etree._Element, tree: etree._ElementTree) -> list[ParsedTocNode]:
        nodes: list[ParsedTocNode] = []
        order = 0
        for toc in norm.xpath("./textdaten/text/Content/TOC"):
            if not isinstance(toc, etree._Element):
                continue
            children = [child for child in toc if isinstance(child, etree._Element)]
            index = 0
            while index < len(children):
                child = children[index]
                if child.tag == "Ident":
                    nodes.append(
                        self._ident_title_node(children, index, tree, source_order=order)
                    )
                    order += 1
                    index += 2 if _next_title(children, index) is not None else 1
                    continue
                if child.tag == "Title":
                    node = _heading_node_from_text(
                        _node_text(child),
                        tree.getpath(child),
                        source_order=order,
                        parser_name=self.parser_name,
                        xml_shape=self.row_xml_shape,
                        output_fragment_kind=self.row_fragment_kind,
                        example_key=self.row_example_key,
                        preserve_full_unclassified=child.get("Class") is None,
                    )
                    if node is not None:
                        nodes.append(node)
                        order += 1
                    index += 1
                    continue
                if child.tag == "table":
                    row_nodes = _parse_table_rows(
                        [
                            row
                            for row in child.xpath(".//row")
                            if isinstance(row, etree._Element)
                        ],
                        tree,
                        parser_name=self.parser_name,
                        xml_shape=self.row_xml_shape,
                        output_fragment_kind=self.row_fragment_kind,
                        example_key=self.row_example_key,
                    )
                    for node in row_nodes:
                        nodes.append(_with_source_order(node, order))
                        order += 1
                index += 1
        return nodes

    def _ident_title_node(
        self,
        children: list[etree._Element],
        index: int,
        tree: etree._ElementTree,
        *,
        source_order: int,
    ) -> ParsedTocNode:
        child = children[index]
        title_node = _next_title(children, index)
        label = normalize_text(_node_text(child))
        title = normalize_text(_node_text(title_node)) if title_node is not None else None
        parsed = parse_toc_label(label)
        if parsed is None:
            parsed = fallback_heading(
                label,
                ordinal=source_order + 1,
                level=_class_level(child) or 1,
            )
        xpaths = [tree.getpath(child)]
        if title_node is not None:
            xpaths.append(tree.getpath(title_node))
        return ParsedTocNode(
            kind="heading" if parsed.node_kind == "heading" else "entry",
            label=label,
            title=title or None,
            level=parsed.level,
            identifier=parsed.stable_identifier,
            entry_kind=parsed.entry_kind,
            heading_kind=parsed.heading_kind,
            xpath=xpaths[0],
            xml_node_xpaths=xpaths,
            source_parser=self.parser_name,
            xml_shape=self.pair_xml_shape,
            output_fragment_kind=self.pair_fragment_kind,
            example_key=self.pair_example_key,
            source_order=source_order,
        )


class TocTableParser:
    parser_name = "TocTableParser"
    xml_shape = "toc_table_row"
    output_fragment_kind = "row"
    example_key = "toc_table_native_v1"

    def matches(self, norm: etree._Element, tree: etree._ElementTree) -> bool:
        _ = tree
        return bool(norm.xpath("./textdaten/text/TOC//table//row"))

    def parse(self, norm: etree._Element, tree: etree._ElementTree) -> list[ParsedTocNode]:
        toc = norm.find("./textdaten/text/TOC")
        if toc is None:
            return []
        nodes: list[ParsedTocNode] = []
        order = 0
        children = [child for child in toc if isinstance(child, etree._Element)]
        index = 0
        while index < len(children):
            child = children[index]
            if child.tag == "Ident":
                consume_title = _should_pair_ident_title(child) and _next_title(children, index) is not None
                nodes.append(
                    _ident_title_node(
                        children,
                        index,
                        tree,
                        source_order=order,
                        parser_name=self.parser_name,
                        xml_shape="toc_ident_title_pair",
                        output_fragment_kind="ident_title_pair",
                        example_key="toc_ident_title_v1",
                        consume_title=consume_title,
                    )
                )
                order += 1
                index += 2 if consume_title else 1
                continue
            if not isinstance(child, etree._Element):
                index += 1
                continue
            if child.tag == "Title":
                node = _heading_node_from_text(
                    _node_text(child),
                    tree.getpath(child),
                    source_order=order,
                    parser_name=self.parser_name,
                    xml_shape=self.xml_shape,
                    output_fragment_kind=self.output_fragment_kind,
                    example_key=self.example_key,
                    preserve_full_unclassified=child.get("Class") is None,
                )
                if node is not None:
                    nodes.append(node)
                    order += 1
                index += 1
                continue
            if child.tag != "table":
                index += 1
                continue
            rows = [
                row
                for row in child.xpath(".//row")
                if isinstance(row, etree._Element)
            ]
            table_nodes = _parse_table_rows(
                rows,
                tree,
                parser_name=self.parser_name,
                xml_shape=self.xml_shape,
                output_fragment_kind=self.output_fragment_kind,
                example_key=self.example_key,
            )
            for node in table_nodes:
                nodes.append(_with_source_order(node, order))
                order += 1
            index += 1
        return nodes


class IdentTitleTocParser:
    parser_name = "IdentTitleTocParser"
    xml_shape = "toc_ident_title_pair"
    output_fragment_kind = "ident_title_pair"
    example_key = "toc_ident_title_v1"

    def matches(self, norm: etree._Element, tree: etree._ElementTree) -> bool:
        _ = tree
        return bool(norm.xpath("./textdaten/text/TOC/Ident")) and not bool(
            norm.xpath("./textdaten/text/TOC//table")
        )

    def parse(self, norm: etree._Element, tree: etree._ElementTree) -> list[ParsedTocNode]:
        toc = norm.find("./textdaten/text/TOC")
        if toc is None:
            return []
        children = [child for child in toc if isinstance(child, etree._Element)]
        nodes: list[ParsedTocNode] = []
        order = 0
        index = 0
        while index < len(children):
            child = children[index]
            if child.tag != "Ident":
                index += 1
                continue
            consume_title = _should_pair_ident_title(child) and _next_title(children, index) is not None
            nodes.append(
                _ident_title_node(
                    children,
                    index,
                    tree,
                    source_order=order,
                    parser_name=self.parser_name,
                    xml_shape=self.xml_shape,
                    output_fragment_kind=self.output_fragment_kind,
                    example_key=self.example_key,
                    consume_title=consume_title,
                )
            )
            order += 1
            index += 2 if consume_title else 1
        return nodes


def parse_toc_nodes(norm: etree._Element, tree: etree._ElementTree) -> list[ParsedTocNode]:
    nodes: list[ParsedTocNode] = []
    for parser in (
        IdentTitleTocParser(),
        TocTableParser(),
        ContentEmbeddedTocParser(),
        ContentTableTocParser(),
    ):
        if parser.matches(norm, tree):
            nodes.extend(parser.parse(norm, tree))
    return nodes


def _content_table_rows(norm: etree._Element) -> list[etree._Element]:
    return [
        row
        for row in norm.xpath("./textdaten/text/Content//table[not(ancestor::TOC)]//row")
        if isinstance(row, etree._Element)
    ]


def _next_title(children: list[etree._Element], index: int) -> etree._Element | None:
    if index + 1 >= len(children):
        return None
    candidate = children[index + 1]
    return candidate if candidate.tag == "Title" else None


def _should_pair_ident_title(node: etree._Element) -> bool:
    parsed = parse_toc_label(_node_text(node))
    if parsed is None:
        return False
    return parsed.node_kind == "entry" or parsed.heading_kind != "heading"


def _ident_title_node(
    children: list[etree._Element],
    index: int,
    tree: etree._ElementTree,
    *,
    source_order: int,
    parser_name: str,
    xml_shape: str,
    output_fragment_kind: str,
    example_key: str,
    consume_title: bool,
) -> ParsedTocNode:
    child = children[index]
    title_node = _next_title(children, index) if consume_title else None
    label = normalize_text(_node_text(child))
    title = normalize_text(_node_text(title_node)) if title_node is not None else None
    parsed = parse_toc_label(label)
    if parsed is None:
        parsed = fallback_heading(
            label,
            ordinal=source_order + 1,
            level=_class_level(child) or 1,
        )
    level = _class_level(child) or parsed.level
    xpaths = [tree.getpath(child)]
    if title_node is not None:
        xpaths.append(tree.getpath(title_node))
    return ParsedTocNode(
        kind="heading" if parsed.node_kind == "heading" else "entry",
        label=label,
        title=title or None,
        level=level,
        identifier=parsed.stable_identifier,
        entry_kind=parsed.entry_kind,
        heading_kind=parsed.heading_kind,
        xpath=xpaths[0],
        xml_node_xpaths=xpaths,
        source_parser=parser_name,
        xml_shape=xml_shape,
        output_fragment_kind=output_fragment_kind,
        example_key=example_key,
        source_order=source_order,
    )


def _parse_table_rows(
    rows: list[etree._Element],
    tree: etree._ElementTree,
    *,
    parser_name: str,
    xml_shape: str,
    output_fragment_kind: str,
    example_key: str,
) -> list[ParsedTocNode]:
    nodes: list[ParsedTocNode] = []
    index = 0
    order = 0
    while index < len(rows):
        row = rows[index]
        cells = _visible_cells(row)
        if not cells:
            index += 1
            continue

        label = cells[0]
        title = " | ".join(cells[1:]) if len(cells) > 1 else None
        parsed = parse_toc_label(label)
        consumed_title_row: etree._Element | None = None

        if (
            parsed is not None
            and parsed.node_kind == "heading"
            and not title
            and index + 1 < len(rows)
        ):
            next_title = _single_unclassified_row(rows[index + 1])
            if next_title:
                title = next_title
                consumed_title_row = rows[index + 1]

        if parsed is None:
            parsed = fallback_heading(label, ordinal=order + 1)

        xpaths = [tree.getpath(row)]
        if consumed_title_row is not None:
            xpaths.append(tree.getpath(consumed_title_row))

        nodes.append(
            ParsedTocNode(
                kind="heading" if parsed.node_kind == "heading" else "entry",
                label=label,
                title=title or None,
                level=parsed.level,
                identifier=parsed.stable_identifier,
                entry_kind=parsed.entry_kind,
                heading_kind=parsed.heading_kind,
                xpath=xpaths[0],
                xml_node_xpaths=xpaths,
                source_parser=parser_name,
                xml_shape=xml_shape,
                output_fragment_kind=output_fragment_kind,
                example_key=example_key,
                source_order=order,
            )
        )
        order += 1
        index += 2 if consumed_title_row is not None else 1
    return nodes


def _heading_node_from_text(
    text: str,
    xpath: str,
    *,
    source_order: int,
    parser_name: str,
    xml_shape: str,
    output_fragment_kind: str,
    example_key: str,
    preserve_full_unclassified: bool = False,
) -> ParsedTocNode | None:
    label, title = (
        (normalize_text(text), None)
        if preserve_full_unclassified
        else _split_heading_text(text)
    )
    parsed = parse_toc_label(label)
    if parsed is None:
        parsed = fallback_heading(label, ordinal=source_order + 1)
    return ParsedTocNode(
        kind="heading",
        label=label,
        title=title,
        level=parsed.level,
        identifier=parsed.stable_identifier,
        heading_kind=parsed.heading_kind,
        xpath=xpath,
        xml_node_xpaths=[xpath],
        source_parser=parser_name,
        xml_shape=xml_shape,
        output_fragment_kind=output_fragment_kind,
        example_key=example_key,
        source_order=source_order,
    )


def _split_heading_text(text: str) -> tuple[str, str | None]:
    normalized = normalize_text(text)
    match = re.match(
        r"^([IVXLCDM]+\.|\d+[a-zA-Z]?\.|[a-zA-Z]\))\s+(.+)$",
        normalized,
    )
    if match:
        return match.group(1), match.group(2)
    return normalized, None


def _with_source_order(node: ParsedTocNode, source_order: int) -> ParsedTocNode:
    return ParsedTocNode(
        kind=node.kind,
        label=node.label,
        title=node.title,
        level=node.level,
        identifier=node.identifier,
        xpath=node.xpath,
        source_parser=node.source_parser,
        xml_shape=node.xml_shape,
        output_fragment_kind=node.output_fragment_kind,
        example_key=node.example_key,
        source_order=source_order,
        entry_kind=node.entry_kind,
        heading_kind=node.heading_kind,
        xml_node_xpaths=node.xml_node_xpaths,
    )


def _class_level(node: etree._Element) -> int | None:
    value = node.get("Class") or ""
    match = re.fullmatch(r"S(\d+)", value.strip())
    if not match:
        return None
    return max(1, 6 - int(match.group(1)))
