"""Standard-library re-implementation of the canonical statute tree and its diff.

Provides from_xml_path (canonical tree of a snapshot), build_reference_diff (reference
diff of a window), metric_key ("canonical_v1" key normalisation) and the change kinds
(ADDED, REMOVED, MODIFIED_DIRECTLY, MODIFIED_INDIRECTLY, DIRECT_CHANGE_KINDS).
Imported by build_unit_table.py. It is written independently of the package, so that the
per-unit results have a second code path.

Command line (dump of one window), from the root of the repository:

    python3 analysis/units/reference_diff.py --law bgb \
        --from-xml data/snapshots/bgb/2019-07-02.xml \
        --to-xml data/snapshots/bgb/2019-12-02.xml [--out reference_diff.json]

Inputs : two Gesetze-im-Internet XML snapshots of one statute (data/snapshots/<law>/).
Outputs: with --out, a JSON file with the reference diff (key -> change kind and own
         texts); in any case a short count summary on standard output.

What is re-implemented, and from which source file (read, never imported):
  * mv_law/application/canonical/importer.py      (XML -> canonical tree)
  * mv_law/application/canonical/models.py        (difference(), direct_text())
  * mv_law/application/canonical/diff.py          (evidence per changed key)
  * mv_law/application/canonical/scope_config.py and
    mv_law/application/canonical/canonical_application_scope.yaml
    (table of contents excluded for bgb and hgb; annexes excluded)
  * mv_law/consolidated/identifiers.py            (paragraph and chapter identifiers)
  * mv_law/consolidated/toc/{parsers,normalization,tree_builder,models}.py
  * mv_law/consolidated/structure.py              (stable_key_segment only)
  * mv_law/matcher_graph/application_provenance/metrics.py (metric key)

Differences to the original that are handled explicitly:
  * The original parses with lxml and XMLParser(remove_blank_text=True). This
    module parses with xml.etree.ElementTree and then removes whitespace-only
    text nodes with the rule libxml2 applies when no DTD is loaded
    (parser.c, areBlanks): a whitespace-only chunk is dropped unless xml:space
    is "preserve", unless character data was already delivered in the same
    element, and unless it is the only content of an element without children.
  * lxml's tostring(method="text") includes the tail of the element; node_text()
    does the same.
  * The released snapshots contain no comments, processing instructions or
    CDATA sections (checked with grep), so the different handling
    of such nodes in lxml and ElementTree cannot matter.

No third-party package is used. Output is deterministic.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict

XML_SPACE_ATTR = "{http://www.w3.org/XML/1998/namespace}space"

# Scope of the canonical application structure (canonical_application_scope.yaml).
EXCLUDE_TOC_FOR_LAWS = ("bgb", "hgb")
EXCLUDE_ANNEXES = True

ADDED = "added"
REMOVED = "removed"
MODIFIED_DIRECTLY = "modified_directly"
MODIFIED_INDIRECTLY = "modified_indirectly"
DIRECT_CHANGE_KINDS = (ADDED, REMOVED, MODIFIED_DIRECTLY)

_ABSATZ_RE = re.compile(r"^\s*\((\d+[a-zA-Z]?)\)\s*")
_WS_RE = re.compile(r"\s+")


# --------------------------------------------------------------------------
# XML loading with libxml2-style removal of ignorable whitespace
# --------------------------------------------------------------------------


def _is_xml_blank(value):
    """True for a non-empty string of XML blanks only (0x20, 0x9, 0xA, 0xD)."""
    return bool(value) and all(char in " \t\n\r" for char in value)


def _remove_blank_text(elem, inherited_space):
    """Emulate libxml2 XML_PARSE_NOBLANKS without DTD information.

    space values follow libxml2: -1 unknown, 0 xml:space="default",
    1 xml:space="preserve", -2 character data already delivered in this element.
    """
    space = inherited_space
    declared = elem.get(XML_SPACE_ATTR)
    if declared == "default":
        space = 0
    elif declared == "preserve":
        space = 1
    children = list(elem)
    first_child_is_text = False
    text = elem.text
    if text:
        # No child node exists yet and the next token opens a child element.
        if _is_xml_blank(text) and space not in (1, -2) and children:
            elem.text = None
        else:
            first_child_is_text = True
            if space == -1:
                space = -2
    for child in children:
        _remove_blank_text(child, -1 if space == -2 else space)
        tail = child.tail
        if not tail:
            continue
        if _is_xml_blank(tail) and space not in (1, -2) and not first_child_is_text:
            child.tail = None
        elif space == -1:
            space = -2


def load_xml(path):
    """Parse a snapshot and return (root, parent_map)."""
    tree = ET.parse(path)
    root = tree.getroot()
    _remove_blank_text(root, -1)
    parent_map = {}
    for parent in root.iter():
        for child in parent:
            parent_map[child] = parent
    return root, parent_map


def node_text_raw(element):
    """lxml etree.tostring(element, method="text") equivalent (includes the tail)."""
    return "".join(element.itertext()) + (element.tail or "")


def normalize_plain_text(value):
    """Text with no-break spaces and whitespace runs as one space, ends stripped."""
    if not value:
        return ""
    return _WS_RE.sub(" ", value.replace("\xa0", " ")).strip()


def node_text(element):
    """Normalised text of an element, its tail included."""
    return normalize_plain_text(node_text_raw(element))


# --------------------------------------------------------------------------
# Identifiers (mv_law/consolidated/identifiers.py)
# --------------------------------------------------------------------------


def _paragraph_parse_single(enbez):
    raw = (enbez or "").strip()
    with_section = re.search(r"§+\s*(\d+[a-zA-Z]?)", raw)
    if with_section:
        return with_section.group(1)
    plain = re.fullmatch(r"(\d+[a-zA-Z]?)", raw)
    return plain.group(1) if plain else None


def paragraph_identifier_segment_from_enbez(enbez):
    """paragraph_identifier_segment(ParagraphIdentifier.from_enbez(enbez))."""
    raw = (enbez or "").strip()
    range_patterns = [
        r"§+\s*(\d+[a-zA-Z]?)\s*bis\s*(\d+[a-zA-Z]?)",
        r"§+\s*(\d+[a-zA-Z]?)\s*[-–]\s*(\d+[a-zA-Z]?)",
    ]
    for pattern in range_patterns:
        match = re.search(pattern, raw, re.IGNORECASE)
        if match:
            start, end = match.group(1), match.group(2)
            return f"{start or ''}-{end or ''}".strip("-")
    start = _paragraph_parse_single(raw)
    return start or (raw.strip() if raw else "")


_PARAGRAPH_TOKEN_RE = re.compile(r"^(\d+)([a-zA-Z]*)$")


def parse_paragraph_token(token):
    """(number, lower-case letter suffix) of a token such as "12a"; None otherwise."""
    match = _PARAGRAPH_TOKEN_RE.fullmatch((token or "").strip())
    if not match:
        return None
    return (int(match.group(1)), match.group(2).lower())


def paragraph_suffix_rank(suffix):
    """Rank of a letter suffix ("" 0, a 1, ..., z 26, aa 27, ...); -1 for other text."""
    s = (suffix or "").strip().lower()
    if not s:
        return 0
    rank = 0
    for ch in s:
        if not ("a" <= ch <= "z"):
            return -1
        rank = rank * 26 + (ord(ch) - ord("a") + 1)
    return rank


def paragraph_suffix_from_rank(rank):
    """Letter suffix of a rank (inverse of paragraph_suffix_rank)."""
    if rank <= 0:
        return ""
    chars = []
    n = rank
    while n > 0:
        n -= 1
        chars.append(chr(ord("a") + (n % 26)))
        n //= 26
    return "".join(reversed(chars))


def paragraph_sort_key(token):
    """Sort key of a paragraph token: number, suffix rank, text; unparsable last."""
    parsed = parse_paragraph_token(token)
    if parsed is None:
        return (10**9, 10**9, (token or "").lower())
    rank = paragraph_suffix_rank(parsed[1])
    return (parsed[0], 10**9 if rank < 0 else rank, (token or "").lower())


def compare_paragraph_tokens(left, right):
    """-1, 0 or 1 by paragraph_sort_key."""
    left_key = paragraph_sort_key(left)
    right_key = paragraph_sort_key(right)
    if left_key == right_key:
        return 0
    return -1 if left_key < right_key else 1


def paragraph_range_tokens(start, end, max_tokens=500):
    """Every paragraph token from start to end, or None for an invalid or long range."""
    if compare_paragraph_tokens(start, end) > 0:
        return None
    start_parts = parse_paragraph_token(start)
    end_parts = parse_paragraph_token(end)
    if start_parts is None or end_parts is None:
        return None
    start_num, start_suffix = start_parts
    end_num, end_suffix = end_parts
    start_rank = paragraph_suffix_rank(start_suffix)
    end_rank = paragraph_suffix_rank(end_suffix)
    if start_rank < 0 or end_rank < 0:
        return None
    tokens = []
    if start_num == end_num:
        for rank in range(start_rank, end_rank + 1):
            tokens.append(f"{start_num}{paragraph_suffix_from_rank(rank)}")
            if len(tokens) > max_tokens:
                return None
        return tokens
    tokens.append(f"{start_num}{paragraph_suffix_from_rank(start_rank)}")
    for number in range(start_num + 1, end_num):
        tokens.append(str(number))
        if len(tokens) > max_tokens:
            return None
    for rank in range(0, end_rank + 1):
        tokens.append(f"{end_num}{paragraph_suffix_from_rank(rank)}")
        if len(tokens) > max_tokens:
            return None
    return tokens


# --------------------------------------------------------------------------
# Table-of-contents labels (mv_law/consolidated/toc/normalization.py)
# --------------------------------------------------------------------------

_TOC_PARAGRAPH_RE = re.compile(r"^§+\s*(\d+[a-zA-Z]?)\b")
_TOC_PARAGRAPH_RANGE_RE = re.compile(
    r"^§§?\s*(\d+[a-zA-Z]?)\s*(?:bis|[-–])\s*(\d+[a-zA-Z]?)\b", re.IGNORECASE
)
_TOC_PARAGRAPH_LIST_RE = re.compile(r"^§§\s*((?:\d+[a-zA-Z]?\s*,\s*)+\d+[a-zA-Z]?)\b")
_TOC_ANLAGE_RE = re.compile(r"^Anlage\s+([A-Za-z0-9]+)\b", re.IGNORECASE)
_TOC_ROMAN_RE = re.compile(r"^[IVXLCDM]+\.$", re.IGNORECASE)
_TOC_NUMBER_HEADING_RE = re.compile(r"^\d+[a-zA-Z]?\.$")
_TOC_LETTER_HEADING_RE = re.compile(r"^[a-zA-Z]\)$")

_ORDINALS = {
    "erste": "1",
    "erster": "1",
    "erstes": "1",
    "zweite": "2",
    "zweiter": "2",
    "zweites": "2",
    "dritte": "3",
    "dritter": "3",
    "drittes": "3",
    "vierte": "4",
    "vierter": "4",
    "viertes": "4",
    "fünfte": "5",
    "fünfter": "5",
    "fünftes": "5",
    "sechste": "6",
    "sechster": "6",
    "sechstes": "6",
    "siebte": "7",
    "siebter": "7",
    "siebtes": "7",
    "achte": "8",
    "achter": "8",
    "achtes": "8",
    "neunte": "9",
    "neunter": "9",
    "neuntes": "9",
    "zehnte": "10",
    "zehnter": "10",
    "zehntes": "10",
}

_HEADING_KINDS = {
    "buch": ("Buch", 1),
    "teil": ("Teil", 1),
    "kapitel": ("Kapitel", 2),
    "abschnitt": ("Abschnitt", 2),
    "unterabschnitt": ("Unterabschnitt", 3),
    "titel": ("Titel", 3),
    "untertitel": ("Untertitel", 4),
    "unterkapitel": ("Unterkapitel", 6),
}


def toc_normalize_text(value):
    """Text with no-break spaces and whitespace runs collapsed; "" for None."""
    return _WS_RE.sub(" ", (value or "").replace("\xa0", " ")).strip()


def toc_normalize_slug(value):
    """Slug: non-alphanumeric runs as "-" (umlauts and ß kept); "unknown" if empty."""
    text = toc_normalize_text(value)
    text = re.sub(r"[^0-9A-Za-zÄÖÜäöüß]+", "-", text).strip("-")
    return text or "unknown"


def _toc_label(
    node_kind, stable_identifier, level=1, label="", entry_kind=None, heading_kind=None
):
    return {
        "node_kind": node_kind,
        "stable_identifier": stable_identifier,
        "level": level,
        "label": label,
        "entry_kind": entry_kind,
        "heading_kind": heading_kind,
    }


def _toc_paragraph_range_identifier(text):
    range_match = _TOC_PARAGRAPH_RANGE_RE.match(text)
    if range_match:
        start, end = range_match.groups()
        if compare_paragraph_tokens(start, end) <= 0:
            return f"{start}-{end}"
        return f"{end}-{start}"
    list_match = _TOC_PARAGRAPH_LIST_RE.match(text)
    if not list_match:
        return None
    tokens = [
        token.strip() for token in list_match.group(1).split(",") if token.strip()
    ]
    if len(tokens) < 2:
        return None
    sorted_tokens = sorted(tokens, key=paragraph_sort_key)
    if paragraph_range_tokens(sorted_tokens[0], sorted_tokens[-1]) == sorted_tokens:
        return f"{sorted_tokens[0]}-{sorted_tokens[-1]}"
    return "+".join(sorted_tokens)


def _toc_parse_heading(text):
    kind_pattern = (
        "Unterabschnitt|Unterkapitel|Untertitel|Abschnitt|Kapitel|Titel|Buch|Teil"
    )
    match = re.match(rf"^(?P<kind>{kind_pattern})\s+(?P<id>.+)$", text, re.IGNORECASE)
    if not match:
        ordinal_match = re.match(
            r"^(?P<ordinal>[A-Za-zÄÖÜäöüß]+)\s+" rf"(?P<kind>{kind_pattern})$",
            text,
            re.IGNORECASE,
        )
        if not ordinal_match:
            return None
        kind_raw = ordinal_match.group("kind")
        ident_raw = _ORDINALS.get(ordinal_match.group("ordinal").lower())
        if ident_raw is None:
            return None
    else:
        kind_raw = match.group("kind")
        ident_raw = toc_normalize_text(match.group("id")).rstrip(".")
    kind_key = kind_raw.lower()
    display, level = _HEADING_KINDS[kind_key]
    ident = _ORDINALS.get(ident_raw.lower(), ident_raw)
    ident = toc_normalize_slug(ident)
    return _toc_label(
        "heading", f"{display}-{ident}", level=level, label=text, heading_kind=kind_key
    )


def parse_toc_label(label):
    """Kind, identifier and level of a table-of-contents label; None if unclassified."""
    text = toc_normalize_text(label)
    if not text:
        return None
    paragraph_range = _toc_paragraph_range_identifier(text)
    if paragraph_range:
        return _toc_label(
            "entry", f"Paragraph-{paragraph_range}", label=text, entry_kind="paragraph"
        )
    paragraph = _TOC_PARAGRAPH_RE.match(text)
    if paragraph:
        return _toc_label(
            "entry",
            f"Paragraph-{paragraph.group(1)}",
            label=text,
            entry_kind="paragraph",
        )
    anlage = _TOC_ANLAGE_RE.match(text)
    if anlage:
        identifier = toc_normalize_slug(anlage.group(1))
        return _toc_label(
            "entry", f"Anlage-{identifier}", label=text, entry_kind="anlage"
        )
    heading = _toc_parse_heading(text)
    if heading is not None:
        return heading
    if _TOC_ROMAN_RE.match(text):
        return _toc_label(
            "heading",
            f"Heading-{text.rstrip('.')}",
            level=1,
            label=text,
            heading_kind="heading",
        )
    if _TOC_NUMBER_HEADING_RE.match(text):
        return _toc_label(
            "heading",
            f"Heading-{text.rstrip('.')}",
            level=2,
            label=text,
            heading_kind="heading",
        )
    if _TOC_LETTER_HEADING_RE.match(text):
        return _toc_label(
            "heading",
            f"Heading-{text.rstrip(')')}",
            level=3,
            label=text,
            heading_kind="heading",
        )
    return None


def toc_fallback_heading(label, level=1):
    """Heading whose identifier is the slug of its own label."""
    slug = toc_normalize_slug(label)
    return _toc_label(
        "heading",
        f"Heading-{slug}",
        level=level,
        label=toc_normalize_text(label),
        heading_kind="heading",
    )


# --------------------------------------------------------------------------
# Table-of-contents parsers (mv_law/consolidated/toc/parsers.py)
# --------------------------------------------------------------------------


def _toc_node(kind, label, title, level, identifier):
    return {
        "kind": kind,
        "label": label,
        "title": title,
        "level": level,
        "identifier": identifier,
    }


def _row_cells(row):
    return [toc_normalize_text(node_text(entry)) for entry in row.findall("./entry")]


def _visible_cells(row):
    return [cell for cell in _row_cells(row) if cell]


def _single_unclassified_row(row):
    cells = _visible_cells(row)
    if len(cells) != 1:
        return None
    if parse_toc_label(cells[0]) is not None:
        return None
    return cells[0]


def _class_level(node):
    value = node.get("Class") or ""
    match = re.fullmatch(r"S(\d+)", value.strip())
    if not match:
        return None
    return max(1, 6 - int(match.group(1)))


def _next_title(children, index):
    if index + 1 >= len(children):
        return None
    candidate = children[index + 1]
    return candidate if candidate.tag == "Title" else None


def _should_pair_ident_title(node):
    parsed = parse_toc_label(node_text(node))
    if parsed is None:
        return False
    return parsed["node_kind"] == "entry" or parsed["heading_kind"] != "heading"


def _split_heading_text(text):
    normalized = toc_normalize_text(text)
    match = re.match(r"^([IVXLCDM]+\.|\d+[a-zA-Z]?\.|[a-zA-Z]\))\s+(.+)$", normalized)
    if match:
        return match.group(1), match.group(2)
    return normalized, None


def _heading_node_from_text(text, preserve_full_unclassified=False):
    if preserve_full_unclassified:
        label, title = toc_normalize_text(text), None
    else:
        label, title = _split_heading_text(text)
    parsed = parse_toc_label(label)
    if parsed is None:
        parsed = toc_fallback_heading(label)
    return _toc_node(
        "heading", label, title, parsed["level"], parsed["stable_identifier"]
    )


def _parse_table_rows(rows):
    nodes = []
    index = 0
    while index < len(rows):
        row = rows[index]
        cells = _visible_cells(row)
        if not cells:
            index += 1
            continue
        label = cells[0]
        title = " | ".join(cells[1:]) if len(cells) > 1 else None
        parsed = parse_toc_label(label)
        consumed_title_row = False
        if (
            parsed is not None
            and parsed["node_kind"] == "heading"
            and not title
            and index + 1 < len(rows)
        ):
            next_title = _single_unclassified_row(rows[index + 1])
            if next_title:
                title = next_title
                consumed_title_row = True
        if parsed is None:
            parsed = toc_fallback_heading(label)
        nodes.append(
            _toc_node(
                "heading" if parsed["node_kind"] == "heading" else "entry",
                label,
                title or None,
                parsed["level"],
                parsed["stable_identifier"],
            )
        )
        index += 2 if consumed_title_row else 1
    return nodes


def _ident_title_node_generic(children, index, consume_title):
    """Module-level _ident_title_node of parsers.py (TocTableParser,
    IdentTitleTocParser)."""
    child = children[index]
    title_node = _next_title(children, index) if consume_title else None
    label = toc_normalize_text(node_text(child))
    title = (
        toc_normalize_text(node_text(title_node)) if title_node is not None else None
    )
    parsed = parse_toc_label(label)
    if parsed is None:
        parsed = toc_fallback_heading(label, level=_class_level(child) or 1)
    level = _class_level(child) or parsed["level"]
    return _toc_node(
        "heading" if parsed["node_kind"] == "heading" else "entry",
        label,
        title or None,
        level,
        parsed["stable_identifier"],
    )


def _ident_title_node_embedded(children, index):
    """ContentEmbeddedTocParser._ident_title_node (level taken from the parsed
    label)."""
    child = children[index]
    title_node = _next_title(children, index)
    label = toc_normalize_text(node_text(child))
    title = (
        toc_normalize_text(node_text(title_node)) if title_node is not None else None
    )
    parsed = parse_toc_label(label)
    if parsed is None:
        parsed = toc_fallback_heading(label, level=_class_level(child) or 1)
    return _toc_node(
        "heading" if parsed["node_kind"] == "heading" else "entry",
        label,
        title or None,
        parsed["level"],
        parsed["stable_identifier"],
    )


def _has_toc_ancestor(element, stop, parent_map):
    node = parent_map.get(element)
    while node is not None and node is not stop:
        if node.tag == "TOC":
            return True
        node = parent_map.get(node)
    return False


def _content_tables_outside_toc(norm, parent_map):
    tables = []
    for content in norm.findall("./textdaten/text/Content"):
        for table in content.iter("table"):
            if not _has_toc_ancestor(table, content, parent_map):
                tables.append(table)
    return tables


def _content_table_rows(norm, parent_map):
    """./textdaten/text/Content//table[not(ancestor::TOC)]//row in document order, no
    duplicates."""
    rows = []
    seen = set()
    for table in _content_tables_outside_toc(norm, parent_map):
        for row in table.iter("row"):
            if row is table:
                continue
            if id(row) not in seen:
                seen.add(id(row))
                rows.append(row)
    return rows


def _descendant_rows(table):
    return [row for row in table.iter("row") if row is not table]


def _parse_ident_title_toc(norm):
    toc = norm.find("./textdaten/text/TOC")
    if toc is None:
        return []
    children = list(toc)
    nodes = []
    index = 0
    while index < len(children):
        child = children[index]
        if child.tag != "Ident":
            index += 1
            continue
        consume_title = (
            _should_pair_ident_title(child) and _next_title(children, index) is not None
        )
        nodes.append(_ident_title_node_generic(children, index, consume_title))
        index += 2 if consume_title else 1
    return nodes


def _parse_toc_table(norm):
    toc = norm.find("./textdaten/text/TOC")
    if toc is None:
        return []
    nodes = []
    children = list(toc)
    index = 0
    while index < len(children):
        child = children[index]
        if child.tag == "Ident":
            consume_title = (
                _should_pair_ident_title(child)
                and _next_title(children, index) is not None
            )
            nodes.append(_ident_title_node_generic(children, index, consume_title))
            index += 2 if consume_title else 1
            continue
        if child.tag == "Title":
            nodes.append(
                _heading_node_from_text(
                    node_text(child),
                    preserve_full_unclassified=child.get("Class") is None,
                )
            )
            index += 1
            continue
        if child.tag != "table":
            index += 1
            continue
        nodes.extend(_parse_table_rows(_descendant_rows(child)))
        index += 1
    return nodes


def _parse_content_embedded_toc(norm):
    nodes = []
    for toc in norm.findall("./textdaten/text/Content/TOC"):
        children = list(toc)
        index = 0
        while index < len(children):
            child = children[index]
            if child.tag == "Ident":
                nodes.append(_ident_title_node_embedded(children, index))
                index += 2 if _next_title(children, index) is not None else 1
                continue
            if child.tag == "Title":
                nodes.append(
                    _heading_node_from_text(
                        node_text(child),
                        preserve_full_unclassified=child.get("Class") is None,
                    )
                )
                index += 1
                continue
            if child.tag == "table":
                nodes.extend(_parse_table_rows(_descendant_rows(child)))
            index += 1
    return nodes


def parse_toc_nodes(norm, parent_map):
    """parse_toc_nodes(): every matching parser contributes, in the original order."""
    nodes = []
    tocs = norm.findall("./textdaten/text/TOC")
    toc_has_ident = any(toc.find("./Ident") is not None for toc in tocs)
    toc_has_table = any(True for toc in tocs for _ in toc.iter("table"))
    toc_has_table_row = False
    for toc in tocs:
        for table in toc.iter("table"):
            if any(row is not table for row in table.iter("row")):
                toc_has_table_row = True
                break
        if toc_has_table_row:
            break
    # IdentTitleTocParser: TOC/Ident present and no table below TOC.
    if toc_has_ident and not toc_has_table:
        nodes.extend(_parse_ident_title_toc(norm))
    # TocTableParser: ./textdaten/text/TOC//table//row
    if toc_has_table_row:
        nodes.extend(_parse_toc_table(norm))
    # ContentEmbeddedTocParser: ./textdaten/text/Content/TOC
    if norm.findall("./textdaten/text/Content/TOC"):
        nodes.extend(_parse_content_embedded_toc(norm))
    # ContentTableTocParser: enbez == Inhaltsübersicht and content table rows outside
    # TOC.
    enbez = toc_normalize_text(norm.findtext(".//metadaten/enbez"))
    if enbez == "Inhaltsübersicht":
        rows = _content_table_rows(norm, parent_map)
        if rows:
            nodes.extend(_parse_table_rows(rows))
    return nodes


# --------------------------------------------------------------------------
# Canonical tree (mv_law/application/canonical/importer.py and models.py)
# --------------------------------------------------------------------------


class Node:
    """CanonicalNode. content is a list of ("text", str) or ("child", Node)."""

    __slots__ = (
        "node_type",
        "identifier",
        "key",
        "title",
        "text",
        "own_text",
        "content",
        "children",
    )

    def __init__(self, node_type, identifier, title=None):
        self.node_type = node_type
        self.identifier = identifier or "unknown"
        self.key = None
        self.title = title
        self.text = None
        self.own_text = None
        self.content = []
        self.children = []

    @property
    def segment(self):
        return self.key.rsplit("/", 1)[-1]

    def direct_text(self):
        if self.own_text is not None:
            return self.own_text
        if self.content:
            return " ".join(
                part[1] or "" for part in self.content if part[0] == "text" and part[1]
            ).strip()
        return self.text or ""


def _append_child(parent, child):
    parent.children.append(child)
    parent.content.append(("child", child))


def _needs_boundary_space(previous, nxt):
    if not previous or not nxt:
        return False
    if previous[-1].isspace() or nxt[0].isspace():
        return False
    return (previous[-1].isalnum() or previous[-1] in ")]}%.,;:!?") and (
        nxt[0].isalnum() or nxt[0] in "([§"
    )


def _iter_events_with_rec_and_dl(root):
    events = []

    def append_text(chunk):
        if not chunk:
            return
        chunk = _WS_RE.sub(" ", chunk)
        if not chunk.strip():
            return
        if events and events[-1][0] == "text":
            previous = events[-1][1]
            boundary = " " if _needs_boundary_space(previous, chunk) else ""
            events[-1] = ("text", previous + boundary + chunk)
            return
        events.append(("text", chunk))

    def walk(node):
        append_text(node.text)
        for child in node:
            if child.tag == "SUP" and (child.get("class") or "") == "Rec":
                events.append(("rec", None))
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


def _strip_absatz_prefix(text):
    match = _ABSATZ_RE.match(text)
    return text[match.end() :].lstrip() if match else text


def _dl_dt_to_type_and_identifier(dt_text):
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


def _parse_dl(dl):
    items = []
    dts = dl.findall("./DT")
    dds = dl.findall("./DD")
    for dt, dd in zip(dts, dds, strict=False):
        node_type, identifier = _dl_dt_to_type_and_identifier(dt.text)
        item = Node(node_type, identifier)
        _fill_mixed_content(item, dd, strip_absatz_prefix=False)
        items.append(item)
    return items


def _fill_mixed_content(node, xml, strip_absatz_prefix):
    events = _iter_events_with_rec_and_dl(xml)
    first_text = True
    for kind, value in events:
        if kind == "text":
            text = normalize_plain_text(value)
            if first_text and strip_absatz_prefix:
                text = _strip_absatz_prefix(text)
            first_text = False
            if text:
                node.content.append(("text", text))
            continue
        if kind == "dl":
            for child in _parse_dl(value):
                _append_child(node, child)


def _is_anlage_identifier(identifier):
    normalized = identifier.strip().replace("-", " ")
    return bool(re.match(r"^Anlage(?:\s+\w+)?$", normalized, flags=re.IGNORECASE))


def _is_anlage_title(title):
    normalized = (title or "").strip()
    return normalized.lower() in {"anlage", "anlagen"}


def _is_excluded_segment(node_type, identifier, title):
    if not EXCLUDE_ANNEXES:
        return False
    if node_type in {"Paragraph", "TOCEntry"} and _is_anlage_identifier(identifier):
        return True
    if node_type in {"Chapter", "TOCHeading"} and _is_anlage_title(title):
        return True
    return False


def _is_empty_excluded_container(node):
    if not EXCLUDE_ANNEXES:
        return False
    if node.node_type not in {"Chapter", "TOCHeading"}:
        return False
    if not _is_anlage_title(node.title):
        return False
    return not node.children and not any(
        part[0] == "text" and part[1] and part[1].strip() for part in node.content
    )


def include_toc_for_law(law):
    """False for a statute whose table of contents is outside the scope."""
    law_key = (law or "").strip().lower()
    return law_key not in {entry.strip().lower() for entry in EXCLUDE_TOC_FOR_LAWS}


def _drop_excluded_nodes(nodes, law):
    kept = []
    for node in nodes:
        if node.node_type == "TOC" and not include_toc_for_law(law):
            continue
        if _is_excluded_segment(node.node_type, node.identifier, node.title):
            continue
        node.children = _drop_excluded_nodes(node.children, law)
        child_ids = {id(child) for child in node.children}
        node.content = [
            part
            for part in node.content
            if part[0] != "child" or id(part[1]) in child_ids
        ]
        if _is_empty_excluded_container(node):
            continue
        kept.append(node)
    return kept


def _is_toc_like_norm(norm):
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
    return (
        enbez == "Inhaltsübersicht"
        or norm.find("./textdaten/text/TOC") is not None
        or bool(norm.findall("./textdaten/text/Content/TOC"))
    )


def _toc_priority(norm, parent_map):
    if norm.findall("./textdaten/text/Content/TOC"):
        return 0
    if norm.find("./textdaten/text/TOC") is not None:
        return 1
    if _content_tables_outside_toc(norm, parent_map):
        return 2
    return 3


def _canonical_toc_norm_indexes(norms, parent_map):
    selected = {}
    for index, norm in enumerate(norms):
        if not _is_toc_like_norm(norm):
            continue
        key = (norm.findtext(".//metadaten/enbez") or "").strip() or "TOC"
        candidate = (_toc_priority(norm, parent_map), index)
        if key not in selected or candidate < selected[key]:
            selected[key] = candidate
    return {index for _priority, index in selected.values()}


def _chapter_title(glied):
    titel = None
    gliederungstitel = glied.find("gliederungstitel")
    if gliederungstitel is not None:
        titel = node_text_raw(gliederungstitel).strip() or None
    return titel


def _parse_chapter_norm(glied):
    kennzahl = (glied.findtext("gliederungskennzahl") or "").strip() or None
    bez = (glied.findtext("gliederungsbez") or "").strip() or None
    titel = _chapter_title(glied)
    node_id = kennzahl or bez or titel or "unknown"
    return Node("Chapter", node_id, title=titel)


def _parse_paragraph_norm(norm):
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
    title = norm.findtext(".//metadaten/titel")
    paragraph_id = paragraph_identifier_segment_from_enbez(enbez) or enbez or "unknown"
    paragraph = Node("Paragraph", paragraph_id, title=title)
    paragraphs = norm.findall("./textdaten/text/Content/P")
    if len(paragraphs) == 1:
        _fill_mixed_content(paragraph, paragraphs[0], strip_absatz_prefix=False)
        return paragraph
    for index, paragraph_xml in enumerate(paragraphs, start=1):
        paragraph_text = node_text(paragraph_xml)
        match = _ABSATZ_RE.match(paragraph_text)
        absatz_id = match.group(1) if match else str(index)
        absatz = Node("Absatz", absatz_id)
        _fill_mixed_content(absatz, paragraph_xml, strip_absatz_prefix=True)
        if absatz.content or absatz.children:
            _append_child(paragraph, absatz)
    return paragraph


def _toc_element(node, type_value):
    """tree_builder._element_from_node as a plain dict (LawElement)."""
    title = node["title"]
    text = f"{node['label']} | {title}" if title else node["label"]
    return {
        "type": type_value,
        "identifier": node["identifier"],
        "titel": title,
        "text": text,
        "own_text": text,
        "children": [],
    }


def _toc_append_unique(siblings, element):
    segment = f"{element['type']}:{element['identifier']}"
    for existing in siblings:
        if f"{existing['type']}:{existing['identifier']}" != segment:
            continue
        if (existing["own_text"] or "") == (element["own_text"] or ""):
            return existing
        used = {str(sibling["identifier"]) for sibling in siblings}
        identifier = str(element["identifier"])
        index = 2
        while f"{identifier}#{index}" in used:
            index += 1
        element["identifier"] = f"{identifier}#{index}"
        siblings.append(element)
        return element
    siblings.append(element)
    return element


def build_toc_children(nodes):
    """tree_builder: nest the parsed table-of-contents nodes by heading level."""
    roots = []
    stack = []
    for node in nodes:
        if node["kind"] == "heading":
            while stack and stack[-1][0] >= node["level"]:
                stack.pop()
            siblings = stack[-1][1]["children"] if stack else roots
            heading = _toc_append_unique(siblings, _toc_element(node, "TOCHeading"))
            stack.append((node["level"], heading))
            continue
        siblings = stack[-1][1]["children"] if stack else roots
        _toc_append_unique(siblings, _toc_element(node, "TOCEntry"))
    return roots


def _convert_law_elements(elements):
    nodes = []
    for element in elements:
        identifier = element["identifier"] or "unknown"
        if _is_excluded_segment(element["type"], identifier, element["titel"]):
            continue
        children = _convert_law_elements(element["children"])
        node = Node(element["type"], identifier, title=element["titel"])
        node.text = element["text"]
        node.own_text = element["own_text"]
        node.children = children
        if element["own_text"]:
            node.content.append(("text", element["own_text"]))
        node.content.extend(("child", child) for child in children)
        nodes.append(node)
    return nodes


def _parse_toc_norm(norm, parent_map):
    enbez = (norm.findtext(".//metadaten/enbez") or "").strip() or "Inhaltsübersicht"
    toc = Node("TOC", enbez)
    toc_children = build_toc_children(parse_toc_nodes(norm, parent_map))
    # law=None in the original call: TOC nodes are never dropped at this point.
    children = _drop_excluded_nodes(_convert_law_elements(toc_children), None)
    toc.children = children
    toc.content = [("child", child) for child in children]
    return toc


def _chapter_level(identifier):
    return max(1, len(identifier) // 3) if identifier.isdigit() else 1


def _nest_chapters(nodes):
    nested = []
    stack = []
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


def _has_occurrence_suffix(value):
    head, sep, suffix = value.rpartition("#")
    return bool(head and sep and suffix.isdigit())


def _assign_stable_keys(nodes, parent_key=None):
    counts = {}
    for node in nodes:
        base_segment = f"{node.node_type}:{node.identifier}"
        occurrence = counts.get(base_segment, 0) + 1
        counts[base_segment] = occurrence
        if occurrence == 1 or _has_occurrence_suffix(node.identifier):
            segment = base_segment
        else:
            segment = f"{base_segment}#{occurrence}"
        node.key = segment if parent_key is None else f"{parent_key}/{segment}"
        _assign_stable_keys(node.children, node.key)


def iter_nodes(nodes):
    """All nodes of a list of trees, in pre-order."""
    for node in nodes:
        yield node
        yield from iter_nodes(node.children)


def _refresh_text_fields(nodes):
    for node in reversed(list(iter_nodes(nodes))):
        own = " ".join(
            part[1] or "" for part in node.content if part[0] == "text" and part[1]
        ).strip()
        child_text = " ".join(
            child.text or "" for child in node.children if child.text
        ).strip()
        node.own_text = own or None
        node.text = (
            " ".join(part for part in [own, child_text] if part).strip() or node.title
        )


class CanonicalDocument:
    """CanonicalLawDocument: the canonical tree of one snapshot of a statute."""

    def __init__(self, law, date, nodes):
        self.law = law
        self.date = date
        self.nodes = nodes

    def iter_nodes(self):
        return iter_nodes(self.nodes)

    def key_index(self):
        # Later nodes overwrite earlier ones with the same key, as in the original dict
        # comprehension.
        return {node.key: node for node in self.iter_nodes()}


def from_xml_path(xml_path, law, date=None):
    """importer.from_xml_path(): canonical tree of one snapshot."""
    root, parent_map = load_xml(xml_path)
    norms = list(root.findall("norm")) if root.tag == "dokumente" else []
    canonical_toc = _canonical_toc_norm_indexes(norms, parent_map)
    nodes = []
    for index, norm in enumerate(norms):
        glied = norm.find(".//metadaten/gliederungseinheit")
        if glied is not None:
            nodes.append(_parse_chapter_norm(glied))
            continue
        if _is_toc_like_norm(norm):
            if include_toc_for_law(law) and index in canonical_toc:
                nodes.append(_parse_toc_norm(norm, parent_map))
            continue
        enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
        if enbez and not (EXCLUDE_ANNEXES and _is_anlage_identifier(enbez)):
            nodes.append(_parse_paragraph_norm(norm))
    nodes = _nest_chapters(nodes)
    nodes = _drop_excluded_nodes(nodes, law)
    _assign_stable_keys(nodes)
    _refresh_text_fields(nodes)
    return CanonicalDocument(law, date, nodes)


def _base_segment(segment):
    head, sep, suffix = segment.rpartition("#")
    if sep and suffix.isdigit():
        return head
    return segment


def _ordered_union(left, right):
    out = OrderedDict()
    for item in left:
        out.setdefault(item, None)
    for item in right:
        out.setdefault(item, None)
    return list(out)


def difference(previous, current):
    """CanonicalLawDocument.difference(): OrderedDict key -> change kind."""
    diffs = OrderedDict()

    def mark_subtree(node, change):
        diffs[node.key] = change
        for child in node.children:
            mark_subtree(child, change)

    def direct_changed(left, right):
        if left.node_type != right.node_type:
            return True
        if _base_segment(left.segment) != _base_segment(right.segment):
            return True
        if (left.title or "") != (right.title or ""):
            return True
        if left.direct_text() != right.direct_text():
            return True
        return False

    def compare(left, right, key):
        if left is None and right is None:
            return False
        if left is None:
            mark_subtree(right, ADDED)
            return True
        if right is None:
            mark_subtree(left, REMOVED)
            return True
        subtree_changed = False
        left_children = {child.segment: child for child in left.children}
        right_children = {child.segment: child for child in right.children}
        child_segments = _ordered_union(
            [child.segment for child in left.children],
            [child.segment for child in right.children],
        )
        for segment in child_segments:
            child_key = f"{key}/{segment}"
            if compare(
                left_children.get(segment), right_children.get(segment), child_key
            ):
                subtree_changed = True
        if direct_changed(left, right):
            diffs[key] = MODIFIED_DIRECTLY
            return True
        if subtree_changed:
            diffs[key] = MODIFIED_INDIRECTLY
            return True
        return False

    left_roots = {node.segment: node for node in previous.nodes}
    right_roots = {node.segment: node for node in current.nodes}
    for segment in _ordered_union(
        [node.segment for node in previous.nodes],
        [node.segment for node in current.nodes],
    ):
        compare(left_roots.get(segment), right_roots.get(segment), segment)
    return diffs


def build_reference_diff(previous, current):
    """build_canonical_prepared_diff(): ordered list of (key, evidence dict)."""
    diff_map = difference(previous, current)
    previous_index = previous.key_index()
    current_index = current.key_index()
    out = OrderedDict()
    for key, change in diff_map.items():
        before = previous_index.get(key)
        after = current_index.get(key)
        out[key] = {
            "change_kind": change,
            "before_title": before.title if before is not None else None,
            "after_title": after.title if after is not None else None,
            "before_own_text": before.direct_text() if before is not None else None,
            "after_own_text": after.direct_text() if after is not None else None,
        }
    return out


# --------------------------------------------------------------------------
# Metric key normalisation (mv_law/matcher_graph/application_provenance/metrics.py)
# --------------------------------------------------------------------------

_ASCII_LETTERS_RE = re.compile(r"[A-Za-z]+")


def _metric_segment(segment):
    node_type, sep, identifier = segment.partition(":")
    if not sep or node_type != "Buchstabe":
        return segment
    head, hash_sep, suffix = identifier.rpartition("#")
    if hash_sep and suffix.isdigit():
        base_identifier, occurrence = head, f"#{suffix}"
    else:
        base_identifier, occurrence = identifier, ""
    if not _ASCII_LETTERS_RE.fullmatch(base_identifier):
        return segment
    if len(base_identifier) == 2:
        return f"Doppelbuchstabe:{base_identifier}{occurrence}"
    if len(base_identifier) == 3:
        return f"Dreifachbuchstabe:{base_identifier}{occurrence}"
    return segment


def metric_key(key):
    """canonical_vs_consolidated_metric_key() ("canonical_v1" normalisation)."""
    return "/".join(_metric_segment(segment) for segment in key.split("/"))


def main(argv=None):
    """Dump the reference diff of one window; returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--law", required=True, choices=["bgb", "estg", "hgb", "stgb"])
    parser.add_argument("--from-xml", required=True)
    parser.add_argument("--to-xml", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    previous = from_xml_path(args.from_xml, args.law)
    current = from_xml_path(args.to_xml, args.law)
    diff = build_reference_diff(previous, current)
    counts = Counter(evidence["change_kind"] for evidence in diff.values())
    direct = {
        metric_key(key)
        for key, evidence in diff.items()
        if evidence["change_kind"] in DIRECT_CHANGE_KINDS
    }
    summary = {
        "law": args.law,
        "from_xml": args.from_xml,
        "to_xml": args.to_xml,
        "nodes_from": sum(1 for _ in previous.iter_nodes()),
        "nodes_to": sum(1 for _ in current.iter_nodes()),
        "changed_key_count": len(diff),
        "change_kind_counts": dict(sorted(counts.items())),
        "direct_metric_key_count": len(direct),
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(
                {"summary": summary, "diff": diff}, handle, ensure_ascii=False, indent=1
            )
            handle.write("\n")
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
