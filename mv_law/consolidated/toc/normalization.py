from __future__ import annotations

import re
from dataclasses import dataclass

from mv_law.consolidated.identifiers import (
    compare_paragraph_tokens,
    paragraph_range_tokens,
    paragraph_sort_key,
)

_SPACE_RE = re.compile(r"\s+")
_PARAGRAPH_RE = re.compile(r"^§+\s*(\d+[a-zA-Z]?)\b")
_PARAGRAPH_RANGE_RE = re.compile(
    r"^§§?\s*(\d+[a-zA-Z]?)\s*(?:bis|[-–])\s*(\d+[a-zA-Z]?)\b",
    re.IGNORECASE,
)
_PARAGRAPH_LIST_RE = re.compile(
    r"^§§\s*((?:\d+[a-zA-Z]?\s*,\s*)+\d+[a-zA-Z]?)\b"
)
_ANLAGE_RE = re.compile(r"^Anlage\s+([A-Za-z0-9]+)\b", re.IGNORECASE)
_ROMAN_RE = re.compile(r"^[IVXLCDM]+\.$", re.IGNORECASE)
_NUMBER_HEADING_RE = re.compile(r"^\d+[a-zA-Z]?\.$")
_LETTER_HEADING_RE = re.compile(r"^[a-zA-Z]\)$")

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


@dataclass(frozen=True)
class TocLabel:
    node_kind: str
    stable_identifier: str
    level: int = 1
    label: str = ""
    entry_kind: str | None = None
    heading_kind: str | None = None


def normalize_text(value: str | None) -> str:
    return _SPACE_RE.sub(" ", (value or "").replace("\xa0", " ")).strip()


def normalize_slug(value: str) -> str:
    text = normalize_text(value)
    text = re.sub(r"[^0-9A-Za-zÄÖÜäöüß]+", "-", text).strip("-")
    return text or "unknown"


def parse_toc_label(label: str) -> TocLabel | None:
    text = normalize_text(label)
    if not text:
        return None

    paragraph_range = _paragraph_range_identifier(text)
    if paragraph_range:
        return TocLabel(
            node_kind="entry",
            stable_identifier=f"Paragraph-{paragraph_range}",
            label=text,
            entry_kind="paragraph",
        )

    paragraph = _PARAGRAPH_RE.match(text)
    if paragraph:
        identifier = paragraph.group(1)
        return TocLabel(
            node_kind="entry",
            stable_identifier=f"Paragraph-{identifier}",
            label=text,
            entry_kind="paragraph",
        )

    anlage = _ANLAGE_RE.match(text)
    if anlage:
        identifier = normalize_slug(anlage.group(1))
        return TocLabel(
            node_kind="entry",
            stable_identifier=f"Anlage-{identifier}",
            label=text,
            entry_kind="anlage",
        )

    heading = _parse_heading(text)
    if heading is not None:
        return heading

    if _ROMAN_RE.match(text):
        return TocLabel(
            node_kind="heading",
            stable_identifier=f"Heading-{text.rstrip('.')}",
            level=1,
            label=text,
            heading_kind="heading",
        )

    if _NUMBER_HEADING_RE.match(text):
        return TocLabel(
            node_kind="heading",
            stable_identifier=f"Heading-{text.rstrip('.')}",
            level=2,
            label=text,
            heading_kind="heading",
        )

    if _LETTER_HEADING_RE.match(text):
        return TocLabel(
            node_kind="heading",
            stable_identifier=f"Heading-{text.rstrip(')')}",
            level=3,
            label=text,
            heading_kind="heading",
        )

    return None


def _paragraph_range_identifier(text: str) -> str | None:
    range_match = _PARAGRAPH_RANGE_RE.match(text)
    if range_match:
        start, end = range_match.groups()
        if compare_paragraph_tokens(start, end) <= 0:
            return f"{start}-{end}"
        return f"{end}-{start}"

    list_match = _PARAGRAPH_LIST_RE.match(text)
    if not list_match:
        return None
    tokens = [token.strip() for token in list_match.group(1).split(",") if token.strip()]
    if len(tokens) < 2:
        return None
    sorted_tokens = sorted(tokens, key=paragraph_sort_key)
    if paragraph_range_tokens(sorted_tokens[0], sorted_tokens[-1]) == sorted_tokens:
        return f"{sorted_tokens[0]}-{sorted_tokens[-1]}"
    return "+".join(sorted_tokens)


def fallback_heading(label: str, *, ordinal: int, level: int = 1) -> TocLabel:
    _ = ordinal
    slug = normalize_slug(label)
    return TocLabel(
        node_kind="heading",
        stable_identifier=f"Heading-{slug}",
        level=level,
        label=normalize_text(label),
        heading_kind="heading",
    )


def _parse_heading(text: str) -> TocLabel | None:
    kind_pattern = (
        "Unterabschnitt|Unterkapitel|Untertitel|Abschnitt|Kapitel|Titel|Buch|Teil"
    )
    match = re.match(
        rf"^(?P<kind>{kind_pattern})\s+(?P<id>.+)$",
        text,
        re.IGNORECASE,
    )
    if not match:
        ordinal_match = re.match(
            r"^(?P<ordinal>[A-Za-zÄÖÜäöüß]+)\s+"
            rf"(?P<kind>{kind_pattern})$",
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
        ident_raw = normalize_text(match.group("id")).rstrip(".")

    kind_key = kind_raw.lower()
    display, level = _HEADING_KINDS[kind_key]
    ident = _ORDINALS.get(ident_raw.lower(), ident_raw)
    ident = normalize_slug(ident)
    return TocLabel(
        node_kind="heading",
        stable_identifier=f"{display}-{ident}",
        level=level,
        label=text,
        heading_kind=kind_key,
    )
