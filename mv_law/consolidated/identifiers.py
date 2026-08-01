from __future__ import annotations

import re
from enum import Enum

from lxml import etree
from pydantic import BaseModel, ConfigDict

_OCCURRENCE_SUFFIX_RE = re.compile(r"^(?P<base>.*)#(?P<occurrence>\d+)$")


def split_occurrence_suffix(value: str) -> tuple[str, int | None]:
    """Split an internal duplicate-sibling occurrence suffix from an identifier."""

    raw = str(value or "")
    match = _OCCURRENCE_SUFFIX_RE.fullmatch(raw)
    if match is None:
        return raw, None
    occurrence = int(match.group("occurrence"))
    if occurrence <= 1:
        return match.group("base"), None
    return match.group("base"), occurrence


class LawChapterType(Enum):
    BUCH = "Buch"
    ABSCHNITT = "Abschnitt"
    TITEL = "Titel"
    UNTERTITEL = "Untertitel"
    KAPITEL = "Kapitel"
    UNTERKAPITEL = "Unterkapitel"


class ParagraphIdentifier(BaseModel):
    model_config = ConfigDict(frozen=True)

    raw: str
    start: str | None = None
    end: str | None = None

    @property
    def is_range(self) -> bool:
        return self.end is not None

    @staticmethod
    def _parse_single(enbez: str) -> str | None:
        raw = (enbez or "").strip()
        with_section = re.search(r"§+\s*(\d+[a-zA-Z]?)", raw)
        if with_section:
            return with_section.group(1)
        plain = re.fullmatch(r"(\d+[a-zA-Z]?)", raw)
        return plain.group(1) if plain else None

    @classmethod
    def from_enbez(cls, enbez: str) -> "ParagraphIdentifier":
        raw = (enbez or "").strip()
        range_patterns = [
            r"§+\s*(\d+[a-zA-Z]?)\s*bis\s*(\d+[a-zA-Z]?)",
            r"§+\s*(\d+[a-zA-Z]?)\s*[-–]\s*(\d+[a-zA-Z]?)",
        ]
        for pattern in range_patterns:
            match = re.search(pattern, raw, re.IGNORECASE)
            if match:
                return cls(raw=raw, start=match.group(1), end=match.group(2))
        return cls(raw=raw, start=cls._parse_single(raw), end=None)

    @staticmethod
    def _compare_paragraphs(a: str, b: str) -> int:
        """Compare paragraph ids such as 899, 915, 915a, 915h."""
        a_num, a_suffix = _split_paragraph_token(a)
        b_num, b_suffix = _split_paragraph_token(b)
        if a_num != b_num:
            return -1 if a_num < b_num else 1
        a_rank = _paragraph_suffix_rank(a_suffix)
        b_rank = _paragraph_suffix_rank(b_suffix)
        if a_rank == b_rank:
            return 0
        return -1 if a_rank < b_rank else 1


_PARAGRAPH_TOKEN_RE = re.compile(r"^(\d+)([a-zA-Z]*)$")


def parse_paragraph_token(token: str) -> tuple[int, str] | None:
    match = _PARAGRAPH_TOKEN_RE.fullmatch((token or "").strip())
    if not match:
        return None
    return (int(match.group(1)), match.group(2).lower())


def paragraph_suffix_rank(suffix: str) -> int:
    s = (suffix or "").strip().lower()
    if not s:
        return 0
    rank = 0
    for ch in s:
        if not ("a" <= ch <= "z"):
            return -1
        rank = rank * 26 + (ord(ch) - ord("a") + 1)
    return rank


def paragraph_suffix_from_rank(rank: int) -> str:
    if rank <= 0:
        return ""
    chars: list[str] = []
    n = rank
    while n > 0:
        n -= 1
        chars.append(chr(ord("a") + (n % 26)))
        n //= 26
    return "".join(reversed(chars))


def paragraph_sort_key(token: str) -> tuple[int, int, str]:
    parsed = parse_paragraph_token(token)
    if parsed is None:
        return (10**9, 10**9, (token or "").lower())
    rank = paragraph_suffix_rank(parsed[1])
    return (parsed[0], 10**9 if rank < 0 else rank, (token or "").lower())


def compare_paragraph_tokens(left: str, right: str) -> int:
    left_key = paragraph_sort_key(left)
    right_key = paragraph_sort_key(right)
    if left_key == right_key:
        return 0
    return -1 if left_key < right_key else 1


def paragraph_range_tokens(start: str, end: str, *, max_tokens: int = 500) -> list[str] | None:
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

    tokens: list[str] = []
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


def _split_paragraph_token(token: str) -> tuple[int, str]:
    raw = (token or "").strip()
    parsed = parse_paragraph_token(raw)
    if parsed is None:
        return (0, raw.lower())
    return parsed


def _paragraph_suffix_rank(suffix: str) -> int:
    s = (suffix or "").strip().lower()
    if not s:
        return 0
    rank = 0
    for ch in s:
        if not ("a" <= ch <= "z"):
            continue
        rank = rank * 26 + (ord(ch) - ord("a") + 1)
    return rank


def paragraph_identifier_segment(identifier: ParagraphIdentifier) -> str:
    if identifier.is_range:
        return f"{identifier.start or ''}-{identifier.end or ''}".strip("-")
    return identifier.start or (identifier.raw.strip() if identifier.raw else "")


class ChapterIdentifier(BaseModel):
    model_config = ConfigDict(frozen=True)

    kennzahl: str | None = None
    bez: str | None = None
    titel: str | None = None
    level: int = 1
    kind_raw: str | None = None
    kind_norm: LawChapterType | None = None

    @classmethod
    def from_gliederungseinheit(cls, glied: etree._Element) -> "ChapterIdentifier":
        kennzahl = (glied.findtext("gliederungskennzahl") or "").strip() or None
        bez = (glied.findtext("gliederungsbez") or "").strip() or None
        titel = None
        gliederungstitel = glied.find("gliederungstitel")
        if gliederungstitel is not None:
            titel = etree.tostring(
                gliederungstitel,
                encoding="unicode",
                method="text",
            ).strip() or None

        level = max(1, len(kennzahl) // 3) if kennzahl else 1
        kind_raw = bez.split()[0] if bez else None
        try:
            kind_norm = LawChapterType(kind_raw) if kind_raw else None
        except Exception:
            kind_norm = None
        return cls(
            kennzahl=kennzahl,
            bez=bez,
            titel=titel,
            level=level,
            kind_raw=kind_raw,
            kind_norm=kind_norm,
        )


__all__ = [
    "ChapterIdentifier",
    "LawChapterType",
    "ParagraphIdentifier",
    "paragraph_identifier_segment",
    "split_occurrence_suffix",
]
