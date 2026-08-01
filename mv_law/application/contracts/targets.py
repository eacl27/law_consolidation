from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from mv_law.consolidated.structure import LawStructureType


class VisibleTargetSegmentType(str, Enum):
    TOC = "TOC"
    TOC_ENTRY = "TOCEntry"
    TOC_HEADING = "TOCHeading"
    ANLAGE = "Anlage"
    BUCH = "Buch"
    ABSCHNITT = "Abschnitt"
    UNTERABSCHNITT = "Unterabschnitt"
    TITEL = "Titel"
    UNTERTITEL = "Untertitel"
    KAPITEL = "Kapitel"
    PARAGRAPH = "Paragraph"
    ABSATZ = "Absatz"
    SATZ = "Satz"
    NUMMER = "Nummer"
    BUCHSTABE = "Buchstabe"
    DOPPELBUCHSTABE = "Doppelbuchstabe"
    DREIFACHBUCHSTABE = "Dreifachbuchstabe"


ChapterLikeSegment = Literal[
    VisibleTargetSegmentType.BUCH,
    VisibleTargetSegmentType.ABSCHNITT,
    VisibleTargetSegmentType.UNTERABSCHNITT,
    VisibleTargetSegmentType.TITEL,
    VisibleTargetSegmentType.UNTERTITEL,
    VisibleTargetSegmentType.KAPITEL,
]


class VisibleTargetSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: VisibleTargetSegmentType
    identifier: str = Field(min_length=1)
    raw_text: str | None = None

    @property
    def logic_identifier(self) -> str:
        return self.identifier.strip()

    def render(self) -> str:
        identifier = self.logic_identifier
        if self.type == VisibleTargetSegmentType.PARAGRAPH:
            return f"§ {identifier}"
        if self.type == VisibleTargetSegmentType.TOC:
            return "Inhaltsübersicht"
        if self.type == VisibleTargetSegmentType.TOC_ENTRY:
            return f"TOC-Angabe {identifier}"
        if self.type == VisibleTargetSegmentType.TOC_HEADING:
            return f"TOC-Überschrift {identifier}"
        if self.type == VisibleTargetSegmentType.ANLAGE:
            return "Anlage" if identifier == "Anlage" else f"Anlage {identifier}"
        return f"{self.type.value} {identifier}"


class VisibleTargetPath(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    segments: list[VisibleTargetSegment] = Field(min_length=1)

    def __str__(self) -> str:
        return self.key

    @property
    def key(self) -> str:
        return "/".join(
            f"{segment.type.value}:{segment.logic_identifier}"
            for segment in self.segments
        )

    @property
    def leaf(self) -> VisibleTargetSegment:
        return self.segments[-1]

    @property
    def parent(self) -> "VisibleTargetPath | None":
        if len(self.segments) <= 1:
            return None
        return VisibleTargetPath(segments=self.segments[:-1])

    def without_virtual_segments(
        self,
        virtual_types: set[VisibleTargetSegmentType],
    ) -> tuple["VisibleTargetPath", list[VisibleTargetSegment]]:
        kept: list[VisibleTargetSegment] = []
        virtual: list[VisibleTargetSegment] = []
        for segment in self.segments:
            if segment.type in virtual_types:
                virtual.append(segment)
                continue
            kept.append(segment)
        return VisibleTargetPath(segments=kept or self.segments[:1]), virtual

    def render(self) -> str:
        return " / ".join(segment.render() for segment in self.segments)


class InsertAnchor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relation: Literal["before", "after", "inside_start", "inside_end"]
    target: VisibleTargetPath


_VISIBLE_TO_LAW_TYPE: dict[VisibleTargetSegmentType, LawStructureType] = {
    VisibleTargetSegmentType.TOC: LawStructureType.TOC,
    VisibleTargetSegmentType.TOC_ENTRY: LawStructureType.TOC_ENTRY,
    VisibleTargetSegmentType.TOC_HEADING: LawStructureType.TOC_HEADING,
    VisibleTargetSegmentType.PARAGRAPH: LawStructureType.PARAGRAPH,
    VisibleTargetSegmentType.ABSATZ: LawStructureType.ABSATZ,
    VisibleTargetSegmentType.SATZ: LawStructureType.SATZ,
    VisibleTargetSegmentType.NUMMER: LawStructureType.NUMMER,
    VisibleTargetSegmentType.BUCHSTABE: LawStructureType.BUCHSTABE,
    VisibleTargetSegmentType.DOPPELBUCHSTABE: LawStructureType.BUCHSTABE,
    VisibleTargetSegmentType.DREIFACHBUCHSTABE: LawStructureType.BUCHSTABE,
}


def is_chapter_like(segment_type: VisibleTargetSegmentType) -> bool:
    return segment_type in {
        VisibleTargetSegmentType.BUCH,
        VisibleTargetSegmentType.ABSCHNITT,
        VisibleTargetSegmentType.UNTERABSCHNITT,
        VisibleTargetSegmentType.TITEL,
        VisibleTargetSegmentType.UNTERTITEL,
        VisibleTargetSegmentType.KAPITEL,
    }


def visible_segment_to_law_type(segment_type: VisibleTargetSegmentType) -> LawStructureType:
    if is_chapter_like(segment_type):
        return LawStructureType.CHAPTER
    if segment_type == VisibleTargetSegmentType.ANLAGE:
        return LawStructureType.PARAGRAPH
    return _VISIBLE_TO_LAW_TYPE[segment_type]
