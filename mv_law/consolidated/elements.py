from __future__ import annotations

from enum import Enum

from lxml import etree
from pydantic import BaseModel, ConfigDict, Field

from mv_law.consolidated.identifiers import ChapterIdentifier, ParagraphIdentifier


class LawStructureType(Enum):
    CHAPTER = "Chapter"
    TOC = "TOC"
    TOC_HEADING = "TOCHeading"
    TOC_ENTRY = "TOCEntry"
    BLOCK = "Block"
    PARAGRAPH = "Paragraph"
    ABSATZ = "Absatz"
    SATZ = "Satz"
    NUMMER = "Nummer"
    BUCHSTABE = "Buchstabe"


class LawElementDifference(Enum):
    ADDED = "added"
    REMOVED = "removed"
    MODIFIED_DIRECTLY = "modified_directly"
    MODIFIED_INDIRECTLY = "modified_indirectly"
    NO_CHANGE = "no_change"


class LawElement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: LawStructureType
    identifier: str | ParagraphIdentifier | ChapterIdentifier
    xpath: str
    xml_kind: str | None = None
    xml_parent_xpath: str | None = None
    xml_node_xpaths: list[str] | None = None
    xml_shape: str | None = None
    output_fragment_kind: str | None = None
    example_key: str | None = None
    titel: str | None = None
    text: str | None = None
    own_text: str | None = None
    children: list["LawElement"] = Field(default_factory=list)

    def xml_element_from_tree(self, tree: etree._ElementTree) -> etree._Element | None:
        try:
            matches = tree.xpath(self.xpath)
        except Exception:
            return None
        return matches[0] if matches else None


__all__ = ["LawElement", "LawElementDifference", "LawStructureType"]
