from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


ParsedTocNodeKind = Literal["heading", "entry"]


@dataclass(frozen=True)
class ParsedTocNode:
    kind: ParsedTocNodeKind
    label: str
    title: str | None
    level: int
    identifier: str
    xpath: str
    source_parser: str
    xml_shape: str
    output_fragment_kind: str
    example_key: str
    source_order: int
    entry_kind: str | None = None
    heading_kind: str | None = None
    xml_node_xpaths: list[str] = field(default_factory=list)

    @property
    def visible_text(self) -> str:
        if self.title:
            return f"{self.label} | {self.title}"
        return self.label
