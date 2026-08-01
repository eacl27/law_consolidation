from __future__ import annotations

import copy as _copy
from copy import deepcopy as _deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from lxml import etree

from mv_law.consolidated.structure import ConsolidatedLawStructure

@dataclass(frozen=True)
class ConsolidatedLawPaths:
    """Identity metadata for one retained snapshot."""

    law_designation: str
    date_str: str  # YYYY-MM-DD


class ConsolidatedLawDocument:
    """In-memory XML document and its synchronized legal structure."""

    def __init__(
        self,
        *,
        xml_tree: etree._ElementTree,
        xml_path: Optional[Path] = None,
        structure: Optional[ConsolidatedLawStructure] = None,
        paths: Optional[ConsolidatedLawPaths] = None,
    ):
        self.xml_tree = xml_tree
        self.xml_path = xml_path
        self.paths = paths

        self._structure: ConsolidatedLawStructure | None = None

        if structure is None:
            structure = ConsolidatedLawStructure.from_tree(xml_tree, source_path=str(xml_path) if xml_path else None)
        self._set_structure(structure)

    def _set_structure(self, structure: ConsolidatedLawStructure) -> None:
        # Ensure structure resolves XML against the current in-memory tree.
        structure.source_tree = self.xml_tree
        if self.xml_path:
            structure.source_xml_path = str(self.xml_path)
        self._structure = structure

    @property
    def structure(self) -> ConsolidatedLawStructure:
        if self._structure is None:
            return self.sync_structure()
        return self._structure

    @staticmethod
    def _clone_tree(tree: etree._ElementTree) -> etree._ElementTree:
        """
        Deep-clone an lxml tree (no shared element identity).
        """
        xml_bytes = etree.tostring(tree, encoding="utf-8", xml_declaration=True)
        root = etree.fromstring(xml_bytes)
        return etree.ElementTree(root)

    def __copy__(self) -> "ConsolidatedLawDocument":
        """
        Shallow copy semantics: we still deep-clone the XML tree to keep the documents independent.
        """
        return ConsolidatedLawDocument(
            xml_tree=self._clone_tree(self.xml_tree),
            xml_path=self.xml_path,
            paths=self.paths,
        )

    def __deepcopy__(self, memo: dict) -> "ConsolidatedLawDocument":
        """
        Deep copy semantics: deep-clone XML and copy metadata fields.
        """
        if id(self) in memo:
            return memo[id(self)]
        new_doc = ConsolidatedLawDocument(
            xml_tree=self._clone_tree(self.xml_tree),
            xml_path=_deepcopy(self.xml_path, memo),
            paths=_deepcopy(self.paths, memo),
        )
        memo[id(self)] = new_doc
        return new_doc

    def copy(self) -> "ConsolidatedLawDocument":
        """
        Convenience method to get an independent document copy.
        """
        return _copy.copy(self)

    @staticmethod
    def _parser() -> etree.XMLParser:
        return etree.XMLParser(remove_blank_text=True)

    @classmethod
    def from_xml_path(
        cls,
        xml_path: Path,
        *,
        paths: ConsolidatedLawPaths | None = None,
    ) -> "ConsolidatedLawDocument":
        tree = etree.parse(str(xml_path), parser=cls._parser())
        struct = ConsolidatedLawStructure.from_tree(
            tree,
            source_path=str(xml_path),
            law=paths.law_designation if paths is not None else None,
            date=paths.date_str if paths is not None else None,
        )
        if paths is not None:
            if struct.law is None:
                struct.law = paths.law_designation
            if struct.date is None:
                struct.date = paths.date_str
        struct.source_tree = tree
        struct.source_xml_path = str(xml_path)
        return cls(xml_tree=tree, xml_path=xml_path, structure=struct, paths=paths)

    def sync_structure(self) -> ConsolidatedLawStructure:
        src = str(self.xml_path) if self.xml_path else None
        struct = ConsolidatedLawStructure.from_tree(
            self.xml_tree,
            source_path=src,
            law=self.paths.law_designation if self.paths is not None else None,
            date=self.paths.date_str if self.paths is not None else None,
        )
        self._set_structure(struct)
        return struct
