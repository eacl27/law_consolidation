from mv_law.consolidated.artifacts import (
    PreparedConsolidatedDiff,
    PreparedConsolidatedVersion,
    PreparedConsolidatedWindow,
    PreparedConsolidatedWindowIndex,
    PreparedDiffTargetEvidence,
    build_prepared_diff,
)
from mv_law.consolidated.elements import LawElement, LawElementDifference, LawStructureType
from mv_law.consolidated.identifiers import (
    ChapterIdentifier,
    LawChapterType,
    ParagraphIdentifier,
    paragraph_identifier_segment,
)
from mv_law.consolidated.document import ConsolidatedLawDocument
from mv_law.consolidated.patch_engine import (
    AddAction,
    DeleteAction,
    MoveAction,
    PatchTarget,
    PatchTargetPathSegment,
    RenameAction,
    UpdateAction,
)
from mv_law.consolidated.structure import ConsolidatedLawStructure, stable_key_segment

__all__ = [
    "AddAction",
    "ChapterIdentifier",
    "ConsolidatedLawDocument",
    "ConsolidatedLawStructure",
    "DeleteAction",
    "LawChapterType",
    "LawElement",
    "LawElementDifference",
    "LawStructureType",
    "MoveAction",
    "PatchTarget",
    "PatchTargetPathSegment",
    "ParagraphIdentifier",
    "paragraph_identifier_segment",
    "PreparedConsolidatedDiff",
    "PreparedConsolidatedVersion",
    "PreparedConsolidatedWindow",
    "PreparedConsolidatedWindowIndex",
    "PreparedDiffTargetEvidence",
    "RenameAction",
    "UpdateAction",
    "build_prepared_diff",
    "stable_key_segment",
]
