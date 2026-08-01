from __future__ import annotations

from typing import TypeAlias

from mv_law.consolidated.document import ConsolidatedLawDocument
from mv_law.consolidated.structure import ConsolidatedLawStructure

ApplicationDocument: TypeAlias = ConsolidatedLawDocument | ConsolidatedLawStructure

__all__ = ["ApplicationDocument"]
