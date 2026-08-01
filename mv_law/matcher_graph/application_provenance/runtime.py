from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mv_law.application.contracts.document import ApplicationDocument
from mv_law.application.contracts.step1 import CleanStep1Plan
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationSourceUnit,
    ApplicationWindow,
    ApplicationWindowTrace,
)


@dataclass(frozen=True)
class PlannedPath:
    path_index: int
    source_unit: ApplicationSourceUnit
    target_context: dict[str, Any]
    clean_plan: CleanStep1Plan | None = None
    error: dict[str, Any] | None = None


@dataclass(frozen=True)
class WindowRunOutcome:
    index: int
    trace: ApplicationWindowTrace
    applied_path_count: int = 0
    no_effect_path_count: int = 0
    not_applicable_path_count: int = 0
    skipped_no_diff_path_count: int = 0
    partial_applied_path_count: int = 0
    failed_path_count: int = 0
    exception_path_count: int = 0


@dataclass(frozen=True)
class PlannedWindow:
    index: int
    window: ApplicationWindow
    base_doc: ApplicationDocument
    planned_paths: dict[tuple[str | None, str], PlannedPath]


_PlannedPath = PlannedPath
_WindowRunOutcome = WindowRunOutcome
_PlannedWindow = PlannedWindow


__all__ = [
    "PlannedPath",
    "PlannedWindow",
    "WindowRunOutcome",
    "_PlannedPath",
    "_PlannedWindow",
    "_WindowRunOutcome",
]
