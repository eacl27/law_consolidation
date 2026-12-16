from __future__ import annotations

import json
import re
from typing import Any

from mv_law.application._core.stable_keys import stable_key_for_element
from mv_law.consolidated.document import ConsolidatedLawDocument
from mv_law.consolidated.patch_engine import PatchTarget, PatchTargetPathSegment, resolve_deepest_target
from mv_law.matcher_graph.application_provenance.models import ApplicationSourceUnit


def group_source_units_by_amendment_law(
    source_units: list[ApplicationSourceUnit],
) -> list[tuple[tuple[str, str | None, str | None], list[tuple[int, ApplicationSourceUnit]]]]:
    groups: dict[tuple[str, str | None, str | None], list[tuple[int, ApplicationSourceUnit]]] = {}
    for path_index, source_unit in enumerate(source_units, start=1):
        key = amendment_law_group_key(source_unit)
        groups.setdefault(key, []).append((path_index, source_unit))
    return list(groups.items())


def amendment_law_group_key(source_unit: ApplicationSourceUnit) -> tuple[str, str | None, str | None]:
    return (
        source_unit.published_at or "",
        source_unit.document_id,
        source_unit.source_case_id,
    )


def source_unit_key(source_unit: ApplicationSourceUnit) -> tuple[str | None, str]:
    return source_unit.document_id, source_unit.unit_id


def build_target_context(
    *,
    doc: ConsolidatedLawDocument,
    source_unit: ApplicationSourceUnit,
) -> dict[str, Any]:
    signals = list(source_unit.path_signals or [])
    resolved_targets: list[dict[str, Any]] = []
    seen: set[str] = set()

    for signal in signals:
        for path in selector_paths(signal.get("selector")):
            target = patch_target_from_signal_path(path)
            if target is None:
                continue
            first_type = target.path[0].type if target.path else None
            if first_type in {"Paragraph", "Chapter", "TOC"}:
                element, resolved = resolve_deepest_target(doc.structure, target)
                resolved_key = None if element is None else stable_key_for_element(doc, element)
                resolved_path = resolved.model_dump(mode="json")
                full_match = element is not None and resolved.path == target.path
            else:
                resolved_key = None
                resolved_path = None
                full_match = False
            item = {
                "raw_text": signal.get("raw_text"),
                "role_hints": signal.get("role_hints", []),
                "expected_change_kind_hint": signal.get("expected_change_kind_hint"),
                "path": target.model_dump(mode="json"),
                "resolved_key": resolved_key,
                "resolved_path": resolved_path,
                "full_match": full_match,
            }
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            resolved_targets.append(item)

    context: dict[str, Any] = {
        "parent_context_text": source_unit.parent_context_text,
        "path_signals": [
            {
                "id": signal.get("id"),
                "raw_text": signal.get("raw_text"),
                "selector": signal.get("selector"),
                "role_hints": signal.get("role_hints", []),
                "signal_kind": signal.get("signal_kind"),
                "expected_change_kind_hint": signal.get("expected_change_kind_hint"),
                "suppressed": signal.get("suppressed", False),
            }
            for signal in signals
            if not signal.get("suppressed", False)
        ],
        "resolved_existing_targets": resolved_targets[:20],
    }
    # Present only in the labelled supplied-targets condition; a blind unit
    # carries no reviewed key, and its context is unchanged.
    if source_unit.expected_target_keys:
        context["reviewed_target_keys"] = list(source_unit.expected_target_keys)
    return context


def selector_paths(selector: Any) -> list[dict[str, Any]]:
    if not isinstance(selector, dict):
        return []
    shape = selector.get("shape")
    if shape == "single" and isinstance(selector.get("path"), dict):
        return [selector["path"]]
    if shape == "set":
        return [path for path in selector.get("paths", []) if isinstance(path, dict)]
    if shape == "range":
        return [
            path
            for path in (selector.get("from_path"), selector.get("to_path"))
            if isinstance(path, dict)
        ]
    return []


def patch_target_from_signal_path(path: dict[str, Any]) -> PatchTarget | None:
    segments: list[PatchTargetPathSegment] = []
    for segment in path.get("segments", []):
        if not isinstance(segment, dict):
            continue
        kind = segment.get("type")
        identifier = segment.get("identifier")
        if not kind or not identifier:
            continue
        try:
            segments.append(PatchTargetPathSegment(type=kind, index=str(identifier)))
        except Exception:
            continue
    return PatchTarget(path=segments) if segments else None


_GRAPH_NODE_RE = re.compile(
    r"^(?P<prefix>(?:\|  |   )*)\|- (?P<kind>[\wÄÖÜäöüß-]+)\([^)]*\) (?P<node_id>\S+)"
)
_TOC_EXECUTION_TARGET_ROOT = "TOC:Inhaltsübersicht"


__all__ = [
    "amendment_law_group_key",
    "build_target_context",
    "group_source_units_by_amendment_law",
    "patch_target_from_signal_path",
    "selector_paths",
    "source_unit_key",
]
