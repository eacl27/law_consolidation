from __future__ import annotations

import json
import re
from dataclasses import dataclass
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


def source_execution_group_keys(
    *,
    window_key: str,
    group_items: list[tuple[int, ApplicationSourceUnit]],
    max_units: int = 10,
    max_source_chars: int = 4000,
) -> dict[tuple[str | None, str], str]:
    return ExecutionGroupingPolicy(
        max_units=max_units,
        max_source_chars=max_source_chars,
    ).group_keys(window_key=window_key, group_items=group_items)


@dataclass(frozen=True)
class ExecutionGroupingPolicy:
    max_units: int = 10
    max_source_chars: int = 4000

    def group_keys(
        self,
        *,
        window_key: str,
        group_items: list[tuple[int, ApplicationSourceUnit]],
    ) -> dict[tuple[str | None, str], str]:
        proposed, items_by_group_key = self._propose_group_keys(
            window_key=window_key,
            group_items=group_items,
        )
        disabled = self._oversized_group_keys(items_by_group_key)
        return {
            unit_key: group_key
            for unit_key, group_key in proposed.items()
            if group_key not in disabled
        }

    def _propose_group_keys(
        self,
        *,
        window_key: str,
        group_items: list[tuple[int, ApplicationSourceUnit]],
    ) -> tuple[dict[tuple[str | None, str], str], dict[str, list[ApplicationSourceUnit]]]:
        proposed: dict[tuple[str | None, str], str] = {}
        items_by_group_key: dict[str, list[ApplicationSourceUnit]] = {}

        for _path_index, source_unit in group_items:
            nummer_ancestor_id = nearest_nummer_ancestor_id(source_unit)
            target_root = source_execution_target_root(source_unit)
            if not nummer_ancestor_id or not target_root:
                continue
            group_key = "|".join(
                [
                    f"window={window_key}",
                    f"document={source_unit.document_id or ''}",
                    f"case={source_unit.source_case_id or ''}",
                    f"nummer={nummer_ancestor_id}",
                    f"target={target_root}",
                ]
            )
            proposed[source_unit_key(source_unit)] = group_key
            items_by_group_key.setdefault(group_key, []).append(source_unit)
        return proposed, items_by_group_key

    def _oversized_group_keys(self, items_by_group_key: dict[str, list[ApplicationSourceUnit]]) -> set[str]:
        disabled: set[str] = set()
        for group_key, units in items_by_group_key.items():
            source_chars = sum(len(unit.rendered_graph_text or "") for unit in units)
            if len(units) > self.max_units or source_chars > self.max_source_chars:
                disabled.add(group_key)
        return disabled


def nearest_nummer_ancestor_id(source_unit: ApplicationSourceUnit) -> str | None:
    current_stack: list[tuple[int, str, str]] = []
    for line in (source_unit.rendered_graph_text or "").splitlines():
        match = _GRAPH_NODE_RE.match(line)
        if not match:
            continue
        depth = len(match.group("prefix")) // 3
        kind = match.group("kind").lower()
        node_id = match.group("node_id")
        while current_stack and current_stack[-1][0] >= depth:
            current_stack.pop()
        if kind == "nummer":
            current_stack.append((depth, kind, node_id))
        if node_id == source_unit.unit_id:
            if kind == "nummer":
                return node_id
            for _ancestor_depth, ancestor_kind, ancestor_id in reversed(current_stack):
                if ancestor_kind == "nummer":
                    return ancestor_id
            return None
    return None


def source_execution_target_root(source_unit: ApplicationSourceUnit) -> str | None:
    roots = {
        root
        for key in source_unit.expected_target_keys
        if (root := _target_root_from_stable_key(key)) is not None
    }
    if not roots:
        roots = {
            root
            for signal in (source_unit.path_signals or [])
            for path in selector_paths(signal.get("selector"))
            if (root := _target_root_from_signal_path(path)) is not None
        }
    if len(roots) != 1:
        return None
    return next(iter(roots))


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

    return {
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


def _target_root_from_signal_path(path: dict[str, Any]) -> str | None:
    segments: list[str] = []
    for segment in path.get("segments", []):
        if not isinstance(segment, dict):
            continue
        kind = segment.get("type")
        identifier = segment.get("identifier")
        if not kind or identifier is None:
            continue
        if kind == "TOC":
            return _TOC_EXECUTION_TARGET_ROOT
        segments.append(f"{kind}:{identifier}")
        if kind == "Paragraph":
            return "/".join(segments)
    return None


def _target_root_from_stable_key(key: str) -> str | None:
    if _stable_key_targets_toc(key):
        return _TOC_EXECUTION_TARGET_ROOT
    parts = [part for part in str(key or "").split("/") if part]
    for index, part in enumerate(parts):
        if part.startswith("Paragraph:"):
            return "/".join(parts[: index + 1])
    return None


def _stable_key_targets_toc(key: str) -> bool:
    value = str(key or "")
    return (
        value == "TOC:TOC"
        or value == _TOC_EXECUTION_TARGET_ROOT
        or value.startswith("TOC:")
        or "/TOC:" in value
        or "/TOCEntry:" in value
        or "/TOCHeading:" in value
    )


def natural_unit_key(unit_id: str) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", unit_id)
    return tuple(int(part) if part.isdigit() else part for part in parts)


_GRAPH_NODE_RE = re.compile(
    r"^(?P<prefix>(?:\|  |   )*)\|- (?P<kind>[\wÄÖÜäöüß-]+)\([^)]*\) (?P<node_id>\S+)"
)
_TOC_EXECUTION_TARGET_ROOT = "TOC:Inhaltsübersicht"


__all__ = [
    "ExecutionGroupingPolicy",
    "amendment_law_group_key",
    "build_target_context",
    "group_source_units_by_amendment_law",
    "natural_unit_key",
    "nearest_nummer_ancestor_id",
    "patch_target_from_signal_path",
    "selector_paths",
    "source_execution_group_keys",
    "source_execution_target_root",
    "source_unit_key",
]
