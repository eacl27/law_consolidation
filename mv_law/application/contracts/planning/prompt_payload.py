from __future__ import annotations

from typing import Any

from mv_law.consolidated.document import ConsolidatedLawDocument


def build_step1_payload(
    *,
    source_text: str,
    consolidated_law: ConsolidatedLawDocument,
    target_context: dict[str, Any] | None,
    document_id: str | None,
    unit_id: str,
    path_index: int,
) -> dict[str, Any]:
    # Keep the parent context once at the stable top-level prompt contract.
    # Copy before removing it so callers can safely reuse their context object.
    target_context_payload = dict(target_context or {})
    parent_context_text = target_context_payload.pop("parent_context_text", None)
    return {
        "source_text": source_text,
        "parent_context_text": parent_context_text,
        "target_context": target_context_payload,
        "document_id": document_id,
        "unit_id": unit_id,
        "path_index": path_index,
        "law": _document_law(consolidated_law),
        "date": _document_date(consolidated_law),
    }


def _document_law(consolidated_law: ConsolidatedLawDocument) -> str | None:
    paths = getattr(consolidated_law, "paths", None)
    if paths is not None:
        return paths.law_designation
    return getattr(consolidated_law, "law_designation", None)


def _document_date(consolidated_law: ConsolidatedLawDocument) -> str | None:
    paths = getattr(consolidated_law, "paths", None)
    if paths is not None:
        return paths.date_str
    return getattr(consolidated_law, "date_str", None)


__all__ = ["build_step1_payload"]
