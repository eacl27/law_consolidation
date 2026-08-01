from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from mv_law.matcher_graph.application_provenance.models import ApplicationSourceUnit, ApplicationWindow


def append_trace(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", value).strip("_") or "x"


def write_source_unit(
    *,
    output_dir: Path,
    window: ApplicationWindow,
    source_unit: ApplicationSourceUnit,
) -> Path:
    path = (
        output_dir
        / "sources"
        / safe_name(window.window_key)
        / f"{safe_name(source_unit.document_id or 'doc')}_{safe_name(source_unit.unit_id)}.md"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source_unit.rendered_graph_text + "\n", encoding="utf-8")
    return path


__all__ = ["append_trace", "safe_name", "write_source_unit"]
