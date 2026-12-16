from __future__ import annotations

from pathlib import Path
from typing import Any

from mv_law.application.canonical import build_canonical_prepared_diff, from_xml_path
from mv_law.application.canonical.scope_config import CanonicalApplicationScopeConfig
from mv_law.consolidated.artifacts import PreparedConsolidatedDiff


def parse_diff_path(path: Path) -> tuple[str, str, str]:
    law = path.parent.name
    stem = path.name.removesuffix(".diff.json")
    if "__" not in stem:
        raise ValueError(f"diff path does not contain a window key: {path}")
    from_date, to_date = stem.split("__", 1)
    return law, from_date, to_date


def prepared_diff_to_change_map(diff: PreparedConsolidatedDiff) -> dict[str, str]:
    out: dict[str, str] = {}
    for key in diff.changed_target_keys:
        evidence = diff.target_evidence.get(key)
        if evidence is not None:
            out[key] = evidence.change_kind.value
    return out


def load_actual_prepared_diff(diff_path: str) -> PreparedConsolidatedDiff:
    return PreparedConsolidatedDiff.model_validate_json(
        Path(diff_path).read_text(encoding="utf-8")
    )


def load_actual_canonical_prepared_diff(
    diff_path: str,
    *,
    scope_config: CanonicalApplicationScopeConfig | None = None,
) -> PreparedConsolidatedDiff:
    """Rebuild an actual diff from the retained reviewer snapshots."""

    diff_file = Path(diff_path)
    legacy_diff = load_actual_prepared_diff(diff_path)
    law = legacy_diff.law or parse_diff_path(diff_file)[0]
    from_date = legacy_diff.from_date or parse_diff_path(diff_file)[1]
    to_date = legacy_diff.to_date or parse_diff_path(diff_file)[2]
    direct_paths = _recorded_snapshot_paths(legacy_diff)
    if direct_paths is None:
        previous_xml, current_xml = _reviewer_snapshot_paths(
            diff_file=diff_file,
            law=law,
            from_date=from_date,
            to_date=to_date,
        )
    else:
        previous_xml, current_xml = direct_paths
    previous = from_xml_path(
        previous_xml, law=law, date=from_date, scope_config=scope_config
    )
    current = from_xml_path(
        current_xml, law=law, date=to_date, scope_config=scope_config
    )
    return build_canonical_prepared_diff(
        law=law,
        previous=previous,
        current=current,
        previous_structure_path=str(previous_xml),
        current_structure_path=str(current_xml),
    )


def _recorded_snapshot_paths(
    diff: PreparedConsolidatedDiff,
) -> tuple[Path, Path] | None:
    """Use scorer-recorded XML paths; old fixtures fall back to bundle lookup."""

    if not diff.from_structure_path or not diff.to_structure_path:
        return None
    previous = Path(diff.from_structure_path)
    current = Path(diff.to_structure_path)
    if not previous.is_absolute() or not current.is_absolute():
        return None
    if not previous.is_file() or not current.is_file():
        raise FileNotFoundError(
            f"recorded retained snapshots are missing: {previous}, {current}"
        )
    return previous, current


def _reviewer_snapshot_paths(
    *,
    diff_file: Path,
    law: str,
    from_date: str,
    to_date: str,
) -> tuple[Path, Path]:
    for parent in diff_file.resolve().parents:
        snapshot_root = parent / "snapshots" / law
        previous = snapshot_root / f"{from_date}.xml"
        current = snapshot_root / f"{to_date}.xml"
        if previous.is_file() and current.is_file():
            return previous, current
    raise FileNotFoundError(
        "retained reviewer snapshots are missing for "
        f"{law} {from_date}__{to_date} beside {diff_file}"
    )


def diff_counts(diff: dict[Any, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for change in diff.values():
        value = getattr(change, "value", str(change))
        counts[value] = counts.get(value, 0) + 1
    return counts


__all__ = [
    "diff_counts",
    "load_actual_canonical_prepared_diff",
    "load_actual_prepared_diff",
    "parse_diff_path",
    "prepared_diff_to_change_map",
]
