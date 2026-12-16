from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mv_law.repro.io import resolve_manifest_path
from mv_law.repro.models import BlindApplicationWindow

_ASSIGNMENT_SCHEMA = "mv_law_window_assignment_v1"
_ASSIGNMENT_ALGORITHM = "weighted_heavy_first_whole_window_v1"


class ModelRouteSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    alias: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    profile: str = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0)
    max_parallel_requests: int | None = Field(default=None, gt=0)


class WindowAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    window_key: str = Field(min_length=1)
    law: str = Field(min_length=1)
    from_date: str = Field(min_length=1)
    to_date: str = Field(min_length=1)
    model_alias: str = Field(min_length=1)
    provider_profile: str = Field(min_length=1)
    estimated_input_bytes: int = Field(ge=0)
    unit_count: int = Field(ge=0)


class WindowAssignmentManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_window_assignment_v1"] = _ASSIGNMENT_SCHEMA
    algorithm: Literal["weighted_heavy_first_whole_window_v1"] = (
        _ASSIGNMENT_ALGORITHM
    )
    blind_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    models: tuple[ModelRouteSpec, ...]
    assignments: tuple[WindowAssignment, ...]
    assignment_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_assignment(self) -> WindowAssignmentManifest:
        aliases = [model.alias for model in self.models]
        if len(aliases) != len(set(aliases)):
            raise ValueError("model aliases must be unique")
        allowed = set(aliases)
        keys = [assignment.window_key for assignment in self.assignments]
        if len(keys) != len(set(keys)):
            raise ValueError("window assignments must be unique")
        if any(
            assignment.model_alias not in allowed
            for assignment in self.assignments
        ):
            raise ValueError("window assignment references an unknown model alias")
        expected = _assignment_sha256(
            models=self.models,
            assignments=self.assignments,
            blind_manifest_sha256=self.blind_manifest_sha256,
        )
        if self.assignment_sha256 != expected:
            raise ValueError("window assignment digest mismatch")
        return self


def assign_windows(
    *,
    windows: list[BlindApplicationWindow],
    manifest_path: Path,
    blind_manifest_sha256: str,
    models: tuple[ModelRouteSpec, ...],
) -> WindowAssignmentManifest:
    if not models:
        raise ValueError("at least one model route is required")
    aliases = [model.alias for model in models]
    if len(aliases) != len(set(aliases)):
        raise ValueError("model aliases must be unique")

    measured = [
        (
            window,
            _window_input_bytes(window=window, manifest_path=manifest_path),
        )
        for window in windows
    ]
    measured.sort(
        key=lambda item: (
            -item[1],
            -len(item[0].source_units),
            item[0].law.lower(),
            item[0].from_date,
            item[0].to_date,
        )
    )
    loads = {model.alias: 0 for model in models}
    model_by_alias = {model.alias: model for model in models}
    assignments: list[WindowAssignment] = []
    for window, estimated_bytes in measured:
        selected_alias = min(
            aliases,
            key=lambda alias: (
                loads[alias] / model_by_alias[alias].weight,
                loads[alias],
                alias,
            ),
        )
        model = model_by_alias[selected_alias]
        window_key = canonical_window_key(window)
        assignments.append(
            WindowAssignment(
                window_key=window_key,
                law=window.law.lower(),
                from_date=window.from_date,
                to_date=window.to_date,
                model_alias=model.alias,
                provider_profile=model.profile,
                estimated_input_bytes=estimated_bytes,
                unit_count=len(window.source_units),
            )
        )
        loads[selected_alias] += max(estimated_bytes, 1)

    assignments.sort(key=lambda item: item.window_key)
    assignment_tuple = tuple(assignments)
    return WindowAssignmentManifest(
        blind_manifest_sha256=blind_manifest_sha256,
        models=models,
        assignments=assignment_tuple,
        assignment_sha256=_assignment_sha256(
            models=models,
            assignments=assignment_tuple,
            blind_manifest_sha256=blind_manifest_sha256,
        ),
    )


class WindowSubset(BaseModel):
    """Windows of the blind manifest that one run is restricted to."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_window_subset_v1"]
    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    description: str = ""
    window_keys: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def require_unique_keys(self) -> WindowSubset:
        if len(self.window_keys) != len(set(self.window_keys)):
            raise ValueError("window subset keys must be unique")
        return self


def load_window_subset(path: Path) -> WindowSubset:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    return WindowSubset.model_validate_json(path.read_text(encoding="utf-8"))


def canonical_window_key(window: BlindApplicationWindow) -> str:
    return (
        f"{window.law.lower()}-{window.from_date}__{window.to_date}"
    )


def write_assignment_manifest(
    manifest: WindowAssignmentManifest,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_assignment_manifest(path: Path) -> WindowAssignmentManifest:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    return WindowAssignmentManifest.model_validate_json(
        path.read_text(encoding="utf-8")
    )


def _window_input_bytes(
    *,
    window: BlindApplicationWindow,
    manifest_path: Path,
) -> int:
    snapshot = resolve_manifest_path(manifest_path, window.earlier_snapshot)
    total = snapshot.stat().st_size
    for unit in window.source_units:
        tree = resolve_manifest_path(manifest_path, unit.amendment_tree)
        total += tree.stat().st_size
        total += len((unit.parent_context_text or "").encode("utf-8"))
        total += sum(
            len(signal.raw_text.encode("utf-8")) for signal in unit.path_signals
        )
    return total


def _assignment_sha256(
    *,
    models: tuple[ModelRouteSpec, ...],
    assignments: tuple[WindowAssignment, ...],
    blind_manifest_sha256: str,
) -> str:
    payload = {
        "schema_version": _ASSIGNMENT_SCHEMA,
        "algorithm": _ASSIGNMENT_ALGORITHM,
        "blind_manifest_sha256": blind_manifest_sha256,
        "models": [model.model_dump(mode="json") for model in models],
        "assignments": [
            assignment.model_dump(mode="json") for assignment in assignments
        ],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "ModelRouteSpec",
    "WindowAssignment",
    "WindowAssignmentManifest",
    "WindowSubset",
    "assign_windows",
    "canonical_window_key",
    "load_assignment_manifest",
    "load_window_subset",
    "write_assignment_manifest",
]
