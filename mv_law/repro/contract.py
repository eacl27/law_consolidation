from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

import mv_law
from mv_law.repro.io import sha256_file
from mv_law.repro.routing import WindowAssignmentManifest


class RunContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_reviewer_run_contract_v1"] = (
        "mv_law_reviewer_run_contract_v1"
    )
    run_mode: Literal["homogeneous", "mixed_models"]
    information_condition: Literal["blind"] = "blind"
    response_protocol: Literal["bounded_structured_16k_v1"]
    scoring_protocol: Literal["legacy_v6_batch_attribution"]
    application_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    blind_input_closure_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewer_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_profiles_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    assignment_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_locks: dict[str, dict[str, Any]]
    protocol_files_sha256: dict[str, str]
    runtime_files_sha256: dict[str, str]
    jobs: int = Field(gt=0)
    plan_path_concurrency: int = Field(gt=0)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verify_digest(self) -> RunContract:
        payload = self.model_dump(mode="json")
        observed = payload.pop("contract_sha256")
        expected = canonical_sha256(payload)
        if observed != expected:
            raise ValueError("run contract digest mismatch")
        return self


def build_run_contract(
    *,
    reviewer_config_path: Path,
    provider_profiles_path: Path,
    application_manifest_path: Path,
    blind_input_closure_sha256: str,
    assignments: WindowAssignmentManifest,
    provider_locks: Mapping[str, Mapping[str, Any]],
    response_protocol: str,
    scoring_protocol: str,
    jobs: int,
    plan_path_concurrency: int,
) -> RunContract:
    payload = {
        "schema_version": "mv_law_reviewer_run_contract_v1",
        "run_mode": (
            "homogeneous" if len(assignments.models) == 1 else "mixed_models"
        ),
        "information_condition": "blind",
        "response_protocol": response_protocol,
        "scoring_protocol": scoring_protocol,
        "application_manifest_sha256": sha256_file(application_manifest_path),
        "blind_input_closure_sha256": blind_input_closure_sha256,
        "reviewer_config_sha256": sha256_file(reviewer_config_path),
        "provider_profiles_sha256": sha256_file(provider_profiles_path),
        "assignment_sha256": assignments.assignment_sha256,
        "provider_locks": {
            alias: dict(lock) for alias, lock in sorted(provider_locks.items())
        },
        "protocol_files_sha256": protocol_file_hashes(),
        "runtime_files_sha256": runtime_file_hashes(reviewer_config_path),
        "jobs": jobs,
        "plan_path_concurrency": plan_path_concurrency,
    }
    return RunContract(
        **payload,
        contract_sha256=canonical_sha256(payload),
    )


def initialize_or_verify_run_contract(
    *,
    application_dir: Path,
    contract: RunContract,
) -> Path:
    application_dir.mkdir(parents=True, exist_ok=True)
    path = application_dir / "run_contract.json"
    if path.exists():
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"unsafe run contract path: {path}")
        existing = RunContract.model_validate_json(path.read_text(encoding="utf-8"))
        if existing != contract:
            raise RuntimeError(
                "run contract differs from the existing output; "
                "use a fresh run directory"
            )
        return path
    unexpected = [
        child.name
        for child in application_dir.iterdir()
        if child.name not in {"provider_locks", "window_assignments.json"}
    ]
    if unexpected:
        raise FileExistsError(
            "application directory contains state without a run contract: "
            + ", ".join(sorted(unexpected)[:5])
        )
    _atomic_write_contract(path, contract)
    return path


def _atomic_write_contract(path: Path, contract: RunContract) -> None:
    encoded = (contract.model_dump_json(indent=2) + "\n").encode("utf-8")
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


def load_run_contract(path: Path) -> RunContract:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    return RunContract.model_validate_json(path.read_text(encoding="utf-8"))


def protocol_file_hashes() -> dict[str, str]:
    package_root = Path(mv_law.__file__).resolve().parent
    included_suffixes = {".py", ".j2", ".yaml"}
    hashes: dict[str, str] = {}
    for path in sorted(package_root.rglob("*")):
        if (
            path.is_file()
            and path.suffix in included_suffixes
            and "__pycache__" not in path.parts
        ):
            hashes[path.relative_to(package_root).as_posix()] = sha256_file(path)
    return hashes


def runtime_file_hashes(reviewer_config_path: Path) -> dict[str, str]:
    """Bind dependency/build inputs assumed by the documented clone workflow."""

    repository_root = reviewer_config_path.resolve().parent.parent
    paths = {
        "pyproject.toml": repository_root / "pyproject.toml",
        "uv.lock": repository_root / "uv.lock",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "run contract requires repository runtime files: "
            + ", ".join(sorted(missing))
        )
    return {name: sha256_file(path) for name, path in sorted(paths.items())}


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "RunContract",
    "build_run_contract",
    "canonical_sha256",
    "initialize_or_verify_run_contract",
    "load_run_contract",
    "protocol_file_hashes",
    "runtime_file_hashes",
]
