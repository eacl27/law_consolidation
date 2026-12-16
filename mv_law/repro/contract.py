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

# Hash closures of the package source.
#
# The application closure is every protocol file that can influence what the
# blind application stage writes. The run contract binds it file by file
# (``protocol_files_sha256``), and the application seal binds the run contract.
#
# The scoring closure is the code that runs only after the seal. Its hash is
# recorded in every score output instead of the run contract, so a later
# scorer fix leaves a sealed run scorable.
#
# Membership follows the import graph, not the file name: a module that the
# application path imports belongs to the application closure. Every protocol
# file is therefore in the application closure unless it is one of the modules
# listed below or lies in the package reserved for later post-seal modules.
# ``tests/test_hash_closures.py`` derives both sets from the real import graph
# and fails when the application path loads a scoring-closure module.
#
# This file is itself in the application closure: editing the list makes
# every run that was sealed earlier unscorable. A post-seal module that is
# added after runs are sealed therefore goes into the reserved package.
_PROTOCOL_FILE_SUFFIXES = frozenset({".py", ".j2", ".yaml"})
SCORING_CLOSURE_FILES = frozenset(
    {
        "matcher_graph/application_provenance/application_metrics.py",
        "repro/lag.py",
        "repro/scoring.py",
    }
)
SCORING_CLOSURE_PACKAGE = "repro/post_seal/"


class RunContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_reviewer_run_contract_v1"] = (
        "mv_law_reviewer_run_contract_v1"
    )
    run_mode: Literal["homogeneous", "mixed_models"]
    information_condition: Literal["blind", "oracle_targets"] = "blind"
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
    information_condition: str = "blind",
) -> RunContract:
    payload = {
        "schema_version": "mv_law_reviewer_run_contract_v1",
        "run_mode": (
            "homogeneous" if len(assignments.models) == 1 else "mixed_models"
        ),
        "information_condition": information_condition,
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
        "protocol_files_sha256": application_closure_file_hashes(),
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


def _package_root() -> Path:
    return Path(mv_law.__file__).resolve().parent


def protocol_file_hashes() -> dict[str, str]:
    """Hash every protocol file of the package, in both closures."""

    package_root = _package_root()
    hashes: dict[str, str] = {}
    for path in sorted(package_root.rglob("*")):
        if (
            path.is_file()
            and path.suffix in _PROTOCOL_FILE_SUFFIXES
            and "__pycache__" not in path.parts
        ):
            hashes[path.relative_to(package_root).as_posix()] = sha256_file(path)
    return hashes


def is_scoring_closure_file(relative_path: str) -> bool:
    """Say whether a package-relative protocol file runs only after the seal."""

    return relative_path in SCORING_CLOSURE_FILES or relative_path.startswith(
        SCORING_CLOSURE_PACKAGE
    )


def application_closure_file_hashes() -> dict[str, str]:
    """Hash the files that the run contract and the application seal bind."""

    return {
        relative_path: digest
        for relative_path, digest in protocol_file_hashes().items()
        if not is_scoring_closure_file(relative_path)
    }


def scoring_closure_file_hashes() -> dict[str, str]:
    """Hash the files that run only after the application seal."""

    return {
        relative_path: digest
        for relative_path, digest in protocol_file_hashes().items()
        if is_scoring_closure_file(relative_path)
    }


def scoring_closure_sha256() -> str:
    """Return the one digest that score outputs record for the scorer."""

    return canonical_sha256(scoring_closure_file_hashes())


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
    "SCORING_CLOSURE_FILES",
    "SCORING_CLOSURE_PACKAGE",
    "RunContract",
    "application_closure_file_hashes",
    "build_run_contract",
    "canonical_sha256",
    "initialize_or_verify_run_contract",
    "is_scoring_closure_file",
    "load_run_contract",
    "protocol_file_hashes",
    "runtime_file_hashes",
    "scoring_closure_file_hashes",
    "scoring_closure_sha256",
]
