from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from mv_law.repro.io import load_model, resolve_manifest_path, sha256_file
from mv_law.repro.models import (
    BlindApplicationManifest,
    EvaluationManifest,
    LagManifest,
)

_EXPECTED_APPLICATION_WINDOWS = 149
_EXPECTED_APPLICATION_UNITS = 1_862
_EXPECTED_EVALUATION_WINDOWS = 149
_EXPECTED_EVALUATION_UNITS = 1_862
_EXPECTED_LAG_CASES = 1_862
_EXPECTED_AMENDMENT_TREES = 1_862
_EXPECTED_LINKED_SNAPSHOTS = 178
_EXPECTED_INVENTORY_ITEMS = 2_043
_EXPECTED_CHECKSUM_TARGETS = 2_044

RETAINED_APPLICATION_MANIFEST_SHA256 = (
    "ebedd3ae4ebfb99a44031938cd81b930f378a777c5a5a7d460ea328262cf044d"
)
RETAINED_BLIND_APPLICATION_CLOSURE_SHA256 = (
    "d803d13db85391afe9879c75255e93d4f8b6ff1af0cacbdc537270234de6d46c"
)
RETAINED_EVALUATION_MANIFEST_SHA256 = (
    "c8dcfa3e788d1ff7ee746d893e6126ea66e9cb566ef8787c215c00fcae362e4f"
)
RETAINED_LAG_MANIFEST_SHA256 = (
    "5a2b59f846e41541955c7aa1f43b813924dbcf7d72387e35013851a24368d26c"
)
RETAINED_INPUT_INVENTORY_SHA256 = (
    "a689b724aa658741e771b37f440b7c8ea771fccb71a9b9534f3350e64dd933d2"
)
RETAINED_SHA256SUMS_SHA256 = (
    "fbc21d2624f72e430c728eb03e57974f40753f2a830d43cfa6ac4529cd9ca81f"
)

_EXPECTED_INVENTORY_SUMMARY = {
    "application_amendment_tree_count": 1_862,
    "application_snapshot_count": 149,
    "application_unit_count": 1_862,
    "application_window_count": 149,
    "evaluation_snapshot_count": 149,
    "evaluation_unit_count": 1_862,
    "evaluation_window_count": 149,
    "item_count": 2_043,
    "lag_case_count": 1_862,
    "shared_snapshot_count": 120,
    "snapshot_file_count": 178,
    "total_size_bytes": 303_990_583,
}
_INVENTORY_ROLES = frozenset({"application", "evaluation", "lag"})


def verify_blind_application_bundle(
    application_manifest_path: Path,
    *,
    expected_manifest_sha256: str,
    expected_closure_sha256: str,
) -> dict[str, Any]:
    """Verify only files that blind application is allowed to observe.

    This function deliberately does not enumerate, stat, open, or hash the
    evaluation manifest, later-only snapshots, lag inputs, or whole-bundle
    inventories.  Call :func:`verify_reviewer_bundle` only after application
    output has been sealed.
    """

    _require_sha256(expected_manifest_sha256, label="expected application")
    _require_sha256(expected_closure_sha256, label="expected blind closure")
    if application_manifest_path.is_symlink():
        raise RuntimeError("application manifest must not be a symlink")
    manifest_path = application_manifest_path.resolve()
    if not manifest_path.is_file():
        raise RuntimeError("application manifest is missing")
    manifest_sha256 = sha256_file(manifest_path)
    if manifest_sha256 != expected_manifest_sha256:
        raise RuntimeError("application manifest sha256 mismatch")

    application = load_model(manifest_path, BlindApplicationManifest)
    application_units = sum(len(window.source_units) for window in application.windows)
    if (
        len(application.windows) != _EXPECTED_APPLICATION_WINDOWS
        or application_units != _EXPECTED_APPLICATION_UNITS
    ):
        raise RuntimeError("blind application cohort differs from the retained closure")

    referenced: dict[str, Path] = {
        application_manifest_path.name: manifest_path,
    }
    earlier_snapshots: set[str] = set()
    amendment_trees: set[str] = set()
    for window in application.windows:
        earlier_snapshots.add(window.earlier_snapshot)
        referenced[window.earlier_snapshot] = _blind_input_path(
            manifest_path,
            window.earlier_snapshot,
        )
        for unit in window.source_units:
            amendment_trees.add(unit.amendment_tree)
            referenced[unit.amendment_tree] = _blind_input_path(
                manifest_path,
                unit.amendment_tree,
            )
    if (
        len(earlier_snapshots) != _EXPECTED_APPLICATION_WINDOWS
        or len(amendment_trees) != _EXPECTED_AMENDMENT_TREES
    ):
        raise RuntimeError(
            "blind application file links differ from the retained closure"
        )

    artifact_rows = [
        {
            "path": relative,
            "sha256": sha256_file(path),
        }
        for relative, path in sorted(referenced.items())
    ]
    closure_sha256 = hashlib.sha256(
        json.dumps(
            artifact_rows,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    if closure_sha256 != expected_closure_sha256:
        raise RuntimeError("blind application input closure sha256 mismatch")
    return {
        "schema_version": "mv_law_blind_application_verification_v1",
        "bundle_dir": str(manifest_path.parent),
        "application_manifest_sha256": manifest_sha256,
        "application_windows": len(application.windows),
        "application_units": application_units,
        "unique_earlier_snapshots": len(earlier_snapshots),
        "amendment_tree_files": len(amendment_trees),
        "verified_file_count": len(artifact_rows),
        "input_closure_sha256": closure_sha256,
        "ok": True,
    }


def _blind_input_path(manifest_path: Path, raw_path: str) -> Path:
    relative = Path(raw_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(
            f"blind application path must stay bundle-relative: {raw_path!r}"
        )
    cursor = manifest_path.parent
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise RuntimeError(f"blind application input uses a symlink: {raw_path}")
    resolved = resolve_manifest_path(manifest_path, raw_path)
    if not resolved.is_file():
        raise RuntimeError(f"blind application input is missing: {raw_path}")
    return resolved


def verify_reviewer_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Verify the complete public input closure, including withheld inputs."""

    bundle_dir = bundle_dir.resolve()
    if not bundle_dir.is_dir():
        raise RuntimeError(f"reviewer data directory is missing: {bundle_dir}")
    symlinks = sorted(
        str(path.relative_to(bundle_dir))
        for path in bundle_dir.rglob("*")
        if path.is_symlink()
    )
    if symlinks:
        raise RuntimeError(
            json.dumps(
                {"symlinks_not_allowed": symlinks},
                ensure_ascii=False,
                indent=2,
            )
        )

    application_path = bundle_dir / "application.json"
    evaluation_path = bundle_dir / "evaluation.json"
    lag_path = bundle_dir / "lag.json"
    inventory_path = bundle_dir / "manifest.json"
    checksum_path = bundle_dir / "SHA256SUMS"

    fixed_hash_errors = _verify_fixed_metadata(
        {
            application_path: RETAINED_APPLICATION_MANIFEST_SHA256,
            evaluation_path: RETAINED_EVALUATION_MANIFEST_SHA256,
            lag_path: RETAINED_LAG_MANIFEST_SHA256,
            inventory_path: RETAINED_INPUT_INVENTORY_SHA256,
            checksum_path: RETAINED_SHA256SUMS_SHA256,
        }
    )
    application = load_model(application_path, BlindApplicationManifest)
    evaluation = load_model(evaluation_path, EvaluationManifest)
    lag = load_model(lag_path, LagManifest)

    missing: list[str] = []
    earlier_snapshots: set[str] = set()
    amendment_trees: set[str] = set()
    for window in application.windows:
        earlier_snapshots.add(window.earlier_snapshot)
        _record_required_file(
            application_path,
            window.earlier_snapshot,
            missing,
        )
        for unit in window.source_units:
            amendment_trees.add(unit.amendment_tree)
            _record_required_file(
                application_path,
                unit.amendment_tree,
                missing,
            )

    later_snapshots: set[str] = set()
    for window in evaluation.windows:
        later_snapshots.add(window.later_snapshot)
        _record_required_file(
            evaluation_path,
            window.later_snapshot,
            missing,
        )

    expected_roles = _expected_inventory_roles(
        earlier_snapshots=earlier_snapshots,
        later_snapshots=later_snapshots,
        amendment_trees=amendment_trees,
    )
    inventory_errors, inventory_count = _verify_inventory(
        bundle_dir=bundle_dir,
        inventory_path=inventory_path,
        expected_roles=expected_roles,
    )
    checksum_errors, checksum_count = _verify_checksums(
        bundle_dir=bundle_dir,
        checksum_path=checksum_path,
    )

    application_units = sum(len(window.source_units) for window in application.windows)
    evaluation_units = sum(len(window.source_units) for window in evaluation.windows)
    application_keys = {
        (
            window.law,
            window.window_key,
            unit.document_id,
            unit.unit_id,
        )
        for window in application.windows
        for unit in window.source_units
    }
    evaluation_keys = {
        (
            window.law,
            window.window_key,
            unit.document_id,
            unit.unit_id,
        )
        for window in evaluation.windows
        for unit in window.source_units
    }
    identity_errors: list[str] = []
    if application_keys != evaluation_keys:
        identity_errors.append(
            "application/evaluation unit identities differ: "
            f"application_only={len(application_keys - evaluation_keys)} "
            f"evaluation_only={len(evaluation_keys - application_keys)}"
        )
    lag_keys = {
        (case.law, case.window, case.document_id, case.unit_id) for case in lag.cases
    }
    if application_keys != lag_keys:
        identity_errors.append(
            "application/lag unit identities differ: "
            f"application_only={len(application_keys - lag_keys)} "
            f"lag_only={len(lag_keys - application_keys)}"
        )

    tree_files = {
        path.relative_to(bundle_dir).as_posix()
        for path in (bundle_dir / "amendment_trees").rglob("*.md")
        if path.is_file()
    }
    snapshot_files = {
        path.relative_to(bundle_dir).as_posix()
        for path in (bundle_dir / "snapshots").rglob("*.xml")
        if path.is_file()
    }
    linked_snapshots = earlier_snapshots | later_snapshots
    if tree_files != amendment_trees:
        identity_errors.append(
            "amendment tree directory differs from application links: "
            f"unlinked={len(tree_files - amendment_trees)} "
            f"missing={len(amendment_trees - tree_files)}"
        )
    if snapshot_files != linked_snapshots:
        identity_errors.append(
            "snapshot directory differs from application/evaluation links: "
            f"unlinked={len(snapshot_files - linked_snapshots)} "
            f"missing={len(linked_snapshots - snapshot_files)}"
        )

    expected_counts = {
        "application_windows": _EXPECTED_APPLICATION_WINDOWS,
        "application_units": _EXPECTED_APPLICATION_UNITS,
        "evaluation_windows": _EXPECTED_EVALUATION_WINDOWS,
        "evaluation_units": _EXPECTED_EVALUATION_UNITS,
        "lag_cases": _EXPECTED_LAG_CASES,
        "amendment_tree_files": _EXPECTED_AMENDMENT_TREES,
        "linked_snapshot_files": _EXPECTED_LINKED_SNAPSHOTS,
        "inventory_items": _EXPECTED_INVENTORY_ITEMS,
        "checksum_files": _EXPECTED_CHECKSUM_TARGETS,
    }
    actual_counts = {
        "application_windows": len(application.windows),
        "application_units": application_units,
        "evaluation_windows": len(evaluation.windows),
        "evaluation_units": evaluation_units,
        "lag_cases": len(lag.cases),
        "amendment_tree_files": len(tree_files),
        "linked_snapshot_files": len(snapshot_files),
        "inventory_items": inventory_count,
        "checksum_files": checksum_count,
    }
    if actual_counts != expected_counts:
        identity_errors.append(
            "reviewer data cohort differs from the retained closure: "
            f"expected={expected_counts} actual={actual_counts}"
        )

    errors = {
        "fixed_hash_errors": fixed_hash_errors,
        "missing": sorted(set(missing)),
        "identity_errors": identity_errors,
        "inventory_errors": inventory_errors,
        "checksum_errors": checksum_errors,
    }
    if any(errors.values()):
        raise RuntimeError(json.dumps(errors, ensure_ascii=False, indent=2))

    return {
        "schema_version": "mv_law_reviewer_data_verification_v1",
        "bundle_dir": str(bundle_dir),
        **actual_counts,
        "unique_earlier_snapshots": len(earlier_snapshots),
        "unique_later_snapshots": len(later_snapshots),
        "shared_snapshots": len(earlier_snapshots & later_snapshots),
        "ok": True,
    }


def _require_sha256(value: str, *, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} sha256 is invalid")


def _verify_fixed_metadata(expected_hashes: dict[Path, str]) -> list[str]:
    errors: list[str] = []
    for path, expected in expected_hashes.items():
        if not path.is_file():
            errors.append(f"missing retained metadata: {path.name}")
        elif sha256_file(path) != expected:
            errors.append(f"retained metadata checksum mismatch: {path.name}")
    return errors


def _record_required_file(
    manifest_path: Path,
    raw_path: str,
    missing: list[str],
) -> None:
    try:
        path = resolve_manifest_path(manifest_path, raw_path)
    except ValueError as exc:
        missing.append(str(exc))
        return
    if not path.is_file():
        missing.append(str(path))


def _expected_inventory_roles(
    *,
    earlier_snapshots: set[str],
    later_snapshots: set[str],
    amendment_trees: set[str],
) -> dict[str, set[str]]:
    roles: dict[str, set[str]] = defaultdict(set)
    roles["application.json"].add("application")
    roles["evaluation.json"].add("evaluation")
    roles["lag.json"].add("lag")
    for relative in earlier_snapshots:
        roles[relative].add("application")
    for relative in later_snapshots:
        roles[relative].add("evaluation")
    for relative in amendment_trees:
        roles[relative].add("application")
    return dict(roles)


def _verify_checksums(
    *,
    bundle_dir: Path,
    checksum_path: Path,
) -> tuple[list[str], int]:
    if not checksum_path.is_file():
        return ["missing SHA256SUMS"], 0
    errors: list[str] = []
    checksum_targets: set[str] = set()
    for line_number, line in enumerate(
        checksum_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        expected, separator, relative = line.partition("  ")
        if not separator:
            errors.append(f"invalid checksum line {line_number}")
            continue
        try:
            _require_sha256(expected, label=f"checksum line {line_number}")
            path = resolve_manifest_path(checksum_path, relative)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if relative in checksum_targets:
            errors.append(f"duplicate checksum target: {relative}")
            continue
        checksum_targets.add(relative)
        if not path.is_file():
            errors.append(f"missing checksum target: {relative}")
        elif sha256_file(path) != expected:
            errors.append(f"checksum mismatch: {relative}")

    actual_files = {
        path.relative_to(bundle_dir).as_posix()
        for path in bundle_dir.rglob("*")
        if path.is_file() and path != checksum_path
    }
    errors.extend(
        f"file absent from SHA256SUMS: {relative}"
        for relative in sorted(actual_files - checksum_targets)
    )
    errors.extend(
        f"checksum target absent from bundle: {relative}"
        for relative in sorted(checksum_targets - actual_files)
    )
    return errors, len(checksum_targets)


def _verify_inventory(
    *,
    bundle_dir: Path,
    inventory_path: Path,
    expected_roles: dict[str, set[str]],
) -> tuple[list[str], int]:
    if not inventory_path.is_file():
        return ["missing manifest.json"], 0
    try:
        manifest = json.loads(inventory_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"invalid manifest.json: {exc}"], 0
    if not isinstance(manifest, dict):
        return ["manifest.json must contain an object"], 0

    errors: list[str] = []
    if set(manifest) != {"schema_version", "summary", "items"}:
        errors.append("manifest.json has unexpected top-level fields")
    if manifest.get("schema_version") != "mv_law_reviewer_inputs_inventory_v1":
        errors.append(
            "manifest.json schema_version must be mv_law_reviewer_inputs_inventory_v1"
        )
    if manifest.get("summary") != _EXPECTED_INVENTORY_SUMMARY:
        errors.append("manifest.json summary differs from the retained closure")
    items = manifest.get("items")
    if not isinstance(items, list):
        return [*errors, "manifest.json items must be a list"], 0

    inventory_targets: set[str] = set()
    inventory_size_bytes = 0
    item_paths: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"inventory item {index} must be an object")
            continue
        if set(item) != {"path", "roles", "sha256", "size_bytes"}:
            errors.append(f"inventory item {index} has unexpected fields")
            continue
        relative = item.get("path")
        roles = item.get("roles")
        expected_sha256 = item.get("sha256")
        size_bytes = item.get("size_bytes")
        if not isinstance(relative, str) or not relative:
            errors.append(f"inventory item {index} has an invalid path")
            continue
        if relative in inventory_targets:
            errors.append(f"duplicate inventory target: {relative}")
            continue
        inventory_targets.add(relative)
        item_paths.append(relative)

        if (
            not isinstance(roles, list)
            or not roles
            or any(not isinstance(role, str) or not role for role in roles)
        ):
            errors.append(f"inventory item {index} has invalid roles")
        elif roles != sorted(set(roles)) or not set(roles).issubset(_INVENTORY_ROLES):
            errors.append(
                f"inventory item {index} roles must be sorted, unique, "
                "and from the closed role set"
            )
        elif set(roles) != expected_roles.get(relative, set()):
            errors.append(f"inventory roles differ from manifest use: {relative}")

        try:
            path = resolve_manifest_path(inventory_path, relative)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not path.is_file():
            errors.append(f"missing inventory target: {relative}")
            continue
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool):
            errors.append(f"inventory item {index} has invalid size_bytes")
        elif path.stat().st_size != size_bytes:
            errors.append(f"inventory size mismatch: {relative}")
        else:
            inventory_size_bytes += size_bytes
        try:
            _require_sha256(expected_sha256, label=f"inventory item {index}")
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if sha256_file(path) != expected_sha256:
                errors.append(f"inventory checksum mismatch: {relative}")

    if item_paths != sorted(item_paths):
        errors.append("manifest.json items must be sorted by path")
    if inventory_targets != set(expected_roles):
        errors.extend(
            f"expected input absent from manifest.json: {relative}"
            for relative in sorted(set(expected_roles) - inventory_targets)
        )
        errors.extend(
            f"unexpected input in manifest.json: {relative}"
            for relative in sorted(inventory_targets - set(expected_roles))
        )
    if len(inventory_targets) != _EXPECTED_INVENTORY_SUMMARY["item_count"]:
        errors.append("manifest.json item_count differs from its inventory")
    if inventory_size_bytes != _EXPECTED_INVENTORY_SUMMARY["total_size_bytes"]:
        errors.append("manifest.json total_size_bytes differs from its inventory")

    actual_targets = {
        path.relative_to(bundle_dir).as_posix()
        for path in bundle_dir.rglob("*")
        if path.is_file() and path not in {inventory_path, bundle_dir / "SHA256SUMS"}
    }
    errors.extend(
        f"file absent from manifest.json: {relative}"
        for relative in sorted(actual_targets - inventory_targets)
    )
    errors.extend(
        f"inventory target absent from bundle: {relative}"
        for relative in sorted(inventory_targets - actual_targets)
    )
    return errors, len(inventory_targets)


__all__ = [
    "RETAINED_APPLICATION_MANIFEST_SHA256",
    "RETAINED_BLIND_APPLICATION_CLOSURE_SHA256",
    "RETAINED_EVALUATION_MANIFEST_SHA256",
    "RETAINED_INPUT_INVENTORY_SHA256",
    "RETAINED_LAG_MANIFEST_SHA256",
    "RETAINED_SHA256SUMS_SHA256",
    "verify_blind_application_bundle",
    "verify_reviewer_bundle",
]
