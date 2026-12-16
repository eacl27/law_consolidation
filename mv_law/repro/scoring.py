from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mv_law.application.canonical import build_canonical_prepared_diff, from_xml_path
from mv_law.matcher_graph.application_provenance.application_metrics import (
    _aggregate_summary as _aggregate_application_metrics,
)
from mv_law.matcher_graph.application_provenance.application_metrics import (
    build_application_metrics_report,
    write_application_metrics_report,
)
from mv_law.matcher_graph.application_provenance.models import ApplicationRunResult
from mv_law.repro.checkpoint import verify_application_seal
from mv_law.repro.contract import (
    application_closure_file_hashes,
    canonical_sha256,
    load_run_contract,
    protocol_file_hashes,
    runtime_file_hashes,
    scoring_closure_sha256,
)
from mv_law.repro.data import RETAINED_EVALUATION_MANIFEST_SHA256
from mv_law.repro.io import load_model, resolve_manifest_path, sha256_file
from mv_law.repro.models import (
    BlindApplicationManifest,
    ScoringManifest,
    ScoringWindow,
)
from mv_law.repro.routing import (
    load_assignment_manifest,
)

_SCORE_SCHEMA = "mv_law_legacy_v6_score_v1"
_SCORE_COMPLETION_SCHEMA = "mv_law_legacy_v6_score_completion_v1"
_SCORING_PROTOCOL = "legacy_v6_batch_attribution"
_LEGACY_LIMITATION = (
    "Changed target keys are attributed at the historical transaction-batch "
    "boundary and may therefore include keys changed for peer units in the same "
    "batch. This protocol is retained solely for legacy-v6 reproducibility."
)
# Fields of a completion marker that name the scorer, not the sealed run. They
# are the only fields that differ when the same run is scored again after a
# change to the scoring closure.
_SCORER_BINDING_FIELDS = frozenset({"implementation_sha256", "scoring_closure_sha256"})


def score_legacy_sealed_run(
    *,
    application_run_dir: Path,
    application_manifest_path: Path,
    evaluation_manifest_path: Path,
    assignment_manifest_path: Path,
    output_dir: Path,
    expected_evaluation_manifest_sha256: str = RETAINED_EVALUATION_MANIFEST_SHA256,
) -> dict[str, Any]:
    """Score only after the blind application seal verifies completely.

    The sealed run contract binds the application closure: the current
    application code and dependencies must equal the sealed ones. The scoring
    closure is not part of that contract. Its hash is recorded in the score
    summary and in the completion marker, so a scorer fix keeps a sealed run
    scorable and every score output names the scorer that produced it.
    """

    application_run_dir = application_run_dir.resolve()
    output_dir = output_dir.resolve()
    seal = verify_application_seal(application_run_dir)
    seal_sha256 = sha256_file(application_run_dir / "run_seal.json")
    implementation_sha256 = _implementation_sha256()
    scoring_closure = scoring_closure_sha256()
    contract = load_run_contract(application_run_dir / "run_contract.json")
    repository_config = (
        Path(__file__).resolve().parents[2] / "configs" / "reviewer.toml"
    )
    if (
        contract.contract_sha256 != seal.run_contract_sha256
        or contract.scoring_protocol != _SCORING_PROTOCOL
        or contract.protocol_files_sha256 != application_closure_file_hashes()
        or contract.runtime_files_sha256
        != runtime_file_hashes(repository_config)
    ):
        raise RuntimeError(
            "application closure, dependencies, or scoring protocol differ "
            "from the sealed run contract"
        )

    application_manifest_path = application_manifest_path.resolve()
    if sha256_file(application_manifest_path) != seal.input_manifest_sha256:
        raise RuntimeError("blind application manifest differs from the sealed input")
    application_manifest = load_model(
        application_manifest_path,
        BlindApplicationManifest,
    )

    # Evaluation material is deliberately loaded only after the two checks above.
    evaluation_manifest_path = evaluation_manifest_path.resolve()
    evaluation_sha256 = sha256_file(evaluation_manifest_path)
    if evaluation_sha256 != expected_evaluation_manifest_sha256:
        raise RuntimeError("evaluation manifest differs from the retained closure")
    evaluation = load_model(evaluation_manifest_path, ScoringManifest)
    assignments = load_assignment_manifest(assignment_manifest_path.resolve())
    if assignments.assignment_sha256 != contract.assignment_sha256:
        raise RuntimeError("scoring assignment differs from the sealed run contract")

    expected_binding = {
        "application_seal_sha256": seal_sha256,
        "run_contract_sha256": seal.run_contract_sha256,
        "application_manifest_sha256": seal.input_manifest_sha256,
        "evaluation_manifest_sha256": evaluation_sha256,
        "assignment_sha256": assignments.assignment_sha256,
        "scoring_protocol": _SCORING_PROTOCOL,
        "implementation_sha256": implementation_sha256,
        "scoring_closure_sha256": scoring_closure,
    }
    if output_dir.exists() and any(output_dir.iterdir()):
        return _verify_completed_score(
            output_dir,
            expected_binding=expected_binding,
            expected_evaluation_manifest_sha256=(
                expected_evaluation_manifest_sha256
            ),
        )

    score_by_key = {
        (window.law.lower(), window.from_date, window.to_date): window
        for window in evaluation.windows
    }
    blind_by_key = {
        (window.law.lower(), window.from_date, window.to_date): window
        for window in application_manifest.windows
    }
    _verify_scoring_cohort(blind_by_key=blind_by_key, score_by_key=score_by_key)
    assignment_by_key = {
        assignment.window_key: assignment for assignment in assignments.assignments
    }

    staging = output_dir.parent / f".mv-law-score.{uuid.uuid4().hex}.tmp"
    staging.mkdir(parents=True)
    try:
        status_counts: Counter[str] = Counter()
        metrics_by_law: dict[str, dict[str, Any]] = {}
        model_windows: dict[str, list[Any]] = defaultdict(list)
        scored_assignment_keys: list[str] = []
        scored_window_count = 0
        scored_unit_count = 0

        for law, relative_report in sorted(seal.application_reports.items()):
            application_report = _safe_child(application_run_dir, relative_report)
            application = ApplicationRunResult.model_validate_json(
                application_report.read_text(encoding="utf-8")
            )
            enriched = _enrich_application_with_truth(
                application=application,
                application_output_dir=application_report.parent,
                application_manifest_path=application_manifest_path,
                evaluation_manifest_path=evaluation_manifest_path,
                score_by_key=score_by_key,
                staging=staging,
            )
            enriched_dir = staging / "enriched" / law
            enriched_dir.mkdir(parents=True, exist_ok=True)
            enriched_path = enriched_dir / "application_provenance_report.json"
            enriched_path.write_text(
                enriched.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            report = build_application_metrics_report(
                application_report_path=enriched_path
            )
            law_output = staging / "metrics" / law
            write_application_metrics_report(report, output_dir=law_output)
            metrics_by_law[law] = report.summary

            for window_trace, window_report in zip(
                enriched.windows,
                report.windows,
                strict=True,
            ):
                assignment_key = (
                    f"{window_trace.window.law.lower()}-"
                    f"{window_trace.window.from_date}__{window_trace.window.to_date}"
                )
                try:
                    assignment = assignment_by_key[assignment_key]
                except KeyError as exc:
                    raise RuntimeError(
                        f"model assignment missing during scoring: {assignment_key}"
                    ) from exc
                model_windows[assignment.model_alias].append(window_report)
                scored_assignment_keys.append(assignment_key)
                scored_window_count += 1
                scored_unit_count += len(window_trace.path_traces)
                status_counts.update(trace.status for trace in window_trace.path_traces)

        if Counter(scored_assignment_keys) != Counter(assignment_by_key.keys()):
            raise RuntimeError(
                "scored application windows differ from the assignment cohort"
            )
        model_summaries = {
            alias: {
                "window_count": len(windows),
                "metrics": _aggregate_application_metrics(windows),
            }
            for alias, windows in sorted(model_windows.items())
        }
        summary = {
            "schema_version": _SCORE_SCHEMA,
            "scoring_protocol": _SCORING_PROTOCOL,
            "legacy_limitation": _LEGACY_LIMITATION,
            "seal_verified_before_scoring": True,
            "information_condition": seal.information_condition,
            "mixed_model_run": len(model_summaries) > 1,
            "application_seal_sha256": seal_sha256,
            "run_contract_sha256": seal.run_contract_sha256,
            "application_manifest_sha256": seal.input_manifest_sha256,
            "evaluation_manifest_sha256": evaluation_sha256,
            "assignment_sha256": assignments.assignment_sha256,
            "implementation_sha256": implementation_sha256,
            "scoring_closure_sha256": scoring_closure,
            "window_count": scored_window_count,
            "unit_count": scored_unit_count,
            "application_status_counts": dict(sorted(status_counts.items())),
            "laws": metrics_by_law,
            "models": model_summaries,
        }
        _rewrite_staging_paths(staging=staging, destination=output_dir)
        _atomic_write_json(staging / "score_summary.json", summary)
        completion = {
            "schema_version": _SCORE_COMPLETION_SCHEMA,
            **expected_binding,
            "artifact_sha256": _artifact_hashes(
                staging,
                excluded={"score_completion.json"},
            ),
        }
        _atomic_write_json(staging / "score_completion.json", completion)
        if output_dir.exists():
            if any(output_dir.iterdir()):
                raise FileExistsError(
                    f"scoring output directory is not empty: {output_dir}"
                )
            output_dir.rmdir()
        staging.replace(output_dir)
        _fsync_directory(output_dir.parent)
        return summary
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def verify_legacy_score(
    output_dir: Path,
    *,
    expected_evaluation_manifest_sha256: str = RETAINED_EVALUATION_MANIFEST_SHA256,
    expected_application_seal_sha256: str | None = None,
    expected_assignment_sha256: str | None = None,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    completion = _load_json(output_dir / "score_completion.json")
    if completion.get("schema_version") != _SCORE_COMPLETION_SCHEMA:
        raise RuntimeError("legacy score completion marker has the wrong schema")
    if completion.get("scoring_closure_sha256") != scoring_closure_sha256():
        raise RuntimeError(
            "legacy score was produced by a different scoring implementation"
        )
    if completion.get("implementation_sha256") != _implementation_sha256():
        raise RuntimeError("legacy score was produced by a different implementation")
    if (
        completion.get("evaluation_manifest_sha256")
        != expected_evaluation_manifest_sha256
    ):
        raise RuntimeError("legacy score uses a different evaluation manifest")
    if (
        expected_application_seal_sha256 is not None
        and completion.get("application_seal_sha256")
        != expected_application_seal_sha256
    ):
        raise RuntimeError("legacy score belongs to a different application seal")
    if (
        expected_assignment_sha256 is not None
        and completion.get("assignment_sha256") != expected_assignment_sha256
    ):
        raise RuntimeError("legacy score belongs to a different assignment")
    expected_artifacts = completion.get("artifact_sha256")
    if not isinstance(expected_artifacts, dict):
        raise RuntimeError("legacy score completion marker lacks an inventory")
    actual_artifacts = _artifact_hashes(
        output_dir,
        excluded={"score_completion.json"},
    )
    if expected_artifacts != actual_artifacts:
        raise RuntimeError("legacy score artifacts changed after completion")
    summary = _load_json(output_dir / "score_summary.json")
    if summary.get("scoring_protocol") != _SCORING_PROTOCOL:
        raise RuntimeError("legacy score summary protocol changed")
    binding_fields = (
        "application_seal_sha256",
        "run_contract_sha256",
        "application_manifest_sha256",
        "evaluation_manifest_sha256",
        "assignment_sha256",
        "implementation_sha256",
        "scoring_closure_sha256",
    )
    if any(summary.get(field) != completion.get(field) for field in binding_fields):
        raise RuntimeError("legacy score summary binding differs from completion")
    return summary


def _verify_completed_score(
    output_dir: Path,
    *,
    expected_binding: Mapping[str, str],
    expected_evaluation_manifest_sha256: str,
) -> dict[str, Any]:
    completion_path = output_dir / "score_completion.json"
    if not completion_path.is_file() or completion_path.is_symlink():
        raise FileExistsError(
            f"scoring output directory is non-empty and incomplete: {output_dir}"
        )
    completion = _load_json(completion_path)
    mismatched = {
        key for key, value in expected_binding.items() if completion.get(key) != value
    }
    if mismatched and mismatched <= _SCORER_BINDING_FIELDS:
        # Same sealed run, different scorer: keep the earlier result intact.
        raise FileExistsError(
            "scoring output directory was produced by a different scoring "
            f"implementation; move it aside or use a fresh directory: {output_dir}"
        )
    if mismatched:
        raise FileExistsError(
            f"scoring output directory belongs to a different contract: {output_dir}"
        )
    return verify_legacy_score(
        output_dir,
        expected_evaluation_manifest_sha256=expected_evaluation_manifest_sha256,
    )


def _implementation_sha256() -> str:
    """Hash all code behind a score: both closures and the dependency lock."""

    repository_config = (
        Path(__file__).resolve().parents[2] / "configs" / "reviewer.toml"
    )
    return canonical_sha256(
        {
            "protocol_files_sha256": protocol_file_hashes(),
            "runtime_files_sha256": runtime_file_hashes(repository_config),
        }
    )


def _enrich_application_with_truth(
    *,
    application: ApplicationRunResult,
    application_output_dir: Path,
    application_manifest_path: Path,
    evaluation_manifest_path: Path,
    score_by_key: Mapping[tuple[str, str, str], ScoringWindow],
    staging: Path,
) -> ApplicationRunResult:
    enriched_windows = []
    for window_trace in application.windows:
        identity = (
            window_trace.window.law.lower(),
            window_trace.window.from_date,
            window_trace.window.to_date,
        )
        try:
            score_window = score_by_key[identity]
        except KeyError as exc:
            raise RuntimeError(f"evaluation manifest has no window {identity}") from exc
        truth = {
            (unit.document_id, unit.unit_id): unit
            for unit in score_window.source_units
        }
        truth_identities = Counter(truth.keys())
        runtime_identities = Counter(
            (unit.document_id, unit.unit_id)
            for unit in window_trace.window.source_units
        )
        trace_identities = Counter(
            (trace.document_id, trace.unit_id)
            for trace in window_trace.path_traces
        )
        if runtime_identities != truth_identities:
            raise RuntimeError(
                f"application source-unit cohort differs for {identity}"
            )
        if trace_identities != truth_identities:
            raise RuntimeError(
                f"application path-trace cohort differs for {identity}"
            )
        runtime_units = []
        for unit in window_trace.window.source_units:
            try:
                unit_truth = truth[(unit.document_id, unit.unit_id)]
            except KeyError as exc:
                raise RuntimeError(
                    "evaluation manifest has no source unit "
                    f"{(*identity, unit.document_id, unit.unit_id)}"
                ) from exc
            runtime_units.append(
                unit.model_copy(
                    update={
                        "expected_target_keys": list(unit_truth.expected_target_keys),
                        "candidate_target_keys": [],
                    }
                )
            )
        path_traces = []
        for path_trace in window_trace.path_traces:
            unit_truth = truth.get((path_trace.document_id, path_trace.unit_id))
            path_traces.append(
                path_trace.model_copy(
                    update={
                        "expected_target_keys": (
                            []
                            if unit_truth is None
                            else list(unit_truth.expected_target_keys)
                        ),
                        "candidate_target_keys": [],
                    }
                )
            )

        earlier = resolve_manifest_path(
            application_manifest_path,
            f"snapshots/{identity[0]}/{identity[1]}.xml",
        )
        later = resolve_manifest_path(
            evaluation_manifest_path,
            score_window.later_snapshot,
        )
        previous = from_xml_path(earlier, law=identity[0], date=identity[1])
        current = from_xml_path(later, law=identity[0], date=identity[2])
        actual = build_canonical_prepared_diff(
            law=identity[0],
            previous=previous,
            current=current,
            previous_structure_path=str(earlier),
            current_structure_path=str(later),
        )
        actual_path = (
            staging
            / "actual_diffs"
            / identity[0]
            / f"{identity[1]}__{identity[2]}.diff.json"
        )
        actual_path.parent.mkdir(parents=True, exist_ok=True)
        actual_path.write_text(
            actual.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

        runtime_window = window_trace.window.model_copy(
            update={
                "diff_path": str(actual_path),
                "source_units": runtime_units,
            }
        )
        enriched_windows.append(
            window_trace.model_copy(
                update={
                    "window": runtime_window,
                    "path_traces": path_traces,
                }
            )
        )

    # Predicted artifacts stay in the sealed application directory. The
    # derived enriched report is score-only and deliberately points there.
    return application.model_copy(
        update={
            "output_dir": str(application_output_dir.resolve()),
            "windows": enriched_windows,
        }
    )


def _verify_scoring_cohort(
    *,
    blind_by_key: Mapping[tuple[str, str, str], Any],
    score_by_key: Mapping[tuple[str, str, str], ScoringWindow],
) -> None:
    if set(blind_by_key) != set(score_by_key):
        raise RuntimeError("evaluation windows differ from blind application windows")
    for identity, blind in blind_by_key.items():
        scoring = score_by_key[identity]
        blind_units = Counter(
            (unit.document_id, unit.unit_id) for unit in blind.source_units
        )
        scoring_units = Counter(
            (unit.document_id, unit.unit_id) for unit in scoring.source_units
        )
        if blind_units != scoring_units:
            raise RuntimeError(f"evaluation unit cohort differs for {identity}")


def _safe_child(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise RuntimeError(f"unsafe sealed artifact path: {relative}")
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"sealed artifact escaped run: {relative}") from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _artifact_hashes(root: Path, *, excluded: set[str]) -> dict[str, str]:
    artifacts = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"score output contains a symlink: {path}")
        relative = path.relative_to(root).as_posix()
        if path.is_file() and relative not in excluded:
            artifacts[relative] = sha256_file(path)
    return artifacts


def _rewrite_staging_paths(*, staging: Path, destination: Path) -> None:
    source_prefix = str(staging.resolve())
    destination_prefix = str(destination.resolve())

    def rewrite(value: Any) -> Any:
        if isinstance(value, str) and value.startswith(source_prefix):
            return destination_prefix + value[len(source_prefix) :]
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        return value

    for path in sorted(staging.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rewritten = rewrite(payload)
        if rewritten != payload:
            path.write_text(
                json.dumps(rewritten, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


def _load_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON file: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON file must contain an object: {path}")
    return payload


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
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
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "score_legacy_sealed_run",
    "verify_legacy_score",
]
