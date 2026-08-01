from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import traceback
import uuid
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mv_law.application.canonical import CanonicalLLMMaterializer
from mv_law.application.contracts.planning import ApplicationStep1Planner
from mv_law.llm import StructuredLLM
from mv_law.llm.trace_metrics import TokenCostAggregate
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationRunResult,
    ApplicationRunSummary,
)
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.journal import JournalingStructuredLLM
from mv_law.repro.models import BlindApplicationManifest, RunSeal
from mv_law.repro.routing import (
    WindowAssignment,
    WindowAssignmentManifest,
    canonical_window_key,
)
from mv_law.repro.runner import _run_blind_law

_WINDOW_COMPLETION_SCHEMA = "mv_law_window_completion_v1"
_WINDOW_FAILURE_SCHEMA = "mv_law_window_failure_v1"


class IncompleteApplicationRun(RuntimeError):
    def __init__(self, *, completed: int, total: int, failed: int) -> None:
        self.completed = completed
        self.total = total
        self.failed = failed
        super().__init__(
            f"application run incomplete: completed={completed}/{total} failed={failed}"
        )


async def run_checkpointed_application(
    *,
    manifest_path: Path,
    output_dir: Path,
    assignments: WindowAssignmentManifest,
    runners: Mapping[str, StructuredLLM],
    contract_sha256: str,
    jobs: int,
    plan_path_concurrency: int,
) -> RunSeal:
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if plan_path_concurrency < 1:
        raise ValueError("plan_path_concurrency must be positive")
    contract_sha256 = _require_sha256(contract_sha256)
    manifest_path = manifest_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_seal = output_dir / "run_seal.json"
    if existing_seal.exists():
        return verify_application_seal(output_dir)

    manifest = load_model(manifest_path, BlindApplicationManifest)
    window_by_key = {
        canonical_window_key(window): window for window in manifest.windows
    }
    assignment_by_key = {
        assignment.window_key: assignment for assignment in assignments.assignments
    }
    if not assignment_by_key or not set(assignment_by_key).issubset(window_by_key):
        raise RuntimeError("window assignment cohort is not a blind-manifest subset")
    window_by_key = {
        key: window_by_key[key] for key in assignment_by_key
    }
    unknown_runners = sorted(
        {assignment.model_alias for assignment in assignments.assignments}
        - set(runners)
    )
    if unknown_runners:
        raise RuntimeError(
            "missing model runner for assignment: " + ", ".join(unknown_runners)
        )

    journaled = {
        alias: JournalingStructuredLLM(
            runner=runner,
            journal_dir=output_dir / "responses" / alias,
            contract_sha256=contract_sha256,
            model_alias=alias,
        )
        for alias, runner in runners.items()
    }
    completed: set[str] = set()
    for assignment in assignments.assignments:
        checkpoint_root = _checkpoint_root(output_dir, assignment)
        if checkpoint_root.exists():
            _verify_window_checkpoint(
                checkpoint_root=checkpoint_root,
                assignment=assignment,
                assignment_sha256=assignments.assignment_sha256,
                contract_sha256=contract_sha256,
            )
            completed.add(assignment.window_key)

    pending = [
        assignment
        for assignment in assignments.assignments
        if assignment.window_key not in completed
    ]
    pending.sort(
        key=lambda item: (
            -item.estimated_input_bytes,
            -item.unit_count,
            item.window_key,
        )
    )
    queue: asyncio.Queue[WindowAssignment | None] = asyncio.Queue()
    for assignment in pending:
        queue.put_nowait(assignment)
    for _ in range(min(jobs, max(1, len(pending)))):
        queue.put_nowait(None)

    failures: dict[str, BaseException] = {}
    completion_lock = asyncio.Lock()

    async def worker() -> None:
        while True:
            assignment = await queue.get()
            try:
                if assignment is None:
                    return
                window = window_by_key[assignment.window_key]
                try:
                    await _run_one_window(
                        manifest_path=manifest_path,
                        output_dir=output_dir,
                        window=window,
                        assignment=assignment,
                        assignment_sha256=assignments.assignment_sha256,
                        contract_sha256=contract_sha256,
                        runner=journaled[assignment.model_alias],
                        plan_path_concurrency=plan_path_concurrency,
                    )
                except BaseException as exc:
                    failures[assignment.window_key] = exc
                    _record_window_failure(
                        output_dir=output_dir,
                        assignment=assignment,
                        contract_sha256=contract_sha256,
                        error=exc,
                    )
                else:
                    async with completion_lock:
                        completed.add(assignment.window_key)
            finally:
                queue.task_done()

    if pending:
        workers = [
            asyncio.create_task(worker())
            for _ in range(min(jobs, len(pending)))
        ]
        await queue.join()
        await asyncio.gather(*workers)

    if len(completed) != len(assignments.assignments):
        raise IncompleteApplicationRun(
            completed=len(completed),
            total=len(assignments.assignments),
            failed=len(failures),
        )

    reports = _write_combined_reports(
        output_dir=output_dir,
        assignments=assignments,
    )
    profile_label = (
        assignments.models[0].alias
        if len(assignments.models) == 1
        else "mixed:" + ",".join(model.alias for model in assignments.models)
    )
    return _write_application_seal(
        output_dir=output_dir,
        input_manifest_path=manifest_path,
        llm_profile=profile_label,
        reports=reports,
    )


async def _run_one_window(
    *,
    manifest_path: Path,
    output_dir: Path,
    window: Any,
    assignment: WindowAssignment,
    assignment_sha256: str,
    contract_sha256: str,
    runner: StructuredLLM,
    plan_path_concurrency: int,
) -> None:
    final_root = _checkpoint_root(output_dir, assignment)
    if final_root.exists():
        _verify_window_checkpoint(
            checkpoint_root=final_root,
            assignment=assignment,
            assignment_sha256=assignment_sha256,
            contract_sha256=contract_sha256,
        )
        return

    staging_parent = output_dir / ".staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging_root = staging_parent / f"{assignment.window_key}.{uuid.uuid4().hex}"
    staging_root.mkdir()
    try:
        planner = ApplicationStep1Planner(
            runner=runner,
            request_namespace=assignment.window_key,
        )
        materializer = CanonicalLLMMaterializer(
            runner=runner,
            request_namespace=assignment.window_key,
        )
        report = await _run_blind_law(
            law=window.law.lower(),
            windows=[window],
            manifest_path=manifest_path,
            output_dir=staging_root,
            step1_planner=planner,
            materializer=materializer,
            plan_path_concurrency=plan_path_concurrency,
        )
        artifacts = _artifact_hashes(staging_root, excluded={"completion.json"})
        marker = {
            "schema_version": _WINDOW_COMPLETION_SCHEMA,
            "window_key": assignment.window_key,
            "law": assignment.law,
            "from_date": assignment.from_date,
            "to_date": assignment.to_date,
            "model_alias": assignment.model_alias,
            "provider_profile": assignment.provider_profile,
            "assignment_sha256": assignment_sha256,
            "contract_sha256": contract_sha256,
            "report": report.relative_to(staging_root).as_posix(),
            "report_sha256": sha256_file(report),
            "artifact_sha256": artifacts,
        }
        _atomic_write_json(staging_root / "completion.json", marker)
        final_root.parent.mkdir(parents=True, exist_ok=True)
        if final_root.exists():
            raise RuntimeError(f"window checkpoint appeared concurrently: {final_root}")
        staging_root.replace(final_root)
        _fsync_directory(final_root.parent)
    except BaseException:
        if staging_root.exists():
            shutil.rmtree(staging_root)
        raise


def _write_combined_reports(
    *,
    output_dir: Path,
    assignments: WindowAssignmentManifest,
) -> dict[str, Path]:
    by_law: dict[str, list[WindowAssignment]] = defaultdict(list)
    for assignment in assignments.assignments:
        by_law[assignment.law].append(assignment)
    reports: dict[str, Path] = {}
    for law, law_assignments in sorted(by_law.items()):
        windows = []
        source_reports = []
        for assignment in sorted(
            law_assignments,
            key=lambda item: (item.from_date, item.to_date),
        ):
            checkpoint_root = _checkpoint_root(output_dir, assignment)
            marker = _load_json(checkpoint_root / "completion.json")
            report_path = checkpoint_root / marker["report"]
            source = ApplicationRunResult.model_validate_json(
                report_path.read_text(encoding="utf-8")
            )
            if len(source.windows) != 1:
                raise RuntimeError(
                    f"window checkpoint report is not singular: {report_path}"
                )
            prefix = Path("windows") / assignment.window_key
            windows.append(_prefix_trace_artifacts(source.windows[0], prefix=prefix))
            source_reports.append(source)

        summary = ApplicationRunSummary(
            window_count=len(windows),
            executed_window_count=len(windows),
            planned_path_count=sum(
                item.summary.planned_path_count for item in source_reports
            ),
            applied_path_count=sum(
                item.summary.applied_path_count for item in source_reports
            ),
            no_effect_path_count=sum(
                item.summary.no_effect_path_count for item in source_reports
            ),
            not_applicable_path_count=sum(
                item.summary.not_applicable_path_count for item in source_reports
            ),
            skipped_no_diff_path_count=sum(
                item.summary.skipped_no_diff_path_count for item in source_reports
            ),
            partial_applied_path_count=sum(
                item.summary.partial_applied_path_count for item in source_reports
            ),
            failed_path_count=sum(
                item.summary.failed_path_count for item in source_reports
            ),
            exception_path_count=sum(
                item.summary.exception_path_count for item in source_reports
            ),
            usage_cost=TokenCostAggregate(),
        )
        combined = ApplicationRunResult(
            run_id=f"reviewer_application_{law}",
            source_run_dir=".",
            output_dir=".",
            trace_file_path=None,
            llm_usage_file=None,
            summary=summary,
            windows=windows,
        )
        report_path = output_dir / law / "application_provenance_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            combined.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        reports[law] = report_path
    return reports


def _prefix_trace_artifacts(trace: Any, *, prefix: Path) -> Any:
    def prefixed(raw: str | None) -> str | None:
        if raw is None:
            return None
        path = Path(raw)
        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError(f"unsafe checkpoint artifact path: {raw}")
        return (prefix / path).as_posix()

    return trace.model_copy(
        update={
            "predicted_diff_path": prefixed(trace.predicted_diff_path),
            "path_traces": [
                path_trace.model_copy(
                    update={
                        "predicted_diff_path": prefixed(
                            path_trace.predicted_diff_path
                        )
                    }
                )
                for path_trace in trace.path_traces
            ],
        }
    )


def verify_application_seal(output_dir: Path) -> RunSeal:
    output_dir = output_dir.resolve()
    seal_path = output_dir / "run_seal.json"
    if seal_path.is_symlink() or not seal_path.is_file():
        raise FileNotFoundError(seal_path)
    seal = RunSeal.model_validate_json(seal_path.read_text(encoding="utf-8"))
    for relative, expected in seal.artifact_sha256.items():
        path = _safe_child(output_dir, relative)
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"sealed application artifact changed: {relative}")
    for law, relative in seal.application_reports.items():
        path = _safe_child(output_dir, relative)
        if sha256_file(path) != seal.application_report_sha256.get(law):
            raise RuntimeError(f"sealed application report changed: {law}")
    return seal


def _write_application_seal(
    *,
    output_dir: Path,
    input_manifest_path: Path,
    llm_profile: str,
    reports: Mapping[str, Path],
) -> RunSeal:
    artifacts = _artifact_hashes(output_dir, excluded={"run_seal.json"})
    seal = RunSeal(
        information_condition="blind",
        llm_profile=llm_profile,
        input_manifest_sha256=sha256_file(input_manifest_path),
        application_reports={
            law: path.relative_to(output_dir).as_posix()
            for law, path in sorted(reports.items())
        },
        application_report_sha256={
            law: sha256_file(path) for law, path in sorted(reports.items())
        },
        artifact_sha256=artifacts,
    )
    _atomic_write_json(
        output_dir / "run_seal.json",
        seal.model_dump(mode="json"),
    )
    return seal


def _verify_window_checkpoint(
    *,
    checkpoint_root: Path,
    assignment: WindowAssignment,
    assignment_sha256: str,
    contract_sha256: str,
) -> None:
    marker = _load_json(checkpoint_root / "completion.json")
    expected_identity = {
        "schema_version": _WINDOW_COMPLETION_SCHEMA,
        "window_key": assignment.window_key,
        "law": assignment.law,
        "from_date": assignment.from_date,
        "to_date": assignment.to_date,
        "model_alias": assignment.model_alias,
        "provider_profile": assignment.provider_profile,
        "assignment_sha256": assignment_sha256,
        "contract_sha256": contract_sha256,
    }
    if any(marker.get(key) != value for key, value in expected_identity.items()):
        raise RuntimeError(f"window checkpoint contract changed: {checkpoint_root}")
    artifacts = marker.get("artifact_sha256")
    if not isinstance(artifacts, dict):
        raise RuntimeError(
            f"window checkpoint has no artifact inventory: {checkpoint_root}"
        )
    observed = _artifact_hashes(checkpoint_root, excluded={"completion.json"})
    if artifacts != observed:
        raise RuntimeError(f"window checkpoint artifacts changed: {checkpoint_root}")
    report = marker.get("report")
    if not isinstance(report, str):
        raise RuntimeError(f"window checkpoint report is invalid: {checkpoint_root}")
    report_path = _safe_child(checkpoint_root, report)
    if sha256_file(report_path) != marker.get("report_sha256"):
        raise RuntimeError(f"window checkpoint report changed: {checkpoint_root}")


def _record_window_failure(
    *,
    output_dir: Path,
    assignment: WindowAssignment,
    contract_sha256: str,
    error: BaseException,
) -> None:
    payload = {
        "schema_version": _WINDOW_FAILURE_SCHEMA,
        "window_key": assignment.window_key,
        "model_alias": assignment.model_alias,
        "provider_profile": assignment.provider_profile,
        "contract_sha256": contract_sha256,
        "error_type": type(error).__name__,
        "message": str(error)[:4000],
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )[-16000:],
    }
    _atomic_write_json(
        output_dir / "failures" / f"{assignment.window_key}.json",
        payload,
    )


def _checkpoint_root(output_dir: Path, assignment: WindowAssignment) -> Path:
    return output_dir / assignment.law / "windows" / assignment.window_key


def _artifact_hashes(root: Path, *, excluded: set[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"application output contains a symlink: {path}")
        if path.is_file() and path.name not in excluded:
            result[path.relative_to(root).as_posix()] = sha256_file(path)
    return result


def _safe_child(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise RuntimeError(f"unsafe relative artifact path: {relative}")
    path = (root / candidate).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"artifact path escapes run directory: {relative}") from exc
    return path


def _load_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON state file: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON state file must contain an object: {path}")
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


def _require_sha256(value: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError("contract_sha256 must be a lowercase SHA-256 digest")
    return value


__all__ = [
    "IncompleteApplicationRun",
    "run_checkpointed_application",
    "verify_application_seal",
]
