from __future__ import annotations

import asyncio
import fcntl
import json
import os
import shutil
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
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
from mv_law.repro.contract import load_run_contract
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.journal import JournalingStructuredLLM
from mv_law.repro.models import BlindApplicationManifest, RunSeal
from mv_law.repro.routing import (
    WindowAssignment,
    WindowAssignmentManifest,
    canonical_window_key,
    load_assignment_manifest,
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
    input_closure_sha256: str,
    jobs: int,
    plan_path_concurrency: int,
    lock_already_held: bool = False,
    executor: str = "staged_llm",
    dependency_planner: bool = True,
    direct_edit_max_characters: int | None = None,
    given_targets_check: str = "off",
    record_transaction_changes: bool = False,
    plan_runner: Any | None = None,
    run_notes: Callable[[], Mapping[str, Any]] | None = None,
    oracle_targets: Mapping[tuple[str, str, str, str | None, str], list[str]]
    | None = None,
) -> RunSeal:
    """Run under an exclusive output lock and discard uncommitted staging.

    ``oracle_targets`` (reviewed target keys per unit) switches the run to the
    supplied-targets condition; the seal then says so.

    ``plan_runner`` answers the planning requests in place of the model runner
    (plans reused from a sealed donor run). ``run_notes`` is written as
    ``run_notes.json`` right before the seal, which then covers it.
    """

    resolved_output = output_dir.resolve()

    async def execute() -> RunSeal:
        try:
            return await _run_checkpointed_application_locked(
                manifest_path=manifest_path,
                output_dir=resolved_output,
                assignments=assignments,
                runners=runners,
                contract_sha256=contract_sha256,
                input_closure_sha256=input_closure_sha256,
                jobs=jobs,
                plan_path_concurrency=plan_path_concurrency,
                executor=executor,
                dependency_planner=dependency_planner,
                direct_edit_max_characters=direct_edit_max_characters,
                given_targets_check=given_targets_check,
                record_transaction_changes=record_transaction_changes,
                plan_runner=plan_runner,
                run_notes=run_notes,
                oracle_targets=oracle_targets,
            )
        except BaseException as primary_error:
            try:
                _finalize_runner_telemetry(runners, run_status="incomplete")
            except Exception as telemetry_error:
                primary_error.add_note(
                    "provider telemetry finalization also failed: "
                    f"{type(telemetry_error).__name__}"
                )
            raise

    if lock_already_held:
        return await execute()
    with application_run_lock(resolved_output):
        return await execute()


async def _run_checkpointed_application_locked(
    *,
    manifest_path: Path,
    output_dir: Path,
    assignments: WindowAssignmentManifest,
    runners: Mapping[str, StructuredLLM],
    contract_sha256: str,
    input_closure_sha256: str,
    jobs: int,
    plan_path_concurrency: int,
    executor: str = "staged_llm",
    dependency_planner: bool = True,
    direct_edit_max_characters: int | None = None,
    given_targets_check: str = "off",
    record_transaction_changes: bool = False,
    plan_runner: Any | None = None,
    run_notes: Callable[[], Mapping[str, Any]] | None = None,
    oracle_targets: Mapping[tuple[str, str, str, str | None, str], list[str]]
    | None = None,
) -> RunSeal:
    if executor not in {
        "staged_llm",
        "rule_applier",
        "direct_edit",
        "node_direct_edit",
        "node_direct_edit_val_retry",
        "prior_prompt",
        "closed_book",
    }:
        raise ValueError(f"unknown executor: {executor!r}")
    if executor in {
        "direct_edit",
        "node_direct_edit",
        "node_direct_edit_val_retry",
        "prior_prompt",
        "closed_book",
    } and (
        dependency_planner or plan_runner is not None or oracle_targets is not None
    ):
        raise ValueError(
            "the direct-editing baseline runs blind, without the dependency "
            "planner and without donor plans"
        )
    if direct_edit_max_characters is not None and executor not in {
        "direct_edit",
        "closed_book",
    }:
        raise ValueError(
            "direct_edit_max_characters is used with the direct-editing baseline only"
        )
    if given_targets_check not in {"off", "record", "enforce"}:
        raise ValueError(f"unknown given_targets_check: {given_targets_check!r}")
    if given_targets_check != "off" and oracle_targets is None:
        raise ValueError(
            "given_targets_check needs the supplied-targets condition"
        )
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if plan_path_concurrency < 1:
        raise ValueError("plan_path_concurrency must be positive")
    contract_sha256 = _require_sha256(contract_sha256)
    input_closure_sha256 = _require_sha256(input_closure_sha256)
    manifest_path = manifest_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_seal = output_dir / "run_seal.json"
    if existing_seal.exists():
        seal = verify_application_seal(output_dir)
        if seal.run_contract_sha256 != contract_sha256:
            raise RuntimeError("sealed application belongs to a different run contract")
        if seal.input_closure_sha256 != input_closure_sha256:
            raise RuntimeError(
                "sealed application belongs to a different input closure"
            )
        if seal.input_manifest_sha256 != sha256_file(manifest_path):
            raise RuntimeError("sealed application manifest changed")
        return seal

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
    # All assignments are known up front. Each event-loop worker takes its
    # next window synchronously, before yielding to another worker.
    pending_windows = iter(pending)
    failed: set[str] = set()

    async def worker() -> None:
        for assignment in pending_windows:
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
                    executor=executor,
                    dependency_planner=dependency_planner,
                    direct_edit_max_characters=direct_edit_max_characters,
                    given_targets_check=given_targets_check,
                    record_transaction_changes=record_transaction_changes,
                    plan_runner=plan_runner,
                    oracle_targets=oracle_targets,
                )
            except Exception as exc:
                failed.add(assignment.window_key)
                _record_window_failure(
                    output_dir=output_dir,
                    assignment=assignment,
                    contract_sha256=contract_sha256,
                    error=exc,
                )
            else:
                completed.add(assignment.window_key)

    if pending:
        workers = [
            asyncio.create_task(worker())
            for _ in range(min(jobs, len(pending)))
        ]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    if len(completed) != len(assignments.assignments):
        raise IncompleteApplicationRun(
            completed=len(completed),
            total=len(assignments.assignments),
            failed=len(failed),
        )

    _finalize_runner_telemetry(runners, run_status="complete")
    if run_notes is not None:
        _atomic_write_json(output_dir / "run_notes.json", dict(run_notes()))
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
        input_closure_sha256=input_closure_sha256,
        run_contract_sha256=contract_sha256,
        llm_profile=profile_label,
        reports=reports,
        information_condition=(
            "blind" if oracle_targets is None else "oracle_targets"
        ),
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
    executor: str = "staged_llm",
    dependency_planner: bool = True,
    direct_edit_max_characters: int | None = None,
    given_targets_check: str = "off",
    record_transaction_changes: bool = False,
    plan_runner: Any | None = None,
    oracle_targets: Mapping[tuple[str, str, str, str | None, str], list[str]]
    | None = None,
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
        rule_book = None
        direct_book = None
        node_direct_book = None
        prior_book = None
        if executor in {"node_direct_edit", "node_direct_edit_val_retry"}:
            from mv_law.baselines.node_direct_edit import (
                NodeDirectBook,
                NodeDirectMaterializer,
                NodeDirectStep1Planner,
            )

            node_direct_book = NodeDirectBook()
            planner = NodeDirectStep1Planner(book=node_direct_book)
            materializer = NodeDirectMaterializer(
                runner=runner,
                book=node_direct_book,
                request_namespace=assignment.window_key,
                max_validation_revisions=(
                    2 if executor == "node_direct_edit_val_retry" else 0
                ),
            )
        elif executor == "prior_prompt":
            # Direct editing with the published prompts of the closest related work:
            # the same runner, sections, traces and validation; whole sections as
            # LotI XML and free-text replies.
            from mv_law.baselines.direct_edit import DirectBook
            from mv_law.baselines.prior_prompt import (
                PriorPromptMaterializer,
                PriorPromptStep1Planner,
                PriorXmlSource,
            )

            prior_book = DirectBook()
            prior_source = PriorXmlSource()
            planner = PriorPromptStep1Planner(book=prior_book, source=prior_source)
            materializer = PriorPromptMaterializer(
                runner=runner,
                source=prior_source,
                request_namespace=assignment.window_key,
            )
        elif executor in {"direct_edit", "closed_book"}:
            # Same runner, traces and validation; no planning request, one
            # rewrite request per affected section, no reflection. The memory
            # control takes the sections of direct editing and does not show
            # the amendment text.
            from mv_law.baselines.direct_edit import (
                DirectBook,
                DirectMaterializer,
                DirectStep1Planner,
            )

            direct_book = DirectBook()
            planner = DirectStep1Planner(
                book=direct_book,
                max_characters=direct_edit_max_characters,
            )
            materializer_type = DirectMaterializer
            if executor == "closed_book":
                from mv_law.baselines.closed_book import ClosedBookMaterializer

                materializer_type = ClosedBookMaterializer
            materializer = materializer_type(
                runner=runner,
                request_namespace=assignment.window_key,
                max_characters=direct_edit_max_characters,
            )
        elif executor == "rule_applier":
            # Same runner, traces and validation; the two model stages are
            # replaced by rules and ``runner`` is never called.
            from mv_law.baselines.rule_applier import (
                RuleBook,
                RuleMaterializer,
                RuleStep1Planner,
            )

            rule_book = RuleBook()
            planner = RuleStep1Planner(book=rule_book)
            materializer = RuleMaterializer(
                book=rule_book,
                request_namespace=assignment.window_key,
            )
        else:
            planner = ApplicationStep1Planner(
                runner=runner if plan_runner is None else plan_runner,
                request_namespace=assignment.window_key,
                oracle_targets=oracle_targets is not None,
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
            dependency_planner=dependency_planner,
            oracle_targets=oracle_targets,
            given_targets_check=given_targets_check,
            record_transaction_changes=record_transaction_changes,
        )
        if rule_book is not None:
            _atomic_write_json(
                staging_root / "rule_baseline_decisions.json",
                {
                    "schema_version": "mv_law_rule_baseline_decisions_v1",
                    "window_key": assignment.window_key,
                    "units": rule_book.decisions,
                },
            )
        if prior_book is not None:
            from mv_law.baselines.prior_prompt import PRIOR_PROMPT_VERSION

            _atomic_write_json(
                staging_root / "prior_prompt_decisions.json",
                {
                    "schema_version": "mv_law_prior_prompt_decisions_v1",
                    "baseline": PRIOR_PROMPT_VERSION,
                    "window_key": assignment.window_key,
                    "units": prior_book.decisions,
                },
            )
        if node_direct_book is not None:
            from mv_law.baselines.node_direct_edit import NODE_DIRECT_BASELINE_VERSION

            _atomic_write_json(
                staging_root / "node_direct_edit_decisions.json",
                {
                    "schema_version": "mv_law_node_direct_edit_decisions_v1",
                    "baseline": NODE_DIRECT_BASELINE_VERSION,
                    "window_key": assignment.window_key,
                    "units": node_direct_book.decisions,
                },
            )
        if direct_book is not None:
            _atomic_write_json(
                staging_root / "direct_edit_decisions.json",
                {
                    "schema_version": "mv_law_direct_edit_decisions_v1",
                    "window_key": assignment.window_key,
                    "units": direct_book.decisions,
                    # Recorded only when the run sets its own bound, so the
                    # record of a run with the shared bound keeps its bytes.
                    **(
                        {}
                        if direct_edit_max_characters is None
                        else {"max_characters": direct_edit_max_characters}
                    ),
                },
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
    observed_artifacts = _artifact_hashes(output_dir, excluded={"run_seal.json"})
    if observed_artifacts != seal.artifact_sha256:
        raise RuntimeError("sealed application artifact inventory changed")
    assignments = load_assignment_manifest(
        output_dir / "window_assignments.json"
    )
    contract = load_run_contract(output_dir / "run_contract.json")
    if not assignments.models or not assignments.assignments:
        raise RuntimeError("sealed application assignment cohort is empty")
    expected_profile = (
        assignments.models[0].alias
        if len(assignments.models) == 1
        else "mixed:" + ",".join(model.alias for model in assignments.models)
    )
    if seal.llm_profile != expected_profile:
        raise RuntimeError("sealed application model profile changed")
    if set(contract.provider_locks) != {
        model.alias for model in assignments.models
    }:
        raise RuntimeError("sealed application provider lock cohort changed")
    if contract.contract_sha256 != seal.run_contract_sha256:
        raise RuntimeError("sealed application run contract changed")
    if contract.assignment_sha256 != assignments.assignment_sha256:
        raise RuntimeError("sealed application assignment contract changed")
    if contract.application_manifest_sha256 != seal.input_manifest_sha256:
        raise RuntimeError("sealed application input manifest contract changed")
    if contract.blind_input_closure_sha256 != seal.input_closure_sha256:
        raise RuntimeError("sealed application input closure contract changed")
    expected_checkpoint_markers = {
        (
            Path(assignment.law)
            / "windows"
            / assignment.window_key
            / "completion.json"
        ).as_posix()
        for assignment in assignments.assignments
    }
    observed_checkpoint_markers = {
        relative
        for relative in seal.artifact_sha256
        if len(Path(relative).parts) == 4
        and Path(relative).parts[1] == "windows"
        and Path(relative).name == "completion.json"
    }
    if observed_checkpoint_markers != expected_checkpoint_markers:
        raise RuntimeError("sealed application window checkpoint cohort changed")
    for assignment in assignments.assignments:
        _verify_window_checkpoint(
            checkpoint_root=_checkpoint_root(output_dir, assignment),
            assignment=assignment,
            assignment_sha256=assignments.assignment_sha256,
            contract_sha256=contract.contract_sha256,
        )
    expected_reports = {
        law: f"{law}/application_provenance_report.json"
        for law in sorted({item.law for item in assignments.assignments})
    }
    if seal.application_reports != expected_reports:
        raise RuntimeError("sealed application report mapping changed")
    if set(seal.application_report_sha256) != set(expected_reports):
        raise RuntimeError("sealed application report hash mapping changed")
    for relative, expected in seal.artifact_sha256.items():
        path = _safe_child(output_dir, relative)
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"sealed application artifact changed: {relative}")
    for law, relative in seal.application_reports.items():
        path = _safe_child(output_dir, relative)
        expected_hash = seal.artifact_sha256.get(relative)
        if (
            expected_hash is None
            or sha256_file(path) != expected_hash
            or seal.application_report_sha256.get(law) != expected_hash
        ):
            raise RuntimeError(f"sealed application report changed: {law}")
    _verify_combined_reports(
        output_dir=output_dir,
        assignments=assignments,
        reports=expected_reports,
    )
    return seal


def _verify_combined_reports(
    *,
    output_dir: Path,
    assignments: WindowAssignmentManifest,
    reports: Mapping[str, str],
) -> None:
    expected_by_law: dict[str, list[Any]] = defaultdict(list)
    for assignment in assignments.assignments:
        checkpoint_root = _checkpoint_root(output_dir, assignment)
        marker = _load_json(checkpoint_root / "completion.json")
        source = ApplicationRunResult.model_validate_json(
            _safe_child(checkpoint_root, marker["report"]).read_text(
                encoding="utf-8"
            )
        )
        if len(source.windows) != 1:
            raise RuntimeError(
                f"window checkpoint report is not singular: {checkpoint_root}"
            )
        expected_by_law[assignment.law].append(
            _prefix_trace_artifacts(
                source.windows[0],
                prefix=Path("windows") / assignment.window_key,
            )
        )
    for law, relative in reports.items():
        combined = ApplicationRunResult.model_validate_json(
            _safe_child(output_dir, relative).read_text(encoding="utf-8")
        )
        expected = sorted(
            expected_by_law[law],
            key=lambda trace: (
                trace.window.from_date,
                trace.window.to_date,
            ),
        )
        observed = sorted(
            combined.windows,
            key=lambda trace: (
                trace.window.from_date,
                trace.window.to_date,
            ),
        )
        if observed != expected:
            raise RuntimeError(f"combined application report cohort changed: {law}")
        if (
            combined.summary.window_count != len(expected)
            or combined.summary.executed_window_count != len(expected)
        ):
            raise RuntimeError(f"combined application report summary changed: {law}")


def _write_application_seal(
    *,
    output_dir: Path,
    input_manifest_path: Path,
    input_closure_sha256: str,
    run_contract_sha256: str,
    llm_profile: str,
    reports: Mapping[str, Path],
    information_condition: str = "blind",
) -> RunSeal:
    artifacts = _artifact_hashes(output_dir, excluded={"run_seal.json"})
    seal = RunSeal(
        information_condition=information_condition,
        llm_profile=llm_profile,
        input_manifest_sha256=sha256_file(input_manifest_path),
        input_closure_sha256=input_closure_sha256,
        run_contract_sha256=run_contract_sha256,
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


def verify_window_checkpoint(
    *,
    application_dir: Path,
    assignment: WindowAssignment,
    assignment_sha256: str,
    contract_sha256: str,
) -> None:
    """Verify one durable marker and every artifact it commits."""

    _verify_window_checkpoint(
        checkpoint_root=_checkpoint_root(application_dir.resolve(), assignment),
        assignment=assignment,
        assignment_sha256=assignment_sha256,
        contract_sha256=contract_sha256,
    )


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
        "error_detail_policy": "omitted_to_prevent_credential_disclosure",
        "recovery": "rerun the identical command to reuse durable responses",
    }
    _atomic_write_json(
        output_dir / "failures" / f"{assignment.window_key}.json",
        payload,
    )


@contextmanager
def application_run_lock(output_dir: Path) -> Iterator[None]:
    """Hold the single-writer lock for the full application output lifecycle."""

    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir.parent / f".{output_dir.name}.run.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as exc:
            raise RuntimeError(
                f"another process is using this application output: {output_dir}"
            ) from exc
        seal_path = output_dir / "run_seal.json"
        if not (seal_path.exists() or seal_path.is_symlink()):
            _discard_uncommitted_runtime_state(output_dir)
        yield
    finally:
        if locked:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _discard_uncommitted_runtime_state(output_dir: Path) -> None:
    staging = output_dir / ".staging"
    if staging.is_symlink():
        raise RuntimeError(f"application staging path is a symlink: {staging}")
    if staging.exists():
        if not staging.is_dir():
            raise RuntimeError(
                f"application staging path is not a directory: {staging}"
            )
        shutil.rmtree(staging)
    if not output_dir.is_dir():
        return
    for temporary in sorted(output_dir.rglob(".*.tmp")):
        if temporary.is_symlink() or not temporary.is_file():
            raise RuntimeError(
                f"unsafe uncommitted runtime temporary path: {temporary}"
            )
        temporary.unlink()
        _fsync_directory(temporary.parent)


def _finalize_runner_telemetry(
    runners: Mapping[str, StructuredLLM],
    *,
    run_status: str,
) -> None:
    errors: list[Exception] = []
    for _alias, runner in sorted(runners.items()):
        try:
            flush = getattr(runner, "flush_token_usage_summary", None)
            if callable(flush):
                flush(run_status=run_status)
        except Exception as exc:  # noqa: BLE001 - finalize every model writer
            errors.append(exc)
        try:
            close = getattr(runner, "close_telemetry_writer", None)
            if callable(close):
                close()
        except Exception as exc:  # noqa: BLE001 - finalize every model writer
            errors.append(exc)
    if errors:
        raise RuntimeError(
            f"failed to finalize {len(errors)} provider telemetry writer(s)"
        ) from errors[0]


def _checkpoint_root(output_dir: Path, assignment: WindowAssignment) -> Path:
    return output_dir / assignment.law / "windows" / assignment.window_key


def _artifact_hashes(root: Path, *, excluded: set[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"application output contains a symlink: {path}")
        relative = path.relative_to(root).as_posix()
        if path.is_file() and relative not in excluded:
            result[relative] = sha256_file(path)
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
    "application_run_lock",
    "run_checkpointed_application",
    "verify_application_seal",
    "verify_window_checkpoint",
]
