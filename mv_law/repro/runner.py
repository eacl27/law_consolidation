from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from mv_law.consolidated.document import (
    ConsolidatedLawDocument,
    ConsolidatedLawPaths,
)
from mv_law.llm.trace_metrics import TokenCostAggregate
from mv_law.matcher_graph.application_provenance.canonical_tx_runner import (
    apply_application_window_canonical_tx,
)
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationRunResult,
    ApplicationRunSummary,
    ApplicationWindow,
)
from mv_law.matcher_graph.application_provenance.planning_runner import (
    plan_window_paths,
)
from mv_law.matcher_graph.application_provenance.runtime import PlannedWindow
from mv_law.repro.io import resolve_manifest_path
from mv_law.repro.models import (
    BlindApplicationWindow,
)


async def _run_blind_law(
    *,
    law: str,
    windows: list[BlindApplicationWindow],
    manifest_path: Path,
    output_dir: Path,
    step1_planner: Any,
    materializer: Any,
    plan_path_concurrency: int = 2,
    mutation_semaphore: asyncio.Semaphore | None = None,
    scheduler_event: Callable[[str, str], None] | None = None,
    progress_sink: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    dependency_planner: bool = True,
    oracle_targets: Mapping[tuple[str, str, str, str | None, str], list[str]]
    | None = None,
    given_targets_check: str = "off",
    record_transaction_changes: bool = False,
) -> Path:
    runtime_windows = []
    snapshot_paths: dict[str, Path] = {}
    for source in windows:
        runtime = ApplicationWindow(
            law=source.law,
            from_date=source.from_date,
            to_date=source.to_date,
            diff_path="__withheld_until_scoring__",
            source_units=[
                _with_supplied_targets(
                    unit.to_runtime(manifest_path=manifest_path),
                    window=source,
                    oracle_targets=oracle_targets,
                )
                for unit in source.source_units
            ],
        )
        runtime_windows.append(runtime)
        snapshot_paths[runtime.window_key] = resolve_manifest_path(
            manifest_path,
            source.earlier_snapshot,
        )
    return await _run_law(
        law=law,
        windows=runtime_windows,
        snapshot_paths=snapshot_paths,
        output_dir=output_dir,
        planner_factory=lambda _window: step1_planner,
        materializer_factory=lambda _window: materializer,
        plan_path_concurrency=plan_path_concurrency,
        mutation_semaphore=mutation_semaphore,
        scheduler_event=scheduler_event,
        progress_sink=progress_sink,
        dependency_planner=dependency_planner,
        given_targets_check=given_targets_check,
        record_transaction_changes=record_transaction_changes,
    )


def _with_supplied_targets(unit, *, window, oracle_targets):
    """Attach the reviewed target keys in the supplied-targets condition only."""

    if oracle_targets is None:
        return unit
    key = (
        window.law.lower(),
        window.from_date,
        window.to_date,
        unit.document_id,
        unit.unit_id,
    )
    if key not in oracle_targets:
        raise RuntimeError(f"no reviewed targets for unit {unit.unit_id!r}")
    return unit.model_copy(update={"expected_target_keys": list(oracle_targets[key])})


async def _run_law(
    *,
    law: str,
    windows: list[ApplicationWindow],
    snapshot_paths: dict[str, Path],
    output_dir: Path,
    planner_factory: Any,
    materializer_factory: Any,
    plan_path_concurrency: int = 2,
    mutation_semaphore: asyncio.Semaphore | None = None,
    scheduler_event: Callable[[str, str], None] | None = None,
    progress_sink: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    dependency_planner: bool = True,
    given_targets_check: str = "off",
    record_transaction_changes: bool = False,
) -> Path:
    if plan_path_concurrency < 1:
        raise ValueError("plan_path_concurrency must be >= 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "application_provenance_trace.jsonl"
    outcomes = []
    for index, window in enumerate(windows):
        snapshot_path = snapshot_paths[window.window_key]
        if not snapshot_path.is_file():
            raise FileNotFoundError(snapshot_path)
        base_doc = ConsolidatedLawDocument.from_xml_path(
            snapshot_path,
            paths=ConsolidatedLawPaths(
                law_designation=window.law,
                date_str=window.from_date,
            ),
        )
        planner = planner_factory(window)
        if scheduler_event is not None:
            scheduler_event("planning_started", window.window_key)
        planned_paths = await plan_window_paths(
            step1_planner=planner,
            base_doc=base_doc,
            output_dir=output_dir,
            trace_file_path=trace_path,
            window=window,
            show_progress=False,
            plan_path_concurrency=plan_path_concurrency,
        )
        if scheduler_event is not None:
            scheduler_event("planning_finished", window.window_key)
        planned_window = PlannedWindow(
            index=index,
            window=window,
            base_doc=base_doc,
            planned_paths=planned_paths,
        )
        if scheduler_event is not None:
            scheduler_event("mutation_waiting", window.window_key)
        mutation_acquired = False
        try:
            if mutation_semaphore is not None:
                await mutation_semaphore.acquire()
                mutation_acquired = True
            if scheduler_event is not None:
                scheduler_event("mutation_started", window.window_key)
            outcome = await apply_application_window_canonical_tx(
                planned_window=planned_window,
                output_dir=output_dir,
                trace_file_path=trace_path,
                show_progress=False,
                materializer=materializer_factory(window),
                progress_sink=progress_sink,
                dependency_planner=dependency_planner,
                given_targets_check=given_targets_check,
                record_transaction_changes=record_transaction_changes,
            )
        finally:
            if mutation_acquired and mutation_semaphore is not None:
                mutation_semaphore.release()
            if mutation_acquired and scheduler_event is not None:
                scheduler_event("mutation_finished", window.window_key)
        outcomes.append(outcome)

    outcomes.sort(key=lambda item: item.index)
    portable_windows = [
        _portable_window_trace(item.trace, output_dir=output_dir)
        for item in outcomes
    ]
    result = ApplicationRunResult(
        run_id=f"minimal_application_{law}",
        source_run_dir="reviewer_bundle",
        output_dir=".",
        trace_file_path=trace_path.name,
        llm_usage_file=None,
        summary=ApplicationRunSummary(
            window_count=len(windows),
            executed_window_count=len(windows),
            planned_path_count=sum(
                len(window.source_units)
                for window in windows
            ),
            applied_path_count=sum(
                item.applied_path_count
                for item in outcomes
            ),
            no_effect_path_count=sum(
                item.no_effect_path_count
                for item in outcomes
            ),
            not_applicable_path_count=sum(
                item.not_applicable_path_count
                for item in outcomes
            ),
            skipped_no_diff_path_count=sum(
                item.skipped_no_diff_path_count
                for item in outcomes
            ),
            partial_applied_path_count=sum(
                item.partial_applied_path_count
                for item in outcomes
            ),
            failed_path_count=sum(
                item.failed_path_count
                for item in outcomes
            ),
            exception_path_count=sum(
                item.exception_path_count
                for item in outcomes
            ),
            usage_cost=TokenCostAggregate(),
        ),
        windows=portable_windows,
    )
    report_path = output_dir / "application_provenance_report.json"
    report_path.write_text(
        result.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return report_path


def _portable_window_trace(trace: Any, *, output_dir: Path) -> Any:
    path_traces = [
        path_trace.model_copy(
            update={
                "predicted_diff_path": _portable_artifact_path(
                    path_trace.predicted_diff_path,
                    output_dir=output_dir,
                )
            }
        )
        for path_trace in trace.path_traces
    ]
    return trace.model_copy(
        update={
            "predicted_diff_path": _portable_artifact_path(
                trace.predicted_diff_path,
                output_dir=output_dir,
            ),
            "path_traces": path_traces,
        }
    )


def _portable_artifact_path(
    raw_path: str | None,
    *,
    output_dir: Path,
) -> str | None:
    if raw_path is None:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(output_dir.resolve()).as_posix()
    except ValueError as exc:
        raise RuntimeError(
            f"application artifact escaped output directory: {path}"
        ) from exc


__all__: list[str] = []
