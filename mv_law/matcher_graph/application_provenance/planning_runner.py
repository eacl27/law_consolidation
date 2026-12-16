from __future__ import annotations

import asyncio
import traceback
from pathlib import Path
from typing import Any

from mv_law.consolidated.document import ConsolidatedLawDocument
from mv_law.llm import LLMStructuredResponseError
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationSourceUnit,
    ApplicationWindow,
)
from mv_law.matcher_graph.application_provenance.progress import progress, progress_set_postfix
from mv_law.matcher_graph.application_provenance.runtime import PlannedPath
from mv_law.matcher_graph.application_provenance.source_units import (
    build_target_context,
    group_source_units_by_amendment_law,
    source_unit_key,
)
from mv_law.matcher_graph.application_provenance.trace_io import append_trace, write_source_unit


async def plan_window_paths(
    *,
    step1_planner: Any | None = None,
    base_doc: ConsolidatedLawDocument,
    output_dir: Path,
    trace_file_path: Path,
    window: ApplicationWindow,
    show_progress: bool,
    plan_path_concurrency: int,
) -> dict[tuple[str | None, str], PlannedPath]:
    planned_paths: dict[tuple[str | None, str], PlannedPath] = {}
    groups = group_source_units_by_amendment_law(window.source_units)
    path_semaphore = asyncio.Semaphore(max(1, plan_path_concurrency))
    # Sharing is an explicit opt-in by the concrete class. A subclass can
    # override plan() and start editing the document without knowing this flag.
    shared_doc = None
    if groups and vars(type(step1_planner)).get("reads_snapshot_only") is True:
        shared_doc = base_doc.copy()

    async def plan_one_with_gate(
        *,
        path_index: int,
        source_unit: ApplicationSourceUnit,
    ) -> PlannedPath:
        async with path_semaphore:
            return await plan_one_path(
                step1_planner=step1_planner,
                base_doc=base_doc,
                planning_doc=shared_doc,
                output_dir=output_dir,
                window=window,
                path_index=path_index,
                source_unit=source_unit,
            )

    task_groups: list[
        tuple[
            int,
            tuple[str, str | None, str | None],
            list[tuple[int, ApplicationSourceUnit]],
            list[asyncio.Task[PlannedPath]],
        ]
    ] = []
    all_tasks: list[asyncio.Task[PlannedPath]] = []

    try:
        for group_index, (group_key, group_items) in enumerate(groups, start=1):
            tasks = [
                asyncio.create_task(
                    plan_one_with_gate(
                        path_index=path_index,
                        source_unit=source_unit,
                    )
                )
                for path_index, source_unit in group_items
            ]
            task_groups.append((group_index, group_key, group_items, tasks))
            all_tasks.extend(tasks)

        plan_iter = progress(
            asyncio.as_completed(all_tasks),
            enabled=show_progress,
            desc=f"{window.window_key} plan",
            unit="path",
            total=len(all_tasks),
            leave=False,
        )
        for completed in plan_iter:
            planned_path = await completed
            progress_set_postfix(
                plan_iter,
                unit=planned_path.source_unit.unit_id,
                status="failed" if planned_path.error else "planned",
                ops=_planned_path_op_count(planned_path),
            )
    finally:
        # asyncio.as_completed propagates the first operational failure. Cancel
        # every still-running or semaphore-waiting sibling before returning so
        # a failed window cannot leave background planning work behind.
        pending = [task for task in all_tasks if not task.done()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*all_tasks, return_exceptions=True)

    # Model-response schema failures are PlannedPath outcomes, so reaching this
    # point means every group has finished. Materialize the mapping and trace in
    # the original group/path order rather than completion order.
    for group_index, group_key, group_items, tasks in task_groups:
        append_trace(
            trace_file_path,
            {
                "event": "planning_group_start",
                "window_key": window.window_key,
                "group_index": group_index,
                "group_key": group_key,
                "path_count": len(group_items),
            },
        )
        group_results: list[PlannedPath] = []
        for task in tasks:
            planned_path = task.result()
            group_results.append(planned_path)
            planned_paths[source_unit_key(planned_path.source_unit)] = planned_path
            append_trace(
                trace_file_path,
                {
                    "event": "path_planned",
                    "window_key": window.window_key,
                    "path_index": planned_path.path_index,
                    "document_id": planned_path.source_unit.document_id,
                    "unit_id": planned_path.source_unit.unit_id,
                    "status": "failed" if planned_path.error else "planned",
                    "plan_op_count": _planned_path_op_count(planned_path),
                    "error": planned_path.error,
                },
            )

        append_trace(
            trace_file_path,
            {
                "event": "planning_group_end",
                "window_key": window.window_key,
                "group_index": group_index,
                "group_key": group_key,
                "planned_count": sum(_planned_path_has_plan(item) for item in group_results),
                "failed_count": sum(not _planned_path_has_plan(item) for item in group_results),
            },
        )

    return planned_paths


async def plan_one_path(
    *,
    step1_planner: Any | None = None,
    base_doc: ConsolidatedLawDocument,
    output_dir: Path,
    window: ApplicationWindow,
    path_index: int,
    source_unit: ApplicationSourceUnit,
    planning_doc: ConsolidatedLawDocument | None = None,
) -> PlannedPath:
    write_source_unit(output_dir=output_dir, window=window, source_unit=source_unit)
    if planning_doc is None:
        planning_doc = base_doc.copy()
    target_context = build_target_context(doc=planning_doc, source_unit=source_unit)
    try:
        if step1_planner is None:
            raise ValueError("step1_planner is required for application provenance planning")
        clean_plan = await step1_planner.plan(
            source_unit.rendered_graph_text,
            planning_doc,
            target_context=target_context,
            document_id=source_unit.document_id,
            unit_id=source_unit.unit_id,
            path_index=path_index,
        )
        return PlannedPath(
            path_index=path_index,
            source_unit=source_unit,
            target_context=target_context,
            clean_plan=clean_plan,
        )
    except LLMStructuredResponseError as exc:
        # A response was received but remained schema-invalid after the fixed
        # repair protocol. That is a model outcome; transport/config/runtime
        # failures and unexpected code errors must propagate and fail closed.
        return PlannedPath(
            path_index=path_index,
            source_unit=source_unit,
            target_context=target_context,
            error={
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            },
        )


def _planned_path_has_plan(planned_path: PlannedPath) -> bool:
    return planned_path.clean_plan is not None


def _planned_path_op_count(planned_path: PlannedPath) -> int:
    if planned_path.clean_plan is not None:
        return len(planned_path.clean_plan.ops or [])
    return 0


__all__ = ["plan_window_paths"]
