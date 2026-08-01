from __future__ import annotations

from dataclasses import dataclass

from mv_law.application.contracts import CleanStep1Op, CleanStep1Plan
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationPathTrace,
    ApplicationSourceUnit,
)
from mv_law.matcher_graph.application_provenance.runtime import PlannedWindow
from mv_law.matcher_graph.application_provenance.source_units import source_unit_key


@dataclass(frozen=True)
class MergedCleanPlan:
    plan: CleanStep1Plan
    source_key_by_op_id: dict[str, tuple[str | None, str]]
    source_text_by_op_id: dict[str, str]


def merge_clean_plan(
    *,
    planned_window: PlannedWindow,
    group_items: list[tuple[int, ApplicationSourceUnit]],
    path_traces: dict[tuple[str | None, str], ApplicationPathTrace],
) -> MergedCleanPlan:
    ops: list[CleanStep1Op] = []
    source_key_by_op_id: dict[str, tuple[str | None, str]] = {}
    source_text_by_op_id: dict[str, str] = {}
    source_order = 0
    for path_index, source_unit in group_items:
        key = source_unit_key(source_unit)
        planned_path = planned_window.planned_paths.get(key)
        trace = path_traces[key]
        if planned_path is None or planned_path.clean_plan is None:
            if planned_path is not None and _is_step1_output_cap_error(planned_path.error):
                trace.status = "needs_review"
                trace.status_reason = "step1_output_cap"
                trace.error = planned_path.error
            else:
                trace.status = "planning_failed"
                trace.error = {
                    "type": "PlanningFailed",
                    "message": "No native Step1 plan is available for application.",
                }
            continue
        trace.plan_op_count = len(planned_path.clean_plan.ops)
        if planned_path.clean_plan.has_errors:
            trace.status = "plan_failed"
            trace.error = {
                "type": "NativeStep1PlanningIssue",
                "message": "Step1 plan contains errors.",
            }
            continue
        merged_ops_for_path: list[CleanStep1Op] = []
        for index, op in enumerate(planned_path.clean_plan.ops, start=1):
            source_order += 1
            merged_op = op.model_copy(
                update={
                    "op_id": op.op_id or f"{source_unit.unit_id}:op-{index}",
                    "document_id": op.document_id if op.document_id is not None else source_unit.document_id,
                    "unit_id": op.unit_id or source_unit.unit_id,
                    "source_order": source_order,
                    "source_op_indices": op.source_op_indices or [index],
                }
            )
            ops.append(merged_op)
            merged_ops_for_path.append(merged_op)
            source_key_by_op_id[merged_op.op_id] = key
            source_text_by_op_id[merged_op.op_id] = getattr(source_unit, "rendered_graph_text", "") or ""
        trace.plan_ops = [op.model_dump(mode="json") for op in merged_ops_for_path]
    return MergedCleanPlan(
        plan=CleanStep1Plan(ops=ops),
        source_key_by_op_id=source_key_by_op_id,
        source_text_by_op_id=source_text_by_op_id,
    )


def _is_step1_output_cap_error(error: dict[str, object] | None) -> bool:
    if not isinstance(error, dict):
        return False
    message = str(error.get("message") or "").casefold()
    return any(
        marker in message
        for marker in (
            "output-token cap",
            "output-token ceiling",
            "finish_reason=length",
            "finish reason 'length'",
            "max_output_tokens",
        )
    )


__all__ = ["MergedCleanPlan", "merge_clean_plan"]
