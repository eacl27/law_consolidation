from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from mv_law.application.canonical import (
    build_canonical_prepared_diff,
    canonical_document_from_application_document,
    load_canonical_application_scope_config,
)
from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.materializer import (
    GIVEN_TARGETS_CODE,
    CanonicalMaterializationOutcome,
    given_targets_message,
)
from mv_law.application.canonical.models import CanonicalContentKind, CanonicalNode, child_part
from mv_law.application.canonical.mutator import CanonicalMutationResult
from mv_law.application.canonical.planner import plan_canonical_transactions
from mv_law.application.canonical.transactions import (
    CanonicalOpRecord as _CanonicalOpRecord,
    CanonicalTransaction,
    CanonicalTransactionKind,
)
from mv_law.application.contracts import (
    CleanStep1Op,
    InsertAnchor,
    NormalizationAction,
    OperationScope,
    VisibleTargetSegmentType,
)
from mv_law.application.contracts.targets import VisibleTargetPath, VisibleTargetSegment
from mv_law.consolidated.artifacts import PreparedConsolidatedDiff
from mv_law.consolidated.elements import LawElementDifference
from mv_law.llm import LLMStructuredResponseError
from mv_law.matcher_graph.application_provenance.diffs import (
    diff_counts,
    prepared_diff_to_change_map,
)
from mv_law.matcher_graph.application_provenance.metrics import (
    DIRECT_CHANGE_KINDS,
    canonical_vs_consolidated_metric_key,
    direct_metric_keys,
)
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationPathTrace,
    ApplicationSourceUnit,
    ApplicationWindowTrace,
)
from mv_law.matcher_graph.application_provenance.plan_merge import merge_clean_plan
from mv_law.matcher_graph.application_provenance.runtime import PlannedWindow, WindowRunOutcome
from mv_law.matcher_graph.application_provenance.source_units import (
    group_source_units_by_amendment_law,
    source_unit_key,
)
from mv_law.matcher_graph.application_provenance.trace_io import append_trace
from mv_law.matcher_graph.application_provenance.trace_io import safe_name


async def apply_application_window_canonical_tx(
    *,
    planned_window: PlannedWindow,
    output_dir: Path,
    trace_file_path: Path,
    show_progress: bool,
    materializer: Any | None,
    progress_sink: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    dependency_planner: bool = True,
    given_targets_check: str = "off",
    record_transaction_changes: bool = False,
) -> WindowRunOutcome:
    _ = show_progress
    if materializer is None:
        raise ValueError("canonical_tx requires a canonical materializer for non-dry application runs")
    window = planned_window.window
    before = canonical_document_from_application_document(planned_window.base_doc)
    work = before.copy_deep()
    path_traces = {
        source_unit_key(unit): ApplicationPathTrace(
            document_id=unit.document_id,
            unit_id=unit.unit_id,
            status="planned",
            expected_target_keys=unit.expected_target_keys,
            candidate_target_keys=unit.candidate_target_keys,
        )
        for unit in window.source_units
    }
    groups = group_source_units_by_amendment_law(window.source_units)
    all_outcomes: list[CanonicalMaterializationOutcome] = []
    await _emit(
        progress_sink,
        {
            "type": "tx_groups_planned",
            "window_key": window.window_key,
            "group_count": len(groups),
        },
    )
    for group_index, (group_key, group_items) in enumerate(groups, start=1):
        merged = merge_clean_plan(planned_window=planned_window, group_items=group_items, path_traces=path_traces)
        if not merged.plan.ops:
            await _emit(progress_sink, _group_event(window, group_index, group_key, "skipped_no_ops", 0, []))
            continue
        await _emit(
            progress_sink,
            {
                "type": "tx_group_start",
                "window_key": window.window_key,
                "group_index": group_index,
                "group_key": group_key,
                "intent_count": len(merged.plan.ops),
            },
        )
        preferred_keys_by_source = _preferred_keys_by_source(group_items)
        source_units_by_key = {source_unit_key(unit): unit for _path_index, unit in group_items}
        source_key_by_op_id = dict(merged.source_key_by_op_id)
        op_records = _expanded_canonical_op_records(
            ops=merged.plan.ops,
            source_key_by_op_id=source_key_by_op_id,
            preferred_keys_by_source=preferred_keys_by_source,
        )
        op_records = _filter_canonical_scope_op_records(law=window.law, op_records=op_records)
        if not op_records:
            await _emit(progress_sink, _group_event(window, group_index, group_key, "skipped_scope_excluded", len(merged.plan.ops), []))
            continue
        batches = _canonical_transaction_batches(
            document=work,
            op_records=op_records,
            dependency_planner=dependency_planner,
        )
        outcomes = []
        for batch_index, batch in enumerate(batches, start=1):
            batch_outcome_offset = len(outcomes)
            await _emit(
                progress_sink,
                {
                    "type": "tx_batch_start",
                    "window_key": window.window_key,
                    "group_index": group_index,
                    "batch_index": batch_index,
                    "batch_count": len(batches),
                    "operation_count": len(batch.ops),
                    "operation_kind": batch.kind.value,
                    "dependency_ids": [
                        f"{item.before_op_id}->{item.after_op_id}"
                        for item in batch.dependencies
                    ],
                    "target_keys": [batch.write_set.root_key],
                    "status": "running",
                },
            )
            for dependency in batch.dependencies:
                await _emit(
                    progress_sink,
                    {
                        "type": "tx_dependency",
                        "window_key": window.window_key,
                        "group_index": group_index,
                        "batch_index": batch_index,
                        "operation_id": (
                            f"{dependency.before_op_id}->{dependency.after_op_id}"
                        ),
                        "status": "ordered",
                    },
                )
            for operation_index, op in enumerate(batch.ops, start=1):
                await _emit(
                    progress_sink,
                    {
                        "type": "tx_operation",
                        "window_key": window.window_key,
                        "group_index": group_index,
                        "batch_index": batch_index,
                        "operation_index": operation_index,
                        "operation_count": len(batch.ops),
                        "operation_id": op.op_id,
                        "operation_kind": op.action.value,
                        "target_keys": [
                            target.key
                            for target in (*op.affected_targets, *op.result_targets)
                        ],
                        "status": "planned",
                    },
                )
            source_units = [
                source_units_by_key[source_key]
                for source_key in batch.source_keys
                if source_key in source_units_by_key
            ]
            batch_snapshot = work
            # The tree before the transaction, kept only for the given-targets
            # check and the change diagnostic (both off by default).
            before_transaction = (
                work.copy_deep()
                if given_targets_check != "off" or record_transaction_changes
                else None
            )
            # False while an error that is no model outcome propagates.
            batch_finished = False
            # With enforcement every rewrite of the transaction is checked
            # before it is accepted, so that the model can correct it.
            rewrite_check = (
                {"outside_given_targets": _given_targets_guard(source_units)}
                if given_targets_check == "enforce"
                else {}
            )
            try:
                if batch.kind == CanonicalTransactionKind.REMOVE_NODE and len(batch.ops) == 1:
                    outcomes.append(_remove_node_outcome(document=work, batch=batch, batch_index=batch_index))
                    batch_finished = True
                    continue
                if batch.kind == CanonicalTransactionKind.MANUAL_REVIEW:
                    outcomes.extend(_manual_review_outcomes(batch=batch, batch_index=batch_index))
                    batch_finished = True
                    continue
                if batch.kind == CanonicalTransactionKind.EDIT_CHILDREN:
                    outcomes.extend(
                        await _execute_edit_children(
                            document=work,
                            materializer=materializer,
                            batch=batch,
                            batch_index=batch_index,
                            source_units=source_units,
                            request_scope=(
                                f"group-{group_index}:batch-{batch_index}"
                            ),
                            materialize_extra=rewrite_check,
                        )
                    )
                    batch_finished = True
                    continue
                # Child-list edits use their own transactional shadow. Only an
                # external materializer can partly edit this tree before raising.
                batch_snapshot = work.copy_deep()
                batch_outcome = await materializer.materialize(
                    document=work,
                    op=_batch_op(batch),
                    amendment_text=_batch_amendment_text(batch=batch, source_units=source_units),
                    preferred_target_keys=batch.preferred_target_keys,
                    rewrite_root_key_override=batch.rewrite_root_key,
                    task_hint_override=_batch_task_hint(batch=batch),
                    transaction_kind=batch.kind,
                    request_scope=f"group-{group_index}:batch-{batch_index}",
                    **rewrite_check,
                )
                outcomes.extend(_expand_batch_outcome(batch, batch_index=batch_index, outcome=batch_outcome))
                batch_finished = True
            except LLMStructuredResponseError as exc:
                # A final schema-invalid response is an observed model outcome.
                # All transport, context, configuration, OOM, and internal
                # failures propagate so the enclosing window remains unsealed.
                work = batch_snapshot
                outcomes.extend(_exception_outcomes(batch=batch, batch_index=batch_index, exc=exc))
                batch_finished = True
            finally:
                if batch_finished and given_targets_check != "off":
                    outside = _nodes_changed_outside_given_targets(
                        before=before_transaction,
                        after=work,
                        source_units=source_units,
                    )
                    if outside:
                        enforce = given_targets_check == "enforce"
                        append_trace(
                            trace_file_path,
                            {
                                "event": "given_targets_check",
                                "law": window.law,
                                "window_key": window.window_key,
                                "group_index": group_index,
                                "batch_index": batch_index,
                                "action": "rolled_back" if enforce else "recorded",
                                "units": [
                                    {"document_id": unit.document_id, "unit_id": unit.unit_id}
                                    for unit in source_units
                                ],
                                "op_ids": [op.op_id for op in batch.ops],
                                "outside_keys": outside,
                            },
                        )
                        if enforce:
                            work = before_transaction
                            del outcomes[batch_outcome_offset:]
                            outcomes.extend(
                                _outside_given_targets_outcomes(
                                    batch=batch,
                                    batch_index=batch_index,
                                    outside=outside,
                                )
                            )
                if batch_finished and record_transaction_changes:
                    append_trace(
                        trace_file_path,
                        {
                            "event": "transaction_changes",
                            "law": window.law,
                            "window_key": window.window_key,
                            "group_index": group_index,
                            "batch_index": batch_index,
                            "units": [
                                {"document_id": unit.document_id, "unit_id": unit.unit_id}
                                for unit in source_units
                            ],
                            "op_ids": [op.op_id for op in batch.ops],
                            "changed_keys": sorted(
                                _directly_changed_nodes(before_transaction, work)
                            ),
                        },
                    )
                batch_results = [
                    outcome.result
                    for outcome in outcomes[batch_outcome_offset:]
                ]
                await _emit(
                    progress_sink,
                    {
                        "type": "tx_batch_done",
                        "window_key": window.window_key,
                        "group_index": group_index,
                        "batch_index": batch_index,
                        "batch_count": len(batches),
                        "operation_count": len(batch.ops),
                        "operation_kind": batch.kind.value,
                        "status": (
                            "completed"
                            if batch_results
                            else "completed_without_materialization"
                        ),
                        "outcome_status_counts": dict(
                            sorted(
                                Counter(
                                    result.status for result in batch_results
                                ).items()
                            )
                        ),
                    },
                )
        results = [outcome.result for outcome in outcomes]
        _apply_canonical_results_to_path_traces(results, path_traces, source_key_by_op_id)
        all_outcomes.extend(outcomes)
        event = _group_event(window, group_index, group_key, "completed", len(merged.plan.ops), results)
        event["materializations"] = [
            {
                "op_id": outcome.op_id,
                "source_identity": _source_identity_for_outcome(outcome),
                "result_status": outcome.result.status,
                "errors": outcome.result.errors,
                "decision": outcome.decision,
                "reason": outcome.reason,
                "selected_keys": list(outcome.selected_keys),
                "missing_keys": list(outcome.missing_keys),
                "ambiguous_target_keys": list(outcome.ambiguous_target_keys),
                "lifted_targets": list(outcome.lifted_targets),
                "changed_keys": outcome.changed_keys,
                "debug": outcome.debug,
            }
            for outcome in outcomes
        ]
        append_trace(trace_file_path, {"event": "canonical_tx_applied", **event})
        await _emit(
            progress_sink,
            {
                "type": "tx_group_done",
                "event": "canonical_tx_applied",
                **event,
            },
        )

    predicted_diff_raw = before.difference(work)
    # ``work`` starts as a deep copy of the source snapshot, so its date still
    # identifies the source even though its content represents the target.
    # Bind artifact metadata to the selected window only after materialization;
    # this keeps prompts unchanged while making the predicted diff truthful.
    before.date = window.from_date
    work.date = window.to_date
    predicted_prepared_diff = build_canonical_prepared_diff(
        law=window.law,
        previous=before,
        current=work,
        diff_map=predicted_diff_raw,
    )
    predicted_direct_keys = direct_metric_keys(predicted_prepared_diff)
    _finalize_unresolved_path_traces(path_traces, predicted_direct_keys=predicted_direct_keys)
    predicted_diff_path = _write_prediction_artifacts(
        output_dir=output_dir,
        window=window,
        predicted_diff=predicted_prepared_diff,
        path_traces=path_traces,
        outcomes=all_outcomes,
    )
    window_trace = ApplicationWindowTrace(
        window=window,
        path_traces=list(path_traces.values()),
        predicted_diff_path=str(predicted_diff_path),
        predicted_diff={key: change.value for key, change in predicted_diff_raw.items()},
    )
    return WindowRunOutcome(
        index=planned_window.index,
        trace=window_trace,
        applied_path_count=sum(1 for trace in path_traces.values() if trace.status == "applied"),
        no_effect_path_count=sum(1 for trace in path_traces.values() if trace.status == "applied_no_effect"),
        not_applicable_path_count=sum(1 for trace in path_traces.values() if trace.status == "not_applicable"),
        partial_applied_path_count=sum(1 for trace in path_traces.values() if trace.status == "partial_applied"),
        failed_path_count=sum(1 for trace in path_traces.values() if trace.status in {"failed_rolled_back", "plan_failed", "needs_review"}),
        exception_path_count=sum(1 for trace in path_traces.values() if trace.status == "exception_rolled_back"),
    )


def _write_prediction_artifacts(
    *,
    output_dir: Path,
    window,
    predicted_diff: PreparedConsolidatedDiff,
    path_traces: dict[tuple[str | None, str], ApplicationPathTrace],
    outcomes: list[CanonicalMaterializationOutcome],
) -> Path:
    window_key = safe_name(window.window_key)
    window_diff_path = output_dir / "predicted_diffs" / f"{window_key}.prepared_diff.json"
    _write_prepared_diff(window_diff_path, predicted_diff)

    changed_keys_by_source = _changed_keys_by_source(outcomes)
    for source_key, trace in sorted(path_traces.items(), key=lambda item: ((item[0][0] or ""), item[0][1])):
        path_diff = _prepared_diff_subset(
            predicted_diff,
            keys=changed_keys_by_source.get(source_key, set()),
        )
        path_diff_path = (
            output_dir
            / "predicted_path_diffs"
            / window_key
            / f"{_source_key_artifact_name(source_key)}.prepared_diff.json"
        )
        _write_prepared_diff(path_diff_path, path_diff)
        trace.predicted_diff_path = str(path_diff_path)
        trace.path_local_diff = prepared_diff_to_change_map(path_diff)
        trace.path_local_diff_counts = diff_counts(trace.path_local_diff)
    return window_diff_path


def _changed_keys_by_source(
    outcomes: list[CanonicalMaterializationOutcome],
) -> dict[tuple[str | None, str], set[str]]:
    out: dict[tuple[str | None, str], set[str]] = {}
    for outcome in outcomes:
        identity = _source_identity_for_outcome(outcome)
        unit_id = identity.get("unit_id")
        if not isinstance(unit_id, str) or not unit_id:
            continue
        source_key = (
            str(identity["document_id"]) if identity.get("document_id") is not None else None,
            unit_id,
        )
        changed_keys = set(outcome.result.changed_keys or outcome.changed_keys or [])
        if not changed_keys:
            continue
        out.setdefault(source_key, set()).update(str(key) for key in changed_keys)
    return out


def _prepared_diff_subset(
    diff: PreparedConsolidatedDiff,
    *,
    keys: set[str],
) -> PreparedConsolidatedDiff:
    ordered_keys = [key for key in diff.changed_target_keys if key in keys and key in diff.target_evidence]
    return PreparedConsolidatedDiff(
        law=diff.law,
        from_date=diff.from_date,
        to_date=diff.to_date,
        from_structure_path=diff.from_structure_path,
        to_structure_path=diff.to_structure_path,
        changed_target_keys=ordered_keys,
        target_evidence={key: diff.target_evidence[key] for key in ordered_keys},
    )


def _write_prepared_diff(path: Path, diff: PreparedConsolidatedDiff) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(diff.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _source_key_artifact_name(source_key: tuple[str | None, str]) -> str:
    document_id, unit_id = source_key
    return f"{safe_name(document_id or 'doc')}__{safe_name(unit_id)}"


def _preferred_keys_by_source(group_items) -> dict[tuple[str | None, str], list[str]]:
    out: dict[tuple[str | None, str], list[str]] = {}
    for _path_index, source_unit in group_items:
        keys: list[str] = []
        for key in source_unit.expected_target_keys:
            if key not in keys:
                keys.append(key)
        out[source_unit_key(source_unit)] = keys
    return out


def _expanded_canonical_op_records(
    *,
    ops: list[CleanStep1Op],
    source_key_by_op_id: dict[str, tuple[str | None, str]],
    preferred_keys_by_source: dict[tuple[str | None, str], list[str]],
) -> list[_CanonicalOpRecord]:
    records: list[_CanonicalOpRecord] = []
    for op in ops:
        source_key = source_key_by_op_id.get(op.op_id)
        preferred = preferred_keys_by_source.get(source_key, [])
        for split_op, split_preferred in _split_canonical_op(op=op, preferred_target_keys=preferred):
            if split_op.op_id != op.op_id and source_key is not None:
                source_key_by_op_id[split_op.op_id] = source_key
            records.append(
                _CanonicalOpRecord(
                    op=split_op,
                    source_key=source_key,
                    preferred_target_keys=split_preferred,
                )
            )
    return records


def _split_canonical_op(
    *,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
) -> list[tuple[CleanStep1Op, list[str]]]:
    split: list[tuple[CleanStep1Op, list[str]]] = []
    for domain_op, domain_preferred in _split_mixed_toc_body_op(op=op, preferred_target_keys=preferred_target_keys):
        split.extend(_split_multi_result_add_op(op=domain_op, preferred_target_keys=domain_preferred))
    return split


def _split_mixed_toc_body_op(
    *,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
) -> list[tuple[CleanStep1Op, list[str]]]:
    affected_toc, affected_body = _partition_paths(op.affected_targets)
    result_toc, result_body = _partition_paths(op.result_targets)
    preferred_toc = [key for key in preferred_target_keys if _is_toc_key(key)]
    preferred_body = [key for key in preferred_target_keys if not _is_toc_key(key)]
    if not (affected_toc or result_toc or preferred_toc) or not (affected_body or result_body or preferred_body):
        return [(op, preferred_target_keys)]

    out: list[tuple[CleanStep1Op, list[str]]] = []
    if not affected_body and not result_body:
        result_body = [
            path
            for key in preferred_body
            if (path := _visible_body_path_from_canonical_key(key)) is not None
        ]
        affected_body = list(result_body)
    if not affected_toc and not result_toc:
        result_toc = [
            path
            for key in preferred_toc
            if (path := _visible_toc_path_from_canonical_key(key)) is not None
        ]
        affected_toc = list(result_toc)
    toc_op = op.model_copy(
        update={
            "op_id": f"{op.op_id}::toc",
            "scope": OperationScope.TOC,
            "affected_targets": affected_toc,
            "result_targets": result_toc,
            "insert_anchor": op.insert_anchor if op.insert_anchor and _is_toc_path(op.insert_anchor.target) else None,
        }
    )
    body_op = op.model_copy(
        update={
            "op_id": f"{op.op_id}::body",
            "scope": OperationScope.HEADING if op.scope == OperationScope.TOC else op.scope,
            "affected_targets": affected_body,
            "result_targets": result_body,
            "insert_anchor": op.insert_anchor if op.insert_anchor and not _is_toc_path(op.insert_anchor.target) else None,
        }
    )
    out.append((toc_op, preferred_toc))
    out.append((body_op, preferred_body))
    return out


def _split_multi_result_add_op(
    *,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
) -> list[tuple[CleanStep1Op, list[str]]]:
    if op.action != NormalizationAction.ADD or len(op.result_targets) <= 1:
        return [(op, preferred_target_keys)]
    parent_keys = {target.parent.key for target in op.result_targets if target.parent is not None}
    leaf_types = {target.leaf.type for target in op.result_targets}
    if len(parent_keys) != 1 or len(leaf_types) != 1:
        return [(op, preferred_target_keys)]

    out: list[tuple[CleanStep1Op, list[str]]] = []
    previous_target = None
    for index, target in enumerate(op.result_targets, start=1):
        insert_anchor = op.insert_anchor if index == 1 else InsertAnchor(relation="after", target=previous_target)
        split_op = op.model_copy(
            update={
                "op_id": f"{op.op_id}::result-{index}",
                "result_targets": [target],
                "insert_anchor": insert_anchor,
            }
        )
        out.append((split_op, _preferred_keys_for_result_target(preferred_target_keys, target)))
        previous_target = target
    return out


def _partition_paths(paths: list[VisibleTargetPath]) -> tuple[list[VisibleTargetPath], list[VisibleTargetPath]]:
    toc: list[VisibleTargetPath] = []
    body: list[VisibleTargetPath] = []
    for path in paths:
        (toc if _is_toc_path(path) else body).append(path)
    return toc, body


def _is_toc_path(path: VisibleTargetPath) -> bool:
    return path.segments[0].type == VisibleTargetSegmentType.TOC or path.leaf.type in {
        VisibleTargetSegmentType.TOC_ENTRY,
        VisibleTargetSegmentType.TOC_HEADING,
    }


def _is_toc_key(key: str) -> bool:
    return key.startswith("TOC:")


def _visible_body_path_from_canonical_key(key: str) -> VisibleTargetPath | None:
    segments = []
    for raw_segment in key.split("/"):
        node_type, sep, identifier = raw_segment.partition(":")
        if not sep:
            continue
        segment_type = _VISIBLE_BODY_SEGMENT_TYPES.get(node_type)
        if segment_type is None:
            continue
        segments.append(VisibleTargetSegment(type=segment_type, identifier=identifier))
    return VisibleTargetPath(segments=segments) if segments else None


def _visible_toc_path_from_canonical_key(key: str) -> VisibleTargetPath | None:
    if not key.startswith("TOC:"):
        return None
    segments = [VisibleTargetSegment(type=VisibleTargetSegmentType.TOC, identifier="Inhaltsübersicht")]
    for raw_segment in key.split("/")[1:]:
        node_type, sep, identifier = raw_segment.partition(":")
        if not sep:
            continue
        if node_type == "TOCHeading":
            segments.append(VisibleTargetSegment(type=VisibleTargetSegmentType.TOC_HEADING, identifier=identifier))
        elif node_type == "TOCEntry":
            segments.append(VisibleTargetSegment(type=VisibleTargetSegmentType.TOC_ENTRY, identifier=identifier))
    return VisibleTargetPath(segments=segments) if len(segments) > 1 else None


_VISIBLE_BODY_SEGMENT_TYPES = {
    "Paragraph": VisibleTargetSegmentType.PARAGRAPH,
    "Absatz": VisibleTargetSegmentType.ABSATZ,
    "Satz": VisibleTargetSegmentType.SATZ,
    "Nummer": VisibleTargetSegmentType.NUMMER,
    "Buchstabe": VisibleTargetSegmentType.BUCHSTABE,
    "Doppelbuchstabe": VisibleTargetSegmentType.DOPPELBUCHSTABE,
    "Dreifachbuchstabe": VisibleTargetSegmentType.DREIFACHBUCHSTABE,
}


def _preferred_keys_for_result_target(preferred_target_keys: list[str], target: VisibleTargetPath) -> list[str]:
    target_key = target.key
    target_leaf = target_key.rsplit("/", 1)[-1]
    target_leaf_token = target_leaf.split(":", 1)[-1]
    matching = [
        key
        for key in preferred_target_keys
        if key == target_key
        or key.endswith(f"/{target_key}")
        or key.rsplit("/", 1)[-1] == target_leaf
        or key.rsplit("/", 1)[-1].split(":", 1)[-1] == target_leaf_token
    ]
    return matching or preferred_target_keys


def _canonical_transaction_batches(
    *,
    document,
    op_records: list[_CanonicalOpRecord],
    dependency_planner: bool = True,
) -> list[CanonicalTransaction]:
    return plan_canonical_transactions(
        document=document,
        op_records=op_records,
        group_dependent=dependency_planner,
    )


def _filter_canonical_scope_op_records(
    *,
    law: str,
    op_records: list[_CanonicalOpRecord],
) -> list[_CanonicalOpRecord]:
    scope = load_canonical_application_scope_config()
    if scope.include_toc_for_law(law):
        return op_records
    return [record for record in op_records if not _is_toc_op(record.op)]


def _is_toc_op(op: CleanStep1Op) -> bool:
    return (
        op.scope == OperationScope.TOC
        or any(_is_toc_path(path) for path in [*op.affected_targets, *op.result_targets])
        or (op.insert_anchor is not None and _is_toc_path(op.insert_anchor.target))
    )


async def _execute_edit_children(
    *,
    document,
    materializer: Any,
    batch: CanonicalTransaction,
    batch_index: int,
    source_units: list[ApplicationSourceUnit],
    request_scope: str | None = None,
    materialize_extra: dict[str, Any] | None = None,
) -> list[CanonicalMaterializationOutcome]:
    """Execute child-list subtasks on a shadow and commit them atomically."""

    shadow = document.copy_deep()
    outcomes = await _execute_edit_children_in_place(
        document=shadow,
        materializer=materializer,
        batch=batch,
        batch_index=batch_index,
        source_units=source_units,
        request_scope=request_scope,
        materialize_extra=materialize_extra,
    )
    successful_statuses = {
        "applied_verified",
        "applied_with_reflect_warnings",
        "applied_no_effect",
    }
    if (
        len({outcome.op_id for outcome in outcomes}) == len({op.op_id for op in batch.ops})
        and all(outcome.result.status in successful_statuses for outcome in outcomes)
    ):
        document.nodes = shadow.nodes
        return [
            _with_atomic_shadow_debug(outcome, committed=True)
            for outcome in outcomes
        ]
    return _atomic_edit_children_rollback_outcomes(
        outcomes=outcomes,
        batch=batch,
        batch_index=batch_index,
    )


async def _execute_edit_children_in_place(
    *,
    document,
    materializer: Any,
    batch: CanonicalTransaction,
    batch_index: int,
    source_units: list[ApplicationSourceUnit],
    request_scope: str | None = None,
    materialize_extra: dict[str, Any] | None = None,
) -> list[CanonicalMaterializationOutcome]:
    outcomes: list[CanonicalMaterializationOutcome] = []
    before_order = _child_order(document, batch.write_set.root_key)
    direct_delete_targets = _direct_child_delete_targets(document=document, batch=batch)
    rename_ops = [op for op in batch.ops if op.action == NormalizationAction.RENAME and _rename_changes_structural_key(op)]
    cascade = _build_child_cascade_plan(document=document, batch=batch, rename_ops=rename_ops)
    if cascade.errors:
        return _with_edit_children_summary(
            _cascade_review_outcomes(batch=batch, batch_index=batch_index, errors=cascade.errors, cascade=cascade),
            parent_key=batch.write_set.root_key,
            before_order=before_order,
            after_order=_child_order(document, batch.write_set.root_key),
        )
    deleted_pre_rename_targets: set[str] = set()
    for op in cascade.pre_rename_delete_ops:
        child_tx = _edit_children_single_op_transaction(document=document, batch=batch, op=op)
        target_key = direct_delete_targets.get(op.op_id) or child_tx.rewrite_root_key
        if target_key in deleted_pre_rename_targets:
            outcomes.append(_deduplicated_remove_node_outcome(batch=child_tx, batch_index=batch_index, target_key=target_key))
            continue
        outcome = _remove_node_outcome(document=document, batch=child_tx, batch_index=batch_index)
        outcomes.append(outcome)
        if outcome.result.status == "applied_verified" and target_key:
            deleted_pre_rename_targets.add(target_key)
    if any(outcome.result.status != "applied_verified" for outcome in outcomes):
        return _with_edit_children_summary(
            outcomes,
            parent_key=batch.write_set.root_key,
            before_order=before_order,
            after_order=_child_order(document, batch.write_set.root_key),
        )
    if rename_ops:
        rename_batch = CanonicalTransaction(
            transaction_id=batch.transaction_id,
            ops=tuple(rename_ops),
            source_keys=batch.source_keys,
            preferred_target_keys=batch.preferred_target_keys,
            rewrite_root_key=batch.rewrite_root_key,
            kind=CanonicalTransactionKind.EDIT_CHILDREN,
            write_set=batch.write_set,
            dependencies=batch.dependencies,
            lift_reason=batch.lift_reason,
            debug={**batch.debug, "structural_cascade": True, "cascade_mapping": cascade.debug},
        )
        rename_outcomes = _rename_children_outcomes(document=document, batch=rename_batch, batch_index=batch_index)
        outcomes.extend(rename_outcomes)
        if any(outcome.result.status != "applied_verified" for outcome in rename_outcomes):
            return _with_edit_children_summary(
                outcomes,
                parent_key=batch.write_set.root_key,
                before_order=before_order,
                after_order=_child_order(document, batch.write_set.root_key),
            )
    materialization_index = 0
    for op in batch.ops:
        if op in rename_ops or op in cascade.pre_rename_delete_ops:
            continue
        effective_op, rebase_debug, rebase_errors = _rebase_op_for_child_cascade(op=op, cascade=cascade)
        if rebase_errors:
            outcomes.append(
                _cascade_rebase_review_outcome(
                    op=op,
                    batch=batch,
                    batch_index=batch_index,
                    errors=rebase_errors,
                    cascade=cascade,
                )
            )
            return _with_edit_children_summary(
                outcomes,
                parent_key=batch.write_set.root_key,
                before_order=before_order,
                after_order=_child_order(document, batch.write_set.root_key),
            )
        child_tx = _edit_children_single_op_transaction(document=document, batch=batch, op=effective_op)
        if effective_op.action == NormalizationAction.DELETE:
            target_key = direct_delete_targets.get(effective_op.op_id) or child_tx.rewrite_root_key
            if target_key in deleted_pre_rename_targets:
                outcomes.append(_deduplicated_remove_node_outcome(batch=child_tx, batch_index=batch_index, target_key=target_key))
                continue
            outcomes.append(_remove_node_outcome(document=document, batch=child_tx, batch_index=batch_index))
            if outcomes[-1].result.status == "applied_verified" and target_key:
                deleted_pre_rename_targets.add(target_key)
            if outcomes[-1].result.status != "applied_verified":
                return _with_edit_children_summary(
                    outcomes,
                    parent_key=batch.write_set.root_key,
                    before_order=before_order,
                    after_order=_child_order(document, batch.write_set.root_key),
                )
            continue
        current_order = _child_order(document, batch.write_set.root_key)
        materialization_index += 1
        outcome = await materializer.materialize(
            document=document,
            op=effective_op,
            amendment_text=_batch_amendment_text(batch=batch, source_units=source_units),
            preferred_target_keys=batch.preferred_target_keys,
            rewrite_root_key_override=child_tx.rewrite_root_key,
            task_hint_override=_edit_children_task_hint(
                batch=batch,
                op=effective_op,
                before_order=before_order,
                current_order=current_order,
                cascade=cascade,
                rebase_debug=rebase_debug,
            ),
            transaction_kind=child_tx.kind,
            request_scope=(
                None
                if request_scope is None
                else f"{request_scope}:materialization-{materialization_index}"
            ),
            **(materialize_extra or {}),
        )
        outcomes.append(_with_planner_debug(outcome, batch=child_tx, batch_index=batch_index))
        if outcomes[-1].result.status not in {
            "applied_verified",
            "applied_with_reflect_warnings",
            "applied_no_effect",
        }:
            return _with_edit_children_summary(
                outcomes,
                parent_key=batch.write_set.root_key,
                before_order=before_order,
                after_order=_child_order(document, batch.write_set.root_key),
            )
    return _with_edit_children_summary(
        outcomes,
        parent_key=batch.write_set.root_key,
        before_order=before_order,
        after_order=_child_order(document, batch.write_set.root_key),
    )


@dataclass(frozen=True)
class _ChildCascadePlan:
    rename_ops: tuple[CleanStep1Op, ...]
    pre_rename_delete_ops: tuple[CleanStep1Op, ...]
    old_to_new: dict[str, str]
    deleted_keys: tuple[str, ...]
    created_keys: tuple[str, ...]
    errors: tuple[dict[str, object], ...]
    debug: dict[str, object]


def _build_child_cascade_plan(
    *,
    document,
    batch: CanonicalTransaction,
    rename_ops: list[CleanStep1Op],
) -> _ChildCascadePlan:
    if not rename_ops:
        return _ChildCascadePlan(
            rename_ops=(),
            pre_rename_delete_ops=(),
            old_to_new={},
            deleted_keys=(),
            created_keys=(),
            errors=(),
            debug={},
        )
    index = CanonicalIndex(document)
    errors: list[dict[str, object]] = []
    mappings: list[tuple[CleanStep1Op, str, str]] = []
    for op in rename_ops:
        source_key = _first_path_key(op.affected_targets)
        result_key = _first_path_key(op.result_targets)
        if not source_key or not result_key:
            errors.append(
                {
                    "code": "rename_target_missing",
                    "message": f"Rename op {op.op_id} requires affected and result targets.",
                    "op_id": op.op_id,
                }
            )
            continue
        resolved = index.resolve_key(source_key)
        if resolved.canonical_key is None:
            errors.append(
                {
                    "code": "rename_source_unresolved",
                    "message": f"Could not resolve canonical rename source {source_key!r}.",
                    "op_id": op.op_id,
                }
            )
            continue
        qualified_result_key = _qualified_rename_result_key(
            document=document,
            old_key=resolved.canonical_key,
            result_key=result_key,
        )
        if qualified_result_key is None:
            errors.append(
                {
                    "code": "rename_result_unqualified",
                    "message": f"Could not qualify canonical rename result {result_key!r}.",
                    "op_id": op.op_id,
                }
            )
            continue
        mappings.append((op, resolved.canonical_key, qualified_result_key))

    unique_mappings_by_edge: dict[tuple[str, str], list[CleanStep1Op]] = {}
    for op, old_key, new_key in mappings:
        unique_mappings_by_edge.setdefault((old_key, new_key), []).append(op)
    unique_mappings = [(ops[0], old, new) for (old, new), ops in unique_mappings_by_edge.items()]
    old_to_new: dict[str, str] = {}
    new_to_old: dict[str, str] = {}
    for op, old_key, new_key in unique_mappings:
        if old_key in old_to_new and old_to_new[old_key] != new_key:
            errors.append(
                {
                    "code": "rename_duplicate_source",
                    "message": "Multiple distinct rename operations target the same source key.",
                    "op_id": op.op_id,
                }
            )
        if new_key in new_to_old and new_to_old[new_key] != old_key:
            errors.append(
                {
                    "code": "rename_duplicate_result",
                    "message": "Multiple distinct rename operations produce the same result key.",
                    "op_id": op.op_id,
                }
            )
        old_to_new[old_key] = new_key
        new_to_old[new_key] = old_key

    parent_key = batch.write_set.root_key or None
    rename_sources = set(old_to_new)
    delete_targets_by_op: dict[str, str] = {}
    pre_rename_delete_ops: list[CleanStep1Op] = []
    for op in batch.ops:
        if op.action != NormalizationAction.DELETE:
            continue
        target_key = _resolved_key(document=document, key=_first_path_key(op.affected_targets))
        if not target_key or document.parent_key(target_key) != parent_key:
            continue
        delete_targets_by_op[op.op_id] = target_key
        if target_key in rename_sources:
            errors.append(
                {
                    "code": "rename_delete_source_conflict",
                    "message": f"Cannot both delete and structurally rename canonical target {target_key!r}.",
                    "op_id": op.op_id,
                }
            )
            continue
        pre_rename_delete_ops.append(op)

    deleted_keys = set(delete_targets_by_op.values())
    created_keys = _direct_child_create_targets(batch=batch)
    existing_keys = set(document.key_index())
    for op, old_key, new_key in unique_mappings:
        old_type = old_key.rsplit("/", 1)[-1].split(":", 1)[0]
        new_type = new_key.rsplit("/", 1)[-1].split(":", 1)[0]
        if old_type != new_type:
            errors.append(
                {
                    "code": "rename_type_mismatch",
                    "message": f"Cannot rename {old_type} to {new_type}.",
                    "op_id": op.op_id,
                }
            )
        if document.parent_key(old_key) != parent_key or _parent_key(new_key) != parent_key:
            errors.append(
                {
                    "code": "rename_parent_mismatch",
                    "message": "Structural rename operations must stay within one direct child list.",
                    "op_id": op.op_id,
                }
            )
        if new_key in existing_keys and new_key not in rename_sources and new_key not in deleted_keys:
            errors.append(
                {
                    "code": "rename_target_collision",
                    "message": f"Rename result {new_key!r} already exists outside the rename/delete cascade.",
                    "op_id": op.op_id,
                }
            )

    return _ChildCascadePlan(
        rename_ops=tuple(rename_ops),
        pre_rename_delete_ops=tuple(pre_rename_delete_ops),
        old_to_new=old_to_new,
        deleted_keys=tuple(sorted(deleted_keys)),
        created_keys=tuple(sorted(created_keys)),
        errors=tuple(errors),
        debug=_child_cascade_debug(
            old_to_new=old_to_new,
            deleted_keys=deleted_keys,
            created_keys=created_keys,
            duplicate_edges=unique_mappings_by_edge,
        ),
    )


def _direct_child_delete_targets(*, document, batch: CanonicalTransaction) -> dict[str, str]:
    parent_key = batch.write_set.root_key or None
    out: dict[str, str] = {}
    for op in batch.ops:
        if op.action != NormalizationAction.DELETE:
            continue
        target_key = _resolved_key(document=document, key=_first_path_key(op.affected_targets))
        if target_key and document.parent_key(target_key) == parent_key:
            out[op.op_id] = target_key
    return out


def _direct_child_create_targets(*, batch: CanonicalTransaction) -> set[str]:
    parent_key = batch.write_set.root_key or None
    if not parent_key:
        return set()
    out: set[str] = set()
    for op in batch.ops:
        if op.action != NormalizationAction.ADD:
            continue
        for path in op.result_targets:
            out.add(f"{parent_key}/{path.key.rsplit('/', 1)[-1]}")
    return out


def _child_cascade_debug(
    *,
    old_to_new: dict[str, str],
    deleted_keys: set[str],
    created_keys: set[str],
    duplicate_edges: dict[tuple[str, str], list[CleanStep1Op]],
) -> dict[str, object]:
    return {
        "renames": [
            {
                "old_key": old_key,
                "new_key": new_key,
                "old_label": _leaf_label(old_key),
                "new_label": _leaf_label(new_key),
                "duplicate_op_ids": [op.op_id for op in duplicate_edges.get((old_key, new_key), [])],
            }
            for old_key, new_key in old_to_new.items()
        ],
        "deleted_keys_before_rename": [
            {"key": key, "label": _leaf_label(key)}
            for key in sorted(deleted_keys)
        ],
        "created_keys": [
            {"key": key, "label": _leaf_label(key)}
            for key in sorted(created_keys)
        ],
    }


def _leaf_label(key: str) -> str:
    segment = key.rsplit("/", 1)[-1]
    node_type, _sep, identifier = segment.partition(":")
    label_by_type = {
        "Paragraph": "§",
        "Absatz": "Absatz",
        "Nummer": "Nummer",
        "Buchstabe": "Buchstabe",
        "Doppelbuchstabe": "Doppelbuchstabe",
        "Dreifachbuchstabe": "Dreifachbuchstabe",
        "TOCEntry": "TOC-Angabe",
        "TOCHeading": "TOC-Überschrift",
    }
    label = label_by_type.get(node_type, node_type)
    return f"{label} {identifier}".strip()


def _rebase_op_for_child_cascade(
    *,
    op: CleanStep1Op,
    cascade: _ChildCascadePlan,
) -> tuple[CleanStep1Op, dict[str, object], list[dict[str, object]]]:
    if not cascade.old_to_new and not cascade.deleted_keys:
        return op, {}, []
    errors: list[dict[str, object]] = []
    rebased_paths: list[dict[str, object]] = []

    def rebase_path(path: VisibleTargetPath, *, role: str) -> VisibleTargetPath:
        rebased, match = _rebase_visible_path_for_cascade(path=path, old_to_new=cascade.old_to_new)
        if match is not None:
            rebased_paths.append({"role": role, **match, "from_path": path.key, "to_path": rebased.key})
            return rebased
        deleted_key = _matching_deleted_cascade_key(path.key, cascade.deleted_keys)
        created_key = _matching_deleted_cascade_key(path.key, cascade.created_keys)
        renamed_into_key = _matching_deleted_cascade_key(path.key, tuple(cascade.old_to_new.values()))
        if deleted_key is not None and (created_key is not None or renamed_into_key is not None):
            return path
        if deleted_key is not None:
            errors.append(
                {
                    "code": "cascade_target_deleted",
                    "message": f"Operation {op.op_id} still targets deleted cascade child {deleted_key!r}.",
                    "op_id": op.op_id,
                    "target": path.key,
                }
            )
        return path

    if op.action == NormalizationAction.ADD:
        affected_targets = list(op.affected_targets)
        result_targets = list(op.result_targets)
    else:
        affected_targets = [rebase_path(path, role="affected") for path in op.affected_targets]
        result_targets = [rebase_path(path, role="result") for path in op.result_targets]
    insert_anchor = op.insert_anchor
    if insert_anchor is not None:
        insert_anchor = insert_anchor.model_copy(update={"target": rebase_path(insert_anchor.target, role="anchor")})

    debug = {
        "rebased": bool(rebased_paths),
        "rebased_paths": rebased_paths,
        "cascade_mapping": cascade.debug,
    }
    if errors:
        return op, debug, errors
    if not rebased_paths:
        return op, debug, []
    return (
        op.model_copy(
            update={
                "affected_targets": affected_targets,
                "result_targets": result_targets,
                "insert_anchor": insert_anchor,
            }
        ),
        debug,
        [],
    )


def _rebase_visible_path_for_cascade(
    *,
    path: VisibleTargetPath,
    old_to_new: dict[str, str],
) -> tuple[VisibleTargetPath, dict[str, object] | None]:
    path_parts = path.key.split("/")
    best: tuple[int, str, str] | None = None
    for old_key, new_key in old_to_new.items():
        match_length = _cascade_prefix_match_length(path_parts=path_parts, old_key=old_key)
        if match_length is None:
            continue
        if best is None or match_length > best[0]:
            best = (match_length, old_key, new_key)
    if best is None:
        return path, None
    match_length, old_key, new_key = best
    new_prefix_parts = new_key.split("/")[-match_length:]
    new_prefix_segments: list[VisibleTargetSegment] = []
    for index, part in enumerate(new_prefix_parts):
        segment = _visible_segment_from_key_part(part, fallback=path.segments[index])
        if segment is None:
            return path, None
        new_prefix_segments.append(segment)
    rebased = VisibleTargetPath(segments=[*new_prefix_segments, *path.segments[match_length:]])
    return (
        rebased,
        {
            "old_key": old_key,
            "new_key": new_key,
            "old_label": _leaf_label(old_key),
            "new_label": _leaf_label(new_key),
            "matched_prefix_length": match_length,
        },
    )


def _cascade_prefix_match_length(*, path_parts: list[str], old_key: str) -> int | None:
    old_parts = old_key.split("/")
    max_length = min(len(path_parts), len(old_parts))
    for length in range(max_length, 0, -1):
        old_suffix = [_base_segment(part) for part in old_parts[-length:]]
        path_prefix = [_base_segment(part) for part in path_parts[:length]]
        if old_suffix == path_prefix:
            return length
    return None


def _visible_segment_from_key_part(part: str, *, fallback: VisibleTargetSegment) -> VisibleTargetSegment | None:
    node_type, sep, identifier = part.partition(":")
    if not sep:
        return None
    try:
        segment_type = VisibleTargetSegmentType(node_type)
    except ValueError:
        return None
    return fallback.model_copy(update={"type": segment_type, "identifier": identifier})


def _matching_deleted_cascade_key(path_key: str, deleted_keys: tuple[str, ...]) -> str | None:
    path_parts = path_key.split("/")
    for deleted_key in deleted_keys:
        match_length = _cascade_prefix_match_length(path_parts=path_parts, old_key=deleted_key)
        if match_length is not None:
            return deleted_key
    return None


def _resolved_key(*, document, key: str | None) -> str | None:
    if not key:
        return None
    return CanonicalIndex(document).resolve_key(key).canonical_key


def _edit_children_single_op_transaction(*, document, batch: CanonicalTransaction, op: CleanStep1Op) -> CanonicalTransaction:
    kind = _single_child_transaction_kind(op)
    return CanonicalTransaction(
        transaction_id=batch.transaction_id,
        ops=(op,),
        source_keys=batch.source_keys,
        preferred_target_keys=batch.preferred_target_keys,
        rewrite_root_key=_child_rewrite_root_key(document=document, op=op),
        kind=kind,
        write_set=batch.write_set,
        dependencies=batch.dependencies,
        lift_reason=batch.lift_reason,
        debug={
            **batch.debug,
            "edit_children_parent_key": batch.write_set.root_key,
            "edit_children_child_type": batch.write_set.child_type,
        },
    )


def _single_child_transaction_kind(op: CleanStep1Op) -> CanonicalTransactionKind:
    if _op_has_satz_target(op):
        return CanonicalTransactionKind.REPLACE_NODE
    if op.action == NormalizationAction.ADD:
        return CanonicalTransactionKind.CREATE_CHILD
    if op.action == NormalizationAction.DELETE:
        return CanonicalTransactionKind.REMOVE_NODE
    if op.action == NormalizationAction.RECAST:
        return CanonicalTransactionKind.REPLACE_SUBTREE
    return CanonicalTransactionKind.REPLACE_NODE


def _child_rewrite_root_key(*, document, op: CleanStep1Op) -> str | None:
    if op.action == NormalizationAction.ADD and not _op_has_satz_target(op):
        return None
    key = _first_path_key(op.affected_targets) or _first_path_key(op.result_targets)
    if not key:
        return None
    resolved = CanonicalIndex(document).resolve_key(key)
    return resolved.canonical_key or resolved.parent_key or key


def _edit_children_task_hint(
    *,
    batch: CanonicalTransaction,
    op: CleanStep1Op,
    before_order: list[str],
    current_order: list[str],
    cascade: _ChildCascadePlan | None = None,
    rebase_debug: dict[str, object] | None = None,
) -> str:
    lines = [
        "Diese Aufgabe gehört zu mehreren Änderungen an derselben direkten Kindliste.",
        "Bearbeite nur das direkt betroffene Kind-Element; unveränderte Geschwister bleiben außerhalb deiner Antwort erhalten.",
        f"Art des Kind-Elements: {batch.write_set.child_type or '(unbekannt)'}",
        f"Reihenfolge der Kinder vor Beginn: {', '.join(before_order) if before_order else '(leer)'}",
        f"Aktuelle Reihenfolge der Kinder: {', '.join(current_order) if current_order else '(leer)'}",
    ]
    if cascade is not None and cascade.old_to_new:
        lines.append("Vor dieser Einzelaufgabe wurde folgende Umnummerierung in derselben Kindliste deterministisch angewendet:")
        for old_key, new_key in cascade.old_to_new.items():
            lines.append(f"- bisher {_leaf_label(old_key)} -> jetzt {_leaf_label(new_key)}")
        if cascade.deleted_keys:
            deleted = ", ".join(_leaf_label(key) for key in cascade.deleted_keys)
            lines.append(f"Vor der Umnummerierung gelöscht: {deleted}.")
    if rebase_debug and rebase_debug.get("rebased_paths"):
        lines.append("Die Zielangabe dieser Einzelaufgabe wurde auf die finale Nummerierung umgebogen:")
        for item in rebase_debug.get("rebased_paths") or []:
            if not isinstance(item, dict):
                continue
            lines.append(
                f"- {item.get('role')}: bisher {item.get('old_label')} -> jetzt {item.get('new_label')}"
            )
        if _op_has_satz_target(op):
            lines.append(
                "Wenn die Änderung einen Satz nennt, gibt es im kanonischen XML keinen eigenen Satz-Knoten; "
                "ändere den genannten Satz innerhalb dieses finalen Kind-Elements."
            )
    if op.rationale:
        lines.append(f"Begründung: {op.rationale}")
    for path in op.affected_targets:
        lines.append(f"Betroffenes Ziel: {path.render()}")
    for path in op.result_targets:
        lines.append(f"Ergebnisziel: {path.render()}")
    return "\n".join(lines)


def _child_order(document, parent_key: str | None) -> list[str]:
    if not parent_key:
        return []
    parent = document.find(parent_key)
    if parent is None:
        return []
    return [child.key for child in parent.children]


def _with_edit_children_summary(
    outcomes: list[CanonicalMaterializationOutcome],
    *,
    parent_key: str,
    before_order: list[str],
    after_order: list[str],
) -> list[CanonicalMaterializationOutcome]:
    inserted = [key for key in after_order if key not in before_order]
    deleted = [key for key in before_order if key not in after_order]
    out: list[CanonicalMaterializationOutcome] = []
    for outcome in outcomes:
        debug = dict(outcome.debug)
        edit_children_debug = dict(debug.get("edit_children", {})) if isinstance(debug.get("edit_children"), dict) else {}
        edit_children_debug.update(
            {
                "parent_key": parent_key,
                "before_order": before_order,
                "after_order": after_order,
                "inserted_keys": inserted,
                "deleted_keys": deleted,
                "preserved_sibling_count": len([key for key in before_order if key in after_order]),
            }
        )
        debug["edit_children"] = edit_children_debug
        out.append(
            CanonicalMaterializationOutcome(
                op_id=outcome.op_id,
                result=outcome.result,
                selected_keys=outcome.selected_keys,
                missing_keys=outcome.missing_keys,
                ambiguous_target_keys=outcome.ambiguous_target_keys,
                lifted_targets=outcome.lifted_targets,
                decision=outcome.decision,
                reason=outcome.reason,
                changed_keys=list(outcome.changed_keys),
                debug=debug,
            )
        )
    return out


def _with_atomic_shadow_debug(
    outcome: CanonicalMaterializationOutcome,
    *,
    committed: bool,
) -> CanonicalMaterializationOutcome:
    debug = dict(outcome.debug)
    debug["atomic_shadow"] = {
        "committed": committed,
        "partial_apply_allowed": False,
    }
    return CanonicalMaterializationOutcome(
        op_id=outcome.op_id,
        result=outcome.result,
        selected_keys=outcome.selected_keys,
        missing_keys=outcome.missing_keys,
        ambiguous_target_keys=outcome.ambiguous_target_keys,
        lifted_targets=outcome.lifted_targets,
        decision=outcome.decision,
        reason=outcome.reason,
        changed_keys=list(outcome.changed_keys),
        debug=debug,
    )


def _atomic_edit_children_rollback_outcomes(
    *,
    outcomes: list[CanonicalMaterializationOutcome],
    batch: CanonicalTransaction,
    batch_index: int,
) -> list[CanonicalMaterializationOutcome]:
    error = {
        "code": "canonical_edit_children_atomic_rollback",
        "message": (
            "At least one child-list subtask did not validate; all shadow-document "
            "changes in this transaction were discarded."
        ),
    }
    rolled_back: list[CanonicalMaterializationOutcome] = []
    seen_op_ids: set[str] = set()
    for outcome in outcomes:
        seen_op_ids.add(outcome.op_id)
        result = CanonicalMutationResult(
            op_id=outcome.op_id,
            status="needs_review",
            transaction_type="canonical_edit_children_atomic_rollback",
            changed_keys=[],
            target_key=outcome.result.target_key or batch.write_set.root_key,
            errors=[*outcome.result.errors, error],
        )
        debug = dict(outcome.debug)
        debug["atomic_shadow"] = {
            "committed": False,
            "partial_apply_allowed": False,
            "original_status": outcome.result.status,
            "discarded_changed_keys": list(
                outcome.result.changed_keys or outcome.changed_keys
            ),
        }
        rolled_back.append(
            CanonicalMaterializationOutcome(
                op_id=outcome.op_id,
                result=result,
                selected_keys=outcome.selected_keys,
                missing_keys=outcome.missing_keys,
                ambiguous_target_keys=outcome.ambiguous_target_keys,
                lifted_targets=outcome.lifted_targets,
                decision="needs_review",
                reason=error["message"],
                changed_keys=[],
                debug=debug,
            )
        )
    for op in batch.ops:
        if op.op_id in seen_op_ids:
            continue
        missing = CanonicalMaterializationOutcome(
            op_id=op.op_id,
            result=CanonicalMutationResult(
                op_id=op.op_id,
                status="needs_review",
                transaction_type="canonical_edit_children_atomic_rollback",
                target_key=batch.write_set.root_key,
                errors=[error],
            ),
            selected_keys=(batch.write_set.root_key,),
            decision="needs_review",
            reason=error["message"],
            debug={
                "atomic_shadow": {
                    "committed": False,
                    "partial_apply_allowed": False,
                    "original_status": "not_attempted_after_sibling_failure",
                    "discarded_changed_keys": [],
                }
            },
        )
        rolled_back.append(
            _with_planner_debug(
                missing,
                batch=batch,
                batch_index=batch_index,
            )
        )
    return rolled_back


def _rename_children_outcomes(*, document, batch: CanonicalTransaction, batch_index: int) -> list[CanonicalMaterializationOutcome]:
    mappings: list[tuple[CleanStep1Op, str, str]] = []
    index = CanonicalIndex(document)
    errors: list[dict[str, object]] = []
    for op in batch.ops:
        source_key = _first_path_key(op.affected_targets)
        result_key = _first_path_key(op.result_targets)
        if not source_key or not result_key:
            errors.append(
                {
                    "code": "rename_target_missing",
                    "message": f"Rename op {op.op_id} requires affected and result targets.",
                    "op_id": op.op_id,
                }
            )
            continue
        resolved = index.resolve_key(source_key)
        if resolved.canonical_key is None:
            errors.append(
                {
                    "code": "rename_source_unresolved",
                    "message": f"Could not resolve canonical rename source {source_key!r}.",
                    "op_id": op.op_id,
                }
            )
            continue
        qualified_result_key = _qualified_rename_result_key(document=document, old_key=resolved.canonical_key, result_key=result_key)
        if qualified_result_key is None:
            errors.append(
                {
                    "code": "rename_result_unqualified",
                    "message": f"Could not qualify canonical rename result {result_key!r}.",
                    "op_id": op.op_id,
                }
            )
            continue
        mappings.append((op, resolved.canonical_key, qualified_result_key))
    unique_mappings_by_edge: dict[tuple[str, str], list[CleanStep1Op]] = {}
    for op, old_key, new_key in mappings:
        unique_mappings_by_edge.setdefault((old_key, new_key), []).append(op)
    unique_mappings = [(ops[0], old, new) for (old, new), ops in unique_mappings_by_edge.items()]
    old_to_new = {}
    new_to_old = {}
    for _op, old_key, new_key in unique_mappings:
        old_to_new.setdefault(old_key, set()).add(new_key)
        new_to_old.setdefault(new_key, set()).add(old_key)
    if any(len(targets) > 1 for targets in old_to_new.values()):
        errors.append({"code": "rename_duplicate_source", "message": "Multiple distinct rename operations target the same source key."})
    if any(len(sources) > 1 for sources in new_to_old.values()):
        errors.append({"code": "rename_duplicate_result", "message": "Multiple distinct rename operations produce the same result key."})
    old_keys = [old for _op, old, _new in unique_mappings]
    parent_keys = {document.parent_key(old) for _op, old, _new in mappings}
    parent_keys.update(_parent_key(new) for _op, _old, new in mappings)
    if len(parent_keys) != 1 or next(iter(parent_keys), None) != batch.write_set.root_key:
        errors.append(
            {
                "code": "rename_parent_mismatch",
                "message": "Structural rename operations must stay within one direct child list.",
            }
        )
    existing_keys = set(document.key_index())
    for op, old_key, new_key in unique_mappings:
        old_type = old_key.rsplit("/", 1)[-1].split(":", 1)[0]
        new_type = new_key.rsplit("/", 1)[-1].split(":", 1)[0]
        if old_type != new_type:
            errors.append(
                {
                    "code": "rename_type_mismatch",
                    "message": f"Cannot rename {old_type} to {new_type}.",
                    "op_id": op.op_id,
                }
            )
        if new_key in existing_keys and new_key not in old_keys:
            errors.append(
                {
                    "code": "rename_target_collision",
                    "message": f"Rename result {new_key!r} already exists outside the rename batch.",
                    "op_id": op.op_id,
                }
            )
    if errors:
        return [
            _rename_review_outcome(op=op, errors=errors, batch=batch, batch_index=batch_index)
            for op in batch.ops
        ]

    renamed_by_old: dict[str, CanonicalNode] = {}
    new_key_by_old = {old: new for _op, old, new in unique_mappings}
    for _op, old_key, new_key in unique_mappings:
        node = document.find(old_key)
        if node is None:
            return [
                _rename_review_outcome(
                    op=op,
                    errors=[{"code": "rename_source_missing", "message": f"Rename source {old_key!r} disappeared."}],
                    batch=batch,
                    batch_index=batch_index,
                )
                for op in batch.ops
            ]
        renamed_by_old[old_key] = _rekey_canonical_subtree(node, new_key)

    parent_key = batch.write_set.root_key or None
    siblings = document.nodes if parent_key is None else (document.find(parent_key).children if document.find(parent_key) else [])
    for index_in_siblings, child in enumerate(list(siblings)):
        renamed = renamed_by_old.get(child.key)
        if renamed is not None:
            siblings[index_in_siblings] = renamed
    parent = document.find(parent_key) if parent_key is not None else None
    if parent is not None:
        for old_key, new_key in new_key_by_old.items():
            parent.replace_child_reference(old_key=old_key, new_key=new_key)

    outcomes: list[CanonicalMaterializationOutcome] = []
    for old_key, new_key in unique_mappings_by_edge:
        duplicate_ops = unique_mappings_by_edge[(old_key, new_key)]
        for op in duplicate_ops:
            result = CanonicalMutationResult(
                op_id=op.op_id,
                status="applied_verified",
                transaction_type="canonical_rename_node",
                changed_keys=[old_key, new_key],
                target_key=new_key,
            )
            outcome = CanonicalMaterializationOutcome(
                op_id=op.op_id,
                result=result,
                selected_keys=(old_key,),
                decision="apply",
                reason="Deterministic canonical structural rename.",
                changed_keys=[old_key, new_key],
                debug={
                    "rename": {
                        "old_key": old_key,
                        "new_key": new_key,
                        "deterministic": True,
                        "deduplicated_edge": len(duplicate_ops) > 1,
                    }
                },
            )
            outcomes.append(_with_planner_debug(outcome, batch=batch, batch_index=batch_index))
    return outcomes


def _rename_review_outcome(
    *,
    op: CleanStep1Op,
    errors: list[dict[str, object]],
    batch: CanonicalTransaction,
    batch_index: int,
) -> CanonicalMaterializationOutcome:
    result = CanonicalMutationResult(
        op_id=op.op_id,
        status="needs_review",
        transaction_type="canonical_rename_node",
        target_key=batch.rewrite_root_key,
        errors=errors,
    )
    outcome = CanonicalMaterializationOutcome(
        op_id=op.op_id,
        result=result,
        selected_keys=(batch.rewrite_root_key,) if batch.rewrite_root_key else (),
        decision="needs_review",
        reason="Canonical structural rename could not be applied deterministically.",
        debug={"rename_errors": errors},
    )
    return _with_planner_debug(outcome, batch=batch, batch_index=batch_index)


def _cascade_review_outcomes(
    *,
    batch: CanonicalTransaction,
    batch_index: int,
    errors: tuple[dict[str, object], ...] | list[dict[str, object]],
    cascade: _ChildCascadePlan,
) -> list[CanonicalMaterializationOutcome]:
    outcomes: list[CanonicalMaterializationOutcome] = []
    for op in batch.ops:
        outcomes.append(
            _cascade_rebase_review_outcome(
                op=op,
                batch=batch,
                batch_index=batch_index,
                errors=list(errors),
                cascade=cascade,
            )
        )
    return outcomes


def _cascade_rebase_review_outcome(
    *,
    op: CleanStep1Op,
    batch: CanonicalTransaction,
    batch_index: int,
    errors: list[dict[str, object]],
    cascade: _ChildCascadePlan,
) -> CanonicalMaterializationOutcome:
    outcome = CanonicalMaterializationOutcome(
        op_id=op.op_id,
        result=CanonicalMutationResult(
            op_id=op.op_id,
            status="needs_review",
            transaction_type="canonical_edit_children_cascade",
            target_key=batch.rewrite_root_key,
            errors=errors,
        ),
        selected_keys=(batch.rewrite_root_key,) if batch.rewrite_root_key else (),
        decision="needs_review",
        reason="Canonical child-list cascade could not be applied deterministically.",
        debug={"cascade_mapping": cascade.debug, "cascade_errors": errors},
    )
    return _with_planner_debug(outcome, batch=batch, batch_index=batch_index)


def _qualified_rename_result_key(*, document, old_key: str, result_key: str) -> str | None:
    parent_key = document.parent_key(old_key)
    result_leaf = result_key.rsplit("/", 1)[-1]
    if parent_key is None:
        return result_leaf if "/" not in result_key else result_key
    return f"{parent_key}/{result_leaf}"


def _rekey_canonical_subtree(node: CanonicalNode, new_key: str) -> CanonicalNode:
    def rewrite(current: CanonicalNode, current_new_key: str, *, root: bool) -> CanonicalNode:
        segment = current_new_key.rsplit("/", 1)[-1]
        node_type, _sep, identifier = segment.partition(":")
        child_updates: dict[str, str] = {}
        new_children: list[CanonicalNode] = []
        for child in current.children:
            child_new_key = f"{current_new_key}/{child.segment}"
            new_child = rewrite(child, child_new_key, root=False)
            child_updates[child.key] = new_child.key
            new_children.append(new_child)
        new_content = []
        for part in current.content:
            if part.kind == CanonicalContentKind.CHILD and part.child_key in child_updates:
                new_content.append(child_part(child_updates[part.child_key or ""]))
            else:
                new_content.append(part.model_copy(deep=True))
        return current.model_copy(
            deep=True,
            update={
                "node_type": node_type if root else current.node_type,
                "identifier": identifier if root else current.identifier,
                "key": current_new_key,
                "children": new_children,
                "content": new_content,
            },
        )

    return rewrite(node, new_key, root=True)


def _batch_op(batch: CanonicalTransaction) -> CleanStep1Op:
    ops = list(batch.ops)
    action = _batch_action(ops)
    scope = _batch_scope(ops)
    return CleanStep1Op(
        op_id=batch.batch_id if len(ops) > 1 else ops[0].op_id,
        action=action,
        affected_targets=_dedupe_paths(path for op in ops for path in op.affected_targets),
        result_targets=_dedupe_paths(path for op in ops for path in op.result_targets),
        scope=scope,
        insert_anchor=ops[0].insert_anchor if len(ops) == 1 else None,
        source_quote=None if len(ops) > 1 else ops[0].source_quote,
        rationale=_batch_rationale(ops),
        source_order=min((op.source_order for op in ops), default=0),
        document_id=ops[0].document_id if len(ops) == 1 else None,
        unit_id=ops[0].unit_id if len(ops) == 1 else None,
        source_op_indices=[index for op in ops for index in op.source_op_indices],
    )


def _batch_action(ops: list[CleanStep1Op]) -> NormalizationAction:
    actions = {op.action for op in ops}
    if len(actions) == 1:
        return ops[0].action
    if NormalizationAction.RECAST in actions:
        return NormalizationAction.RECAST
    return NormalizationAction.UPDATE


def _batch_scope(ops: list[CleanStep1Op]) -> OperationScope:
    scopes = {op.scope for op in ops}
    if len(scopes) == 1:
        return ops[0].scope
    if OperationScope.TOC in scopes:
        return OperationScope.TOC
    if OperationScope.HEADING in scopes and OperationScope.CONTENT in scopes:
        return OperationScope.STRUCTURE
    if OperationScope.CONTENT in scopes:
        return OperationScope.CONTENT
    return OperationScope.STRUCTURE


def _batch_rationale(ops: list[CleanStep1Op]) -> str:
    if len(ops) == 1:
        return ops[0].rationale
    return "Mehrere Step1-Operationen werden gemeinsam auf demselben kanonischen Zielelement angewendet."


def _batch_amendment_text(*, batch: CanonicalTransaction, source_units: list[ApplicationSourceUnit]) -> str:
    parts: list[str] = []
    seen_source_texts: set[str] = set()
    for source_unit in source_units:
        text = source_unit.rendered_graph_text.strip()
        if text and text not in seen_source_texts:
            seen_source_texts.add(text)
            parts.append(text)
    if len(batch.ops) > 1:
        op_lines = ["Anzuwendende Operationen in Reihenfolge:"]
        for index, op in enumerate(batch.ops, start=1):
            targets = [path.render() for path in [*op.affected_targets, *op.result_targets]]
            target_text = "; ".join(targets) if targets else "(kein explizites Ziel)"
            op_lines.append(f"{index}. {op.action.value} ({op.scope.value}) -> {target_text}")
        parts.append("\n".join(op_lines))
    return "\n\n".join(parts)


def _batch_task_hint(*, batch: CanonicalTransaction) -> str:
    if len(batch.ops) == 1:
        return ""
    lines = [
        "Wende alle folgenden Step1-Operationen in der angegebenen Reihenfolge auf dasselbe kanonische Zielelement an.",
        "Gib danach genau dieses Zielelement vollständig als XML zurück.",
    ]
    if batch.rewrite_root_key:
        lines.append("Das gemeinsame Zielelement wird im Abschnitt Aufgabe genau bezeichnet.")
    for index, op in enumerate(batch.ops, start=1):
        lines.append(f"{index}. op_id={op.op_id}; action={op.action.value}; scope={op.scope.value}")
        if op.rationale:
            lines.append(f"   Begründung: {op.rationale}")
        for path in op.affected_targets:
            lines.append(f"   betroffenes Ziel: {path.render()}")
        for path in op.result_targets:
            lines.append(f"   Ergebnisziel: {path.render()}")
    return "\n".join(lines)


def _expand_batch_outcome(
    batch: CanonicalTransaction,
    *,
    batch_index: int,
    outcome: CanonicalMaterializationOutcome,
) -> list[CanonicalMaterializationOutcome]:
    if len(batch.ops) == 1:
        return [_with_planner_debug(outcome, batch=batch, batch_index=batch_index)]
    expanded = []
    for op in batch.ops:
        result = CanonicalMutationResult(
            op_id=op.op_id,
            status=outcome.result.status,
            transaction_type=f"canonical_batch_{outcome.result.transaction_type}",
            changed_keys=list(outcome.result.changed_keys),
            target_key=outcome.result.target_key,
            errors=list(outcome.result.errors),
        )
        debug = _planner_debug(dict(outcome.debug), batch=batch, batch_index=batch_index)
        expanded.append(
            CanonicalMaterializationOutcome(
                op_id=op.op_id,
                result=result,
                selected_keys=outcome.selected_keys,
                missing_keys=outcome.missing_keys,
                ambiguous_target_keys=outcome.ambiguous_target_keys,
                lifted_targets=outcome.lifted_targets,
                decision=outcome.decision,
                reason=outcome.reason,
                changed_keys=list(outcome.changed_keys),
                debug=debug,
            )
        )
    return expanded


def _with_planner_debug(
    outcome: CanonicalMaterializationOutcome,
    *,
    batch: CanonicalTransaction,
    batch_index: int,
) -> CanonicalMaterializationOutcome:
    return CanonicalMaterializationOutcome(
        op_id=outcome.op_id,
        result=outcome.result,
        selected_keys=outcome.selected_keys,
        missing_keys=outcome.missing_keys,
        ambiguous_target_keys=outcome.ambiguous_target_keys,
        lifted_targets=outcome.lifted_targets,
        decision=outcome.decision,
        reason=outcome.reason,
        changed_keys=list(outcome.changed_keys),
        debug=_planner_debug(dict(outcome.debug), batch=batch, batch_index=batch_index),
    )


def _planner_debug(debug: dict[str, object], *, batch: CanonicalTransaction, batch_index: int) -> dict[str, object]:
    debug["planner"] = batch.planner_debug()
    debug["batch"] = {
        "batch_id": batch.batch_id,
        "batch_index": batch_index,
        "op_ids": [item.op_id for item in batch.ops],
        "component_source_identities": [_source_identity_for_op(op) for op in batch.ops],
        "rewrite_root_key": batch.rewrite_root_key,
    }
    return debug


def _source_identity_for_outcome(outcome: CanonicalMaterializationOutcome) -> dict[str, object]:
    batch = outcome.debug.get("batch") if isinstance(outcome.debug, dict) else None
    if isinstance(batch, dict):
        identities = [
            item
            for item in batch.get("component_source_identities") or []
            if isinstance(item, dict) and item.get("op_id") == outcome.op_id
        ]
        if not identities and len(batch.get("component_source_identities") or []) == 1:
            only = (batch.get("component_source_identities") or [None])[0]
            identities = [only] if isinstance(only, dict) else []
        if identities:
            identity = identities[0]
            return {
                "op_id": outcome.op_id,
                "document_id": identity.get("document_id"),
                "unit_id": identity.get("unit_id"),
                "source_order": identity.get("source_order"),
                "source_op_indices": list(identity.get("source_op_indices") or []),
            }
    return {
        "op_id": outcome.op_id,
        "document_id": None,
        "unit_id": None,
    }


def _source_identity_for_op(op: CleanStep1Op) -> dict[str, object]:
    return {
        "op_id": op.op_id,
        "document_id": op.document_id,
        "unit_id": op.unit_id,
        "source_order": op.source_order,
        "source_op_indices": list(op.source_op_indices),
    }


def _remove_node_outcome(*, document, batch: CanonicalTransaction, batch_index: int) -> CanonicalMaterializationOutcome:
    op = batch.ops[0]
    target_key = batch.rewrite_root_key
    if target_key and document.delete_node(target_key):
        result = CanonicalMutationResult(
            op_id=op.op_id,
            status="applied_verified",
            transaction_type="canonical_remove_node",
            changed_keys=[target_key],
            target_key=target_key,
        )
        errors: list[dict[str, object]] = []
    else:
        errors = [{"code": "delete_target_missing", "message": f"Could not delete canonical target {target_key!r}."}]
        result = CanonicalMutationResult(
            op_id=op.op_id,
            status="failed_validation_rolled_back",
            transaction_type="canonical_remove_node",
            target_key=target_key,
            errors=errors,
        )
    outcome = CanonicalMaterializationOutcome(
        op_id=op.op_id,
        result=result,
        selected_keys=(target_key,) if target_key else (),
        decision="apply",
        reason="Deterministic canonical remove.",
        changed_keys=[target_key] if target_key and not errors else [],
        debug={"delete": {"target_key": target_key, "deterministic": True}},
    )
    return _with_planner_debug(outcome, batch=batch, batch_index=batch_index)


def _deduplicated_remove_node_outcome(
    *,
    batch: CanonicalTransaction,
    batch_index: int,
    target_key: str | None,
) -> CanonicalMaterializationOutcome:
    op = batch.ops[0]
    outcome = CanonicalMaterializationOutcome(
        op_id=op.op_id,
        result=CanonicalMutationResult(
            op_id=op.op_id,
            status="applied_verified",
            transaction_type="canonical_remove_node",
            changed_keys=[target_key] if target_key else [],
            target_key=target_key,
        ),
        selected_keys=(target_key,) if target_key else (),
        decision="apply",
        reason="Deterministic canonical remove already applied by an identical cascade delete.",
        changed_keys=[target_key] if target_key else [],
        debug={"delete": {"target_key": target_key, "deterministic": True, "deduplicated_target": True}},
    )
    return _with_planner_debug(outcome, batch=batch, batch_index=batch_index)


def _manual_review_outcomes(*, batch: CanonicalTransaction, batch_index: int) -> list[CanonicalMaterializationOutcome]:
    outcomes: list[CanonicalMaterializationOutcome] = []
    for op in batch.ops:
        error = {
            "code": "canonical_dependency_manual_review",
            "message": "Canonical dependency planner could not choose a safe minimal transaction.",
        }
        outcome = CanonicalMaterializationOutcome(
            op_id=op.op_id,
            result=CanonicalMutationResult(
                op_id=op.op_id,
                status="needs_review",
                transaction_type="canonical_manual_review",
                target_key=batch.rewrite_root_key,
                errors=[error],
            ),
            selected_keys=(batch.rewrite_root_key,) if batch.rewrite_root_key else (),
            decision="needs_review",
            reason=error["message"],
            debug={"review_error": error},
        )
        outcomes.append(_with_planner_debug(outcome, batch=batch, batch_index=batch_index))
    return outcomes


def _given_targets_guard(source_units: list[ApplicationSourceUnit]):
    """The check of one transaction, in the form the rewrite step calls it."""

    def outside(before, after) -> list[str]:
        return _nodes_changed_outside_given_targets(
            before=before,
            after=after,
            source_units=source_units,
        )

    return outside


def _nodes_changed_outside_given_targets(
    *,
    before,
    after,
    source_units: list[ApplicationSourceUnit],
) -> list[str]:
    """Nodes a transaction changed that are no reviewed target of its units.

    Supplied-targets condition only. A node counts as changed like in the
    scorer's target set: it was added, removed or changed in its own text.
    Keys are compared under the scorer's metric key.
    """

    allowed = {
        canonical_vs_consolidated_metric_key(key)
        for unit in source_units
        for key in unit.expected_target_keys
    }
    return sorted(_directly_changed_nodes(before, after) - allowed)


def _directly_changed_nodes(before, after) -> set[str]:
    """Metric keys of the nodes that one state changes against another.

    Added and removed nodes, and nodes whose type, label, title or own text
    differ. A node whose title or own text differs in whitespace only does not
    count: the scorer compares texts after whitespace normalization.
    """

    changed: set[str] = set()
    for key, change in before.difference(after).items():
        if change not in DIRECT_CHANGE_KINDS:
            continue
        if change == LawElementDifference.MODIFIED_DIRECTLY and _only_whitespace_differs(
            before.find(key), after.find(key)
        ):
            continue
        changed.add(canonical_vs_consolidated_metric_key(key))
    return changed


def _only_whitespace_differs(left, right) -> bool:
    if left is None or right is None:
        return False
    return (
        left.node_type == right.node_type
        and left.segment == right.segment
        and _squashed(left.title) == _squashed(right.title)
        and _squashed(left.direct_text()) == _squashed(right.direct_text())
    )


def _squashed(text: str | None) -> str:
    return " ".join((text or "").split())


def _outside_given_targets_outcomes(
    *,
    batch: CanonicalTransaction,
    batch_index: int,
    outside: list[str],
) -> list[CanonicalMaterializationOutcome]:
    """Outcomes of a transaction rolled back by the given-targets check."""

    error = {
        "code": GIVEN_TARGETS_CODE,
        "message": given_targets_message(outside),
        "outside_keys": list(outside),
    }
    outcomes: list[CanonicalMaterializationOutcome] = []
    for op in batch.ops:
        outcome = CanonicalMaterializationOutcome(
            op_id=op.op_id,
            result=CanonicalMutationResult(
                op_id=op.op_id,
                status="needs_review",
                transaction_type=f"canonical_{batch.kind.value}",
                target_key=batch.rewrite_root_key,
                errors=[error],
            ),
            selected_keys=(batch.rewrite_root_key,) if batch.rewrite_root_key else (),
            decision="needs_review",
            reason=error["message"],
            debug={"given_targets_error": error, "rolled_back": True},
        )
        outcomes.append(_with_planner_debug(outcome, batch=batch, batch_index=batch_index))
    return outcomes


def _exception_outcomes(
    *,
    batch: CanonicalTransaction,
    batch_index: int,
    exc: Exception,
) -> list[CanonicalMaterializationOutcome]:
    error = _exception_error(exc)
    status = "needs_review" if _is_output_cap_error(exc) else "exception_rolled_back"
    outcomes: list[CanonicalMaterializationOutcome] = []
    for op in batch.ops:
        outcome = CanonicalMaterializationOutcome(
            op_id=op.op_id,
            result=CanonicalMutationResult(
                op_id=op.op_id,
                status=status,
                transaction_type=f"canonical_{batch.kind.value}",
                target_key=batch.rewrite_root_key,
                errors=[error],
            ),
            selected_keys=(batch.rewrite_root_key,) if batch.rewrite_root_key else (),
            decision="needs_review",
            reason=error["message"],
            debug={"exception": error, "rolled_back": True},
        )
        outcomes.append(_with_planner_debug(outcome, batch=batch, batch_index=batch_index))
    return outcomes


def _exception_error(exc: Exception) -> dict[str, object]:
    message = str(exc).strip() or exc.__class__.__name__
    if _is_output_cap_error(exc):
        code = "canonical_materialization_output_cap"
    elif isinstance(exc, LLMStructuredResponseError):
        code = "canonical_materialization_invalid_model_output"
    elif isinstance(exc, TimeoutError):
        code = "canonical_materialization_timeout"
    else:
        code = "canonical_materialization_exception"
    return {
        "code": code,
        "message": message,
        "exception_type": exc.__class__.__name__,
    }


def _is_output_cap_error(exc: Exception) -> bool:
    if not isinstance(exc, LLMStructuredResponseError):
        return False
    message = str(exc).casefold()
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


def _dedupe_paths(paths) -> list[VisibleTargetPath]:
    out: list[VisibleTargetPath] = []
    seen: set[str] = set()
    for path in paths:
        if path.key in seen:
            continue
        seen.add(path.key)
        out.append(path)
    return out


def _first_path_key(paths: list[VisibleTargetPath]) -> str | None:
    return paths[0].key if paths else None


def _leaf_type(key: str) -> str:
    return key.rsplit("/", 1)[-1].split(":", 1)[0]


def _rename_changes_structural_key(op: CleanStep1Op) -> bool:
    affected = _first_path_key(op.affected_targets)
    result = _first_path_key(op.result_targets)
    if not affected or not result:
        return False
    return _base_key(affected) != _base_key(result)


def _op_has_satz_target(op: CleanStep1Op) -> bool:
    return any(
        segment.type == VisibleTargetSegmentType.SATZ
        for path in [*op.affected_targets, *op.result_targets]
        for segment in path.segments
    )


def _base_key(key: str) -> str:
    return "/".join(_base_segment(part) for part in key.split("/"))


def _base_segment(segment: str) -> str:
    head, sep, suffix = segment.rpartition("#")
    if sep and suffix.isdigit():
        return head
    return segment


def _parent_key(key: str | None) -> str | None:
    if not key or "/" not in key:
        return None
    return key.rsplit("/", 1)[0]


def _apply_canonical_results_to_path_traces(results, path_traces, source_key_by_op_id) -> None:
    terminal_error_statuses = {"failed_rolled_back", "needs_review", "partial_applied", "exception_rolled_back"}
    successful_statuses = {"applied_verified", "applied_with_reflect_warnings"}
    non_failure_statuses = {*successful_statuses, "applied_no_effect"}
    for result in results:
        source_key = source_key_by_op_id.get(result.op_id)
        if source_key is None:
            continue
        trace = path_traces.get(source_key)
        if trace is None:
            continue
        trace.applied_op_count += 1 if result.status in successful_statuses else 0
        if result.status not in non_failure_statuses:
            trace.op_failure_count += 1
        if result.status in successful_statuses:
            if trace.status not in terminal_error_statuses:
                trace.status = "applied"
        elif result.status == "needs_review":
            trace.status = "needs_review"
        elif result.status == "exception_rolled_back":
            trace.status = "exception_rolled_back"
        elif result.status == "not_applicable":
            trace.status = "not_applicable"
        elif result.status == "applied_no_effect":
            if trace.status not in {"applied", "failed_rolled_back", "needs_review", "partial_applied"}:
                trace.status = "applied_no_effect"
        else:
            trace.status = "partial_applied" if trace.applied_op_count else "failed_rolled_back"
        if result.errors:
            first_error = result.errors[0]
            if trace.status_reason is None:
                code = first_error.get("code")
                message = first_error.get("message")
                trace.status_reason = str(code or message or result.status)
            trace.error = {
                "type": "CanonicalTxOutcome",
                "message": result.status,
                "errors": result.errors,
            }


def _finalize_unresolved_path_traces(
    path_traces: dict[tuple[str | None, str], ApplicationPathTrace],
    *,
    predicted_direct_keys: set[str],
) -> None:
    for trace in path_traces.values():
        if trace.status != "planned":
            continue
        if trace.plan_op_count <= 0:
            trace.status = "true_no_effect"
            trace.status_reason = "step1_no_ops"
            continue
        expected_direct_keys = {
            canonical_vs_consolidated_metric_key(key)
            for key in trace.expected_target_keys
        }
        if _key_sets_overlap(expected_direct_keys, predicted_direct_keys):
            trace.status = "covered_by_other_path"
            trace.status_reason = "predicted_diff_covered_by_other_path"
            continue
        trace.status = "skipped_no_diff_error"
        trace.status_reason = "planned_ops_without_materialized_diff"
        trace.error = {
            "type": "CanonicalTxNoMaterializedDiff",
            "message": "Step1 planned operations, but no materialized canonical diff was attributed to this path.",
        }


def _key_sets_overlap(left: set[str], right: set[str]) -> bool:
    return any(
        left_key == right_key
        or left_key.endswith(f"/{right_key}")
        or right_key.endswith(f"/{left_key}")
        for left_key in left
        for right_key in right
    )


def _group_event(window, group_index: int, group_key, status: str, intent_count: int, results) -> dict[str, Any]:
    return {
        "window_key": window.window_key,
        "group_index": group_index,
        "group_key": group_key,
        "status": status,
        "intent_count": intent_count,
        "transaction_count": len(results),
        "transaction_types": dict(sorted(Counter(result.transaction_type for result in results).items())),
        "outcome_status_counts": dict(sorted(Counter(result.status for result in results).items())),
    }


def _direct_keys(diff) -> set[str]:
    keys: set[str] = set()
    for key in diff.changed_target_keys:
        evidence = diff.target_evidence.get(key)
        if evidence is not None and evidence.change_kind in {
            LawElementDifference.ADDED,
            LawElementDifference.REMOVED,
            LawElementDifference.MODIFIED_DIRECTLY,
        }:
            keys.add(key)
    return keys


async def _emit(sink: Callable[[dict[str, Any]], Awaitable[None]] | None, event: dict[str, Any]) -> None:
    if sink is not None:
        await sink(event)
