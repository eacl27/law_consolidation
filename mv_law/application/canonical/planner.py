from __future__ import annotations

from dataclasses import dataclass, field

from mv_law.application.canonical.context import resolve_operation_targets
from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.transactions import (
    CanonicalDependency,
    CanonicalOpRecord,
    CanonicalTransaction,
    CanonicalTransactionKind,
    CanonicalWriteSet,
)
from mv_law.application.contracts import (
    CleanStep1Op,
    NormalizationAction,
    OperationScope,
    VisibleTargetSegmentType,
)


@dataclass(frozen=True)
class _RootedOpRecord:
    record: CanonicalOpRecord
    single_root_key: str | None
    transaction_kind: CanonicalTransactionKind
    minimal_write_set: CanonicalWriteSet
    dependency_keys: frozenset[str]
    lift_reason: str | None = None
    debug: dict[str, object] = field(default_factory=dict)


def plan_canonical_transactions(
    *,
    document,
    op_records: list[CanonicalOpRecord],
    group_dependent: bool = True,
) -> list[CanonicalTransaction]:
    """Turn planned operations into ordered transactions.

    With ``group_dependent=False`` (the planner ablation) no dependency between
    operations is looked for: every operation becomes its own transaction and
    the transactions keep the order of the operations.
    """

    index = CanonicalIndex(document)
    rooted: list[_RootedOpRecord] = []
    for record in op_records:
        _, root_key = resolve_operation_targets(
            index, record.op, preferred_target_keys=record.preferred_target_keys
        )
        rooted.append(_rooted_op_record(index=index, record=record, root_key=root_key))

    union = _UnionFind(range(len(rooted)))
    dependencies_by_index: dict[int, list[CanonicalDependency]] = {index: [] for index in range(len(rooted))}
    order_edges: list[tuple[int, int, str]] = []
    for left_index, left in enumerate(rooted if group_dependent else []):
        for right_index in range(left_index + 1, len(rooted)):
            right = rooted[right_index]
            ordering = _ordering_dependency(left, right)
            if ordering is not None:
                before, after, reason = ordering
                before_index = left_index if before == "left" else right_index
                after_index = left_index if after == "left" else right_index
                order_edges.append((before_index, after_index, reason))
                dependency = CanonicalDependency(
                    reason=reason,
                    before_op_id=rooted[before_index].record.op.op_id,
                    after_op_id=rooted[after_index].record.op.op_id,
                    grouped=False,
                )
                dependencies_by_index[left_index].append(dependency)
                dependencies_by_index[right_index].append(dependency)
            reason = _group_dependency_reason(left, right)
            if reason is None:
                continue
            union.union(left_index, right_index)
            dependency = CanonicalDependency(
                reason=reason,
                before_op_id=left.record.op.op_id,
                after_op_id=right.record.op.op_id,
                grouped=True,
            )
            dependencies_by_index[left_index].append(dependency)
            dependencies_by_index[right_index].append(dependency)

    component_members = _ordered_components(union=union, order_edges=order_edges)
    transactions: list[CanonicalTransaction] = []
    for transaction_number, members in enumerate(component_members, start=1):
        items = [rooted[member] for member in members]
        ops = tuple(item.record.op for item in items)
        source_keys: list[tuple[str | None, str]] = []
        preferred_keys: list[str] = []
        for item in items:
            if item.record.source_key is not None and item.record.source_key not in source_keys:
                source_keys.append(item.record.source_key)
            for key in item.record.preferred_target_keys:
                if key not in preferred_keys:
                    preferred_keys.append(key)
        transaction_kind, rewrite_root_key, write_set = _component_transaction(index=index, items=items)
        dependencies = _dedupe_dependencies(
            dependency
            for member in members
            for dependency in dependencies_by_index[member]
        )
        transactions.append(
            CanonicalTransaction(
                transaction_id=f"tx-{transaction_number}",
                ops=ops,
                source_keys=tuple(source_keys),
                preferred_target_keys=preferred_keys,
                rewrite_root_key=rewrite_root_key,
                kind=transaction_kind,
                write_set=write_set,
                dependencies=dependencies,
                lift_reason=_component_lift_reason(items),
                debug=_component_debug(items, dependencies=dependencies),
            )
        )
    return transactions


def _rooted_op_record(
    *,
    index: CanonicalIndex,
    record: CanonicalOpRecord,
    root_key: str | None,
) -> _RootedOpRecord:
    op = record.op
    root_key = _canonical_toc_entry_key(index, op) or root_key
    virtual_satz_lift = _has_virtual_satz_target(op)
    if virtual_satz_lift and op.action in {
        NormalizationAction.ADD,
        NormalizationAction.DELETE,
        NormalizationAction.UPDATE,
        NormalizationAction.RECAST,
    }:
        root_key = _virtual_satz_lift_root_key(index=index, op=op, fallback_root_key=root_key)
    if op.action == NormalizationAction.RENAME and _rename_changes_structural_key(op):
        source_key = _first_path_key(op.affected_targets)
        resolved = index.resolve_key(source_key) if source_key else None
        if resolved is not None and resolved.canonical_key is not None:
            root_key = resolved.canonical_key
    transaction_kind = _transaction_kind_for_op(op=op, root_key=root_key, virtual_satz_lift=virtual_satz_lift)
    minimal_write_set = _minimal_write_set(
        index=index,
        op=op,
        preferred_target_keys=record.preferred_target_keys,
        root_key=root_key,
        transaction_kind=transaction_kind,
    )
    dependency_keys = _dependency_keys(op=op, root_key=root_key, minimal_write_set=minimal_write_set)
    return _RootedOpRecord(
        record=record,
        single_root_key=root_key,
        transaction_kind=transaction_kind,
        minimal_write_set=minimal_write_set,
        dependency_keys=dependency_keys,
        lift_reason=_lift_reason_for_op(op=op, root_key=root_key),
        debug={
            "virtual_satz_lift": virtual_satz_lift,
            "target_key_source": _target_key_source(op=op, transaction_kind=transaction_kind),
        },
    )


def _transaction_kind_for_op(
    *,
    op: CleanStep1Op,
    root_key: str | None,
    virtual_satz_lift: bool = False,
) -> CanonicalTransactionKind:
    if root_key is None:
        return CanonicalTransactionKind.MANUAL_REVIEW
    if virtual_satz_lift and op.action in {
        NormalizationAction.ADD,
        NormalizationAction.DELETE,
        NormalizationAction.UPDATE,
        NormalizationAction.RECAST,
    }:
        return CanonicalTransactionKind.REPLACE_NODE
    if op.action == NormalizationAction.RENAME and _rename_changes_structural_key(op):
        return CanonicalTransactionKind.EDIT_CHILDREN
    if op.action == NormalizationAction.DELETE:
        return CanonicalTransactionKind.REMOVE_NODE
    if op.action == NormalizationAction.ADD:
        if op.scope in {OperationScope.STRUCTURE, OperationScope.TOC}:
            return CanonicalTransactionKind.CREATE_CHILD
        return CanonicalTransactionKind.REPLACE_NODE
    if op.action == NormalizationAction.RECAST:
        return CanonicalTransactionKind.REPLACE_SUBTREE
    if op.action == NormalizationAction.MOVE:
        return CanonicalTransactionKind.MANUAL_REVIEW
    return CanonicalTransactionKind.REPLACE_NODE


def _minimal_write_set(
    *,
    index: CanonicalIndex,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
    root_key: str | None,
    transaction_kind: CanonicalTransactionKind,
) -> CanonicalWriteSet:
    if root_key is None:
        return CanonicalWriteSet("manual_review", "", None)
    if transaction_kind == CanonicalTransactionKind.CREATE_CHILD:
        op_preferred_target_keys = _preferred_target_keys_for_op(op=op, preferred_target_keys=preferred_target_keys)
        if op.scope == OperationScope.TOC:
            target_key = _first_preferred_key(op_preferred_target_keys) or _first_path_key(op.result_targets) or root_key
        else:
            target_key = _first_path_key(op.result_targets) or _first_preferred_key(op_preferred_target_keys) or root_key
        parent_key = _insert_children_parent_key(
            index=index,
            op=op,
            preferred_target_keys=op_preferred_target_keys,
        )
        return CanonicalWriteSet("create_child", parent_key or root_key, _leaf_type(target_key))
    if transaction_kind == CanonicalTransactionKind.EDIT_CHILDREN:
        parent_key = _resolved_parent_key(index, root_key) or _parent_key(root_key) or root_key
        return CanonicalWriteSet("edit_children", parent_key, _leaf_type(root_key))
    if transaction_kind == CanonicalTransactionKind.REMOVE_NODE:
        parent_key = _resolved_parent_key(index, root_key) or _parent_key(root_key) or root_key
        return CanonicalWriteSet("remove_node", parent_key, _leaf_type(root_key))
    if transaction_kind == CanonicalTransactionKind.REPLACE_NODE:
        return CanonicalWriteSet("replace_node", root_key, None)
    if transaction_kind == CanonicalTransactionKind.REPLACE_SUBTREE:
        return CanonicalWriteSet("replace_subtree", root_key, None)
    return CanonicalWriteSet(transaction_kind.value, root_key, None)


def _dependency_keys(
    *,
    op: CleanStep1Op,
    root_key: str | None,
    minimal_write_set: CanonicalWriteSet,
) -> frozenset[str]:
    keys = {root_key} if root_key else set()
    keys.update(path.key for path in op.affected_targets)
    keys.update(path.key for path in op.result_targets)
    if op.insert_anchor is not None:
        keys.add(op.insert_anchor.target.key)
    keys.add(minimal_write_set.root_key)
    return frozenset(key for key in keys if key)


def _ordering_dependency(left: _RootedOpRecord, right: _RootedOpRecord) -> tuple[str, str, str] | None:
    if CanonicalTransactionKind.MANUAL_REVIEW in {left.transaction_kind, right.transaction_kind}:
        return None
    if left.record.op.action == NormalizationAction.ADD and _add_anchor_depends_on(left.record.op, right.record.op):
        return ("right", "left", "add_anchor_dependency")
    if right.record.op.action == NormalizationAction.ADD and _add_anchor_depends_on(right.record.op, left.record.op):
        return ("left", "right", "add_anchor_dependency")
    return None


def _group_dependency_reason(left: _RootedOpRecord, right: _RootedOpRecord) -> str | None:
    if CanonicalTransactionKind.MANUAL_REVIEW in {left.transaction_kind, right.transaction_kind}:
        return None
    if left.minimal_write_set == right.minimal_write_set:
        return "same_write_set"
    if _destructive_touches(left.record.op, right.dependency_keys) or _destructive_touches(right.record.op, left.dependency_keys):
        return "destructive_target_dependency"
    if _same_structural_child_list(left, right):
        return "structural_cascade"
    if _structural_cascade_rebases_content(left, right):
        return "structural_cascade_content"
    if left.transaction_kind == CanonicalTransactionKind.CREATE_CHILD and right.transaction_kind == CanonicalTransactionKind.CREATE_CHILD:
        return None
    return None


def _add_anchor_depends_on(add_op: CleanStep1Op, other_op: CleanStep1Op) -> bool:
    if add_op.insert_anchor is None:
        return False
    anchor_key = add_op.insert_anchor.target.key
    other_results = {path.key for path in other_op.result_targets}
    return anchor_key in other_results


def _destructive_touches(op: CleanStep1Op, keys: frozenset[str]) -> bool:
    if op.action not in {NormalizationAction.DELETE, NormalizationAction.RECAST}:
        return False
    targets = {path.key for path in [*op.affected_targets, *op.result_targets]}
    return any(_same_or_ancestor(target, key) for target in targets for key in keys)


def _component_transaction(
    *,
    index: CanonicalIndex,
    items: list[_RootedOpRecord],
) -> tuple[CanonicalTransactionKind, str | None, CanonicalWriteSet]:
    if len(items) == 1:
        item = items[0]
        if item.transaction_kind == CanonicalTransactionKind.CREATE_CHILD:
            root = None
        elif item.transaction_kind == CanonicalTransactionKind.EDIT_CHILDREN:
            root = item.minimal_write_set.root_key
        else:
            root = item.single_root_key
        return item.transaction_kind, root, item.minimal_write_set
    kinds = {item.transaction_kind for item in items}
    write_sets = {item.minimal_write_set for item in items}
    if len(write_sets) == 1:
        write_set = next(iter(write_sets))
        if write_set.kind == "replace_node":
            return (
                CanonicalTransactionKind.REPLACE_NODE,
                write_set.root_key,
                write_set,
            )
        if write_set.kind == "create_child":
            edit_write_set = CanonicalWriteSet("edit_children", write_set.root_key, write_set.child_type)
            return CanonicalTransactionKind.EDIT_CHILDREN, write_set.root_key, edit_write_set
    virtual_satz_replace = _virtual_satz_replace_transaction(items=items)
    if virtual_satz_replace is not None:
        return virtual_satz_replace
    safe_child_list = _safe_edit_children_transaction(index=index, items=items)
    if safe_child_list is not None:
        return safe_child_list
    root_preserving_recast = _root_preserving_recast_transaction(items=items)
    if root_preserving_recast is not None:
        return root_preserving_recast
    if CanonicalTransactionKind.MANUAL_REVIEW in kinds:
        common = _common_key([item.single_root_key for item in items if item.single_root_key])
        return CanonicalTransactionKind.MANUAL_REVIEW, common, CanonicalWriteSet("manual_review", common or "", None)
    common = _common_key([item.single_root_key for item in items if item.single_root_key])
    return CanonicalTransactionKind.MANUAL_REVIEW, common, CanonicalWriteSet("manual_review", common or "", None)


def _safe_edit_children_transaction(
    *,
    index: CanonicalIndex,
    items: list[_RootedOpRecord],
) -> tuple[CanonicalTransactionKind, str | None, CanonicalWriteSet] | None:
    child_specs = [_direct_child_edit_spec(index=index, item=item) for item in items]
    if any(spec is None for spec in child_specs):
        return None
    complete_specs = [spec for spec in child_specs if spec is not None]
    parent_keys = {spec.parent_key for spec in complete_specs}
    if len(parent_keys) != 1:
        return None
    parent_key = next(iter(parent_keys))
    if not parent_key or index.find(parent_key) is None:
        return None
    child_types = {spec.child_type for spec in complete_specs if spec.child_type}
    child_type = next(iter(child_types)) if len(child_types) == 1 else None
    return (
        CanonicalTransactionKind.EDIT_CHILDREN,
        parent_key,
        CanonicalWriteSet("edit_children", parent_key, child_type),
    )


def _root_preserving_recast_transaction(
    *,
    items: list[_RootedOpRecord],
) -> tuple[CanonicalTransactionKind, str | None, CanonicalWriteSet] | None:
    recasts = [item for item in items if item.transaction_kind == CanonicalTransactionKind.REPLACE_SUBTREE]
    if len(recasts) != 1:
        return None
    recast_root = recasts[0].single_root_key
    if recast_root is None:
        return None
    for item in items:
        if item is recasts[0]:
            continue
        if item.transaction_kind in {CanonicalTransactionKind.REMOVE_NODE, CanonicalTransactionKind.MANUAL_REVIEW}:
            return None
        if item.transaction_kind == CanonicalTransactionKind.CREATE_CHILD and item.minimal_write_set.root_key == recast_root:
            continue
        if item.single_root_key and _same_or_ancestor(recast_root, item.single_root_key):
            continue
        if item.minimal_write_set.root_key and _same_or_ancestor(recast_root, item.minimal_write_set.root_key):
            continue
        return None
    return (
        CanonicalTransactionKind.REPLACE_SUBTREE,
        recast_root,
        CanonicalWriteSet("replace_subtree", recast_root, None),
    )


@dataclass(frozen=True)
class _DirectChildEditSpec:
    parent_key: str
    child_type: str | None


def _direct_child_edit_spec(*, index: CanonicalIndex, item: _RootedOpRecord) -> _DirectChildEditSpec | None:
    if item.transaction_kind == CanonicalTransactionKind.MANUAL_REVIEW:
        return None
    if item.transaction_kind == CanonicalTransactionKind.CREATE_CHILD:
        parent_key = item.minimal_write_set.root_key
        if not parent_key:
            return None
        return _DirectChildEditSpec(parent_key=parent_key, child_type=item.minimal_write_set.child_type)
    if item.single_root_key is None:
        return None
    node = index.find(item.single_root_key)
    if node is None:
        return None
    parent_key = index.parent_key(item.single_root_key)
    if parent_key is None:
        return None
    return _DirectChildEditSpec(parent_key=parent_key, child_type=node.node_type)


def _virtual_satz_replace_transaction(
    *,
    items: list[_RootedOpRecord],
) -> tuple[CanonicalTransactionKind, str | None, CanonicalWriteSet] | None:
    if not any(item.lift_reason and "satz_context_lift" in item.lift_reason for item in items):
        return None
    if any(item.transaction_kind == CanonicalTransactionKind.EDIT_CHILDREN for item in items):
        return None
    roots = {item.single_root_key for item in items if item.single_root_key}
    if len(roots) == 1:
        root = next(iter(roots))
        return CanonicalTransactionKind.REPLACE_NODE, root, CanonicalWriteSet("replace_node", root, None)
    common = _common_key([item.single_root_key for item in items if item.single_root_key])
    if common is None:
        return None
    if any(item.transaction_kind in {CanonicalTransactionKind.CREATE_CHILD, CanonicalTransactionKind.REMOVE_NODE} for item in items):
        return CanonicalTransactionKind.REPLACE_NODE, common, CanonicalWriteSet("replace_node", common, None)
    return None


def _component_lift_reason(items: list[_RootedOpRecord]) -> str | None:
    reasons = sorted({item.lift_reason for item in items if item.lift_reason})
    return ", ".join(reasons) if reasons else None


def _component_debug(items: list[_RootedOpRecord], *, dependencies: tuple[CanonicalDependency, ...]) -> dict[str, object]:
    target_key_sources = sorted(
        {
            str(item.debug["target_key_source"])
            for item in items
            if item.debug.get("target_key_source") is not None
        }
    )
    return {
        "virtual_satz_lift": any(bool(item.debug.get("virtual_satz_lift")) for item in items),
        "structural_cascade": any(
            dependency.reason in {"structural_cascade", "structural_cascade_content"}
            for dependency in dependencies
        ),
        "sequential_after_mutation": any(
            dependency.reason in {"add_anchor_dependency", "destructive_target_dependency"}
            for dependency in dependencies
            if not dependency.grouped
        ),
        "target_key_source": target_key_sources[0] if len(target_key_sources) == 1 else target_key_sources,
    }


def _lift_reason_for_op(*, op: CleanStep1Op, root_key: str | None) -> str | None:
    target_keys = [path.key for path in [*op.affected_targets, *op.result_targets]]
    if root_key and any(_is_satz_context_target_lift(root_key=root_key, target_key=key) for key in target_keys):
        return "satz_context_lift"
    if root_key and target_keys and all(key != root_key for key in target_keys):
        if any(key.startswith(f"{root_key}/") for key in target_keys):
            return "explicit_parent_context"
    return None


def _has_virtual_satz_target(op: CleanStep1Op) -> bool:
    return any(
        segment.type == VisibleTargetSegmentType.SATZ
        for path in [*op.affected_targets, *op.result_targets]
        for segment in path.segments
    )


def _virtual_satz_lift_root_key(*, index: CanonicalIndex, op: CleanStep1Op, fallback_root_key: str | None) -> str | None:
    for path in [*op.affected_targets, *op.result_targets]:
        if not any(segment.type == VisibleTargetSegmentType.SATZ for segment in path.segments):
            continue
        resolved = index.resolve_key(path.key)
        if resolved.canonical_key is not None:
            return resolved.canonical_key
        without_satz = _without_satz_segments(path.key)
        resolved_without_satz = index.resolve_key(without_satz)
        if resolved_without_satz.canonical_key is not None:
            return resolved_without_satz.canonical_key
        if resolved.parent_key is not None:
            return resolved.parent_key
        if resolved_without_satz.parent_key is not None:
            return resolved_without_satz.parent_key
    return fallback_root_key


def _without_satz_segments(key: str) -> str:
    return "/".join(part for part in key.split("/") if not part.startswith("Satz:"))


def _is_satz_context_target_lift(*, root_key: str, target_key: str) -> bool:
    if not any(part.startswith("Satz:") for part in target_key.split("/")):
        return False
    without_satz = "/".join(part for part in target_key.split("/") if not part.startswith("Satz:"))
    if without_satz == target_key:
        return False
    root_base = _base_key(root_key)
    target_base = _base_key(without_satz)
    return root_base == target_base or root_base.endswith(f"/{target_base}") or target_base.startswith(f"{root_base}/")


def _canonical_toc_entry_key(index: CanonicalIndex, op: CleanStep1Op) -> str | None:
    entry_identifiers = [
        path.leaf.identifier
        for path in [*op.affected_targets, *op.result_targets]
        if path.leaf.type == VisibleTargetSegmentType.TOC_ENTRY
    ]
    if len(entry_identifiers) != 1:
        return None
    identifier = entry_identifiers[0]
    matches = index.resolve_candidates_by_base_or_suffix(f"TOCEntry:{identifier}")
    return matches[0] if len(matches) == 1 else None


def _insert_children_parent_key(
    *,
    index: CanonicalIndex,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
) -> str | None:
    parent_keys: list[str] = []
    for path in op.result_targets:
        parent = _resolved_parent_key(index, path.key)
        if parent is not None and parent not in parent_keys:
            parent_keys.append(parent)
    if op.insert_anchor is not None:
        anchor_parent = _resolved_parent_key(index, op.insert_anchor.target.key)
        if anchor_parent is not None:
            parent_keys.append(anchor_parent)
    for key in preferred_target_keys:
        parent = _resolved_parent_key(index, key)
        if parent is not None and parent not in parent_keys:
            parent_keys.append(parent)
    return _deepest_compatible_key(parent_keys)


def _deepest_compatible_key(keys: list[str]) -> str | None:
    unique: list[str] = []
    for key in keys:
        if key not in unique:
            unique.append(key)
    if not unique:
        return None
    deepest = max(unique, key=lambda item: len(item.split("/")))
    if all(key == deepest or deepest.startswith(f"{key}/") or key.startswith(f"{deepest}/") for key in unique):
        return deepest
    return unique[0] if len(unique) == 1 else None


def _resolved_parent_key(index: CanonicalIndex, key: str) -> str | None:
    return index.resolve_parent_key(key)


def _preferred_target_keys_for_op(*, op: CleanStep1Op, preferred_target_keys: list[str]) -> list[str]:
    if not preferred_target_keys:
        return []
    if op.scope == OperationScope.TOC:
        toc_keys = [key for key in preferred_target_keys if key.startswith("TOC:")]
        if toc_keys:
            return toc_keys
    else:
        non_toc_keys = [key for key in preferred_target_keys if not key.startswith("TOC:")]
        if non_toc_keys:
            return non_toc_keys
    return preferred_target_keys


def _first_preferred_key(keys: list[str]) -> str | None:
    return keys[0] if keys else None


def _same_or_ancestor(ancestor: str, key: str) -> bool:
    return bool(ancestor) and (key == ancestor or key.startswith(f"{ancestor}/"))


def _common_key(keys: list[str]) -> str | None:
    if not keys:
        return None
    common = keys[0]
    for key in keys[1:]:
        common = _common_prefix_key(common, key)
        if not common:
            return None
    return common or None


def _common_prefix_key(left: str, right: str) -> str:
    left_parts = left.split("/")
    right_parts = right.split("/")
    out: list[str] = []
    for left_part, right_part in zip(left_parts, right_parts, strict=False):
        if left_part != right_part:
            break
        out.append(left_part)
    return "/".join(out)


def _first_path_key(paths) -> str | None:
    return paths[0].key if paths else None


def _leaf_type(key: str) -> str:
    return key.rsplit("/", 1)[-1].split(":", 1)[0]


def _rename_changes_structural_key(op: CleanStep1Op) -> bool:
    affected = _first_path_key(op.affected_targets)
    result = _first_path_key(op.result_targets)
    if not affected or not result:
        return False
    return _base_key(affected) != _base_key(result)


def _same_structural_child_list(left: _RootedOpRecord, right: _RootedOpRecord) -> bool:
    allowed = {
        CanonicalTransactionKind.CREATE_CHILD,
        CanonicalTransactionKind.EDIT_CHILDREN,
        CanonicalTransactionKind.REMOVE_NODE,
    }
    if {left.transaction_kind, right.transaction_kind} - allowed:
        return False
    if left.minimal_write_set.root_key != right.minimal_write_set.root_key:
        return False
    left_type = left.minimal_write_set.child_type
    right_type = right.minimal_write_set.child_type
    return left_type is None or right_type is None or left_type == right_type


def _structural_cascade_rebases_content(left: _RootedOpRecord, right: _RootedOpRecord) -> bool:
    return _rename_rebases_other(left, right) or _rename_rebases_other(right, left)


def _rename_rebases_other(rename_item: _RootedOpRecord, other: _RootedOpRecord) -> bool:
    if rename_item.transaction_kind != CanonicalTransactionKind.EDIT_CHILDREN:
        return False
    if rename_item.record.op.action != NormalizationAction.RENAME or not _rename_changes_structural_key(rename_item.record.op):
        return False
    if other.transaction_kind in {CanonicalTransactionKind.MANUAL_REVIEW, CanonicalTransactionKind.CREATE_CHILD}:
        return False
    rename_parent_key = rename_item.minimal_write_set.root_key
    other_parent_key = _parent_key(other.single_root_key) if other.single_root_key else other.minimal_write_set.root_key
    if rename_parent_key and other_parent_key and rename_parent_key != other_parent_key:
        return False
    source_key = rename_item.single_root_key or _first_path_key(rename_item.record.op.affected_targets)
    result_key = _first_path_key(rename_item.record.op.result_targets)
    if source_key is None and result_key is None:
        return False
    return any(
        _key_matches_cascade_endpoint(key, source_key)
        or _key_matches_cascade_endpoint(key, result_key)
        for key in other.dependency_keys
    )


def _key_matches_cascade_endpoint(key: str, endpoint: str | None) -> bool:
    if not key or not endpoint:
        return False
    key_parts = key.split("/")
    endpoint_parts = endpoint.split("/")
    if _base_key(key) == _base_key(endpoint):
        return True
    if _base_key(key).startswith(f"{_base_key(endpoint)}/"):
        return True
    max_length = min(len(key_parts), len(endpoint_parts))
    for length in range(max_length, 0, -1):
        endpoint_suffix = [_base_segment(part) for part in endpoint_parts[-length:]]
        key_prefix = [_base_segment(part) for part in key_parts[:length]]
        if endpoint_suffix == key_prefix:
            return True
    return False


def _target_key_source(*, op: CleanStep1Op, transaction_kind: CanonicalTransactionKind) -> str | None:
    if transaction_kind == CanonicalTransactionKind.CREATE_CHILD:
        if op.result_targets:
            return "result_target"
        return "preferred_target"
    if op.affected_targets:
        return "affected_target"
    if op.result_targets:
        return "result_target"
    return None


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


def _dedupe_dependencies(dependencies) -> tuple[CanonicalDependency, ...]:
    out: list[CanonicalDependency] = []
    seen: set[tuple[str, str, str, bool]] = set()
    for dependency in dependencies:
        key = (
            dependency.reason,
            dependency.before_op_id,
            dependency.after_op_id,
            dependency.grouped,
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(dependency)
    return tuple(out)


class _UnionFind:
    def __init__(self, values: range) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        self.parent[self.find(right)] = self.find(left)

    def components(self) -> list[list[int]]:
        grouped: dict[int, list[int]] = {}
        for value in self.parent:
            grouped.setdefault(self.find(value), []).append(value)
        return list(grouped.values())


def _ordered_components(*, union: _UnionFind, order_edges: list[tuple[int, int, str]]) -> list[list[int]]:
    components = union.components()
    component_by_member = {
        member: component_index
        for component_index, members in enumerate(components)
        for member in members
    }
    outgoing: dict[int, set[int]] = {index: set() for index in range(len(components))}
    incoming_count: dict[int, int] = {index: 0 for index in range(len(components))}
    for before_member, after_member, _reason in order_edges:
        before = component_by_member[before_member]
        after = component_by_member[after_member]
        if before == after or after in outgoing[before]:
            continue
        outgoing[before].add(after)
        incoming_count[after] += 1
    ready = [index for index in range(len(components)) if incoming_count[index] == 0]
    ordered: list[int] = []
    while ready:
        current = ready.pop(0)
        ordered.append(current)
        for after in sorted(outgoing[current]):
            incoming_count[after] -= 1
            if incoming_count[after] == 0:
                ready.append(after)
    if len(ordered) != len(components):
        return components
    return [components[index] for index in ordered]
