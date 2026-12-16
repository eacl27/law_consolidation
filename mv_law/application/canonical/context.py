from __future__ import annotations

from dataclasses import dataclass

from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.models import (
    CanonicalContentKind,
    CanonicalLawDocument,
    CanonicalNode,
)
from mv_law.application.canonical.renderer import CanonicalPromptRenderer, CanonicalPromptView
from mv_law.application.contracts import CleanStep1Op, NormalizationAction, OperationScope


@dataclass(frozen=True)
class CanonicalTargetLift:
    source_key: str
    lifted_to_key: str
    candidate_keys: tuple[str, ...]


@dataclass(frozen=True)
class CanonicalContextSelection:
    view: CanonicalPromptView
    selected_keys: tuple[str, ...]
    rewrite_root_key: str | None = None
    missing_keys: tuple[str, ...] = ()
    ambiguous_target_keys: tuple[str, ...] = ()
    lifted_targets: tuple[CanonicalTargetLift, ...] = ()


class CanonicalContextSelector:
    """Build local canonical prompt views for one Step1 operation."""

    def __init__(self, *, renderer: CanonicalPromptRenderer | None = None) -> None:
        self._renderer = renderer or CanonicalPromptRenderer(include_refs=False)

    def select(
        self,
        *,
        document: CanonicalLawDocument,
        op: CleanStep1Op,
        preferred_target_keys: list[str] | None = None,
        rewrite_root_key_override: str | None = None,
        index: CanonicalIndex | None = None,
    ) -> CanonicalContextSelection:
        preferred_target_keys = preferred_target_keys or []
        index = index or CanonicalIndex(document)
        seed_result, derived_rewrite_root_key = resolve_operation_targets(
            index, op, preferred_target_keys=preferred_target_keys
        )
        seed_keys = seed_result.seed_keys
        rewrite_root_key = derived_rewrite_root_key
        if rewrite_root_key_override:
            resolved_override = index.resolve_key(rewrite_root_key_override)
            override_key = resolved_override.canonical_key
            # A transaction override may join several exact targets at their
            # common root.  For a single narrower target, however, a broader
            # stale override must not turn an Absatz edit into a whole-§ rewrite.
            if derived_rewrite_root_key is None or override_key == derived_rewrite_root_key:
                rewrite_root_key = override_key
        include_keys = _context_keys(index, seed_keys=seed_keys, deep=op.action == NormalizationAction.RECAST)
        if not include_keys:
            include_keys = set(seed_keys)
        pruned = _prune_document(document, include_keys)
        view = self._renderer.render_document(pruned)
        return CanonicalContextSelection(
            view=view,
            selected_keys=tuple(sorted(seed_keys)),
            rewrite_root_key=rewrite_root_key,
            missing_keys=tuple(sorted(seed_result.missing_keys)),
            ambiguous_target_keys=tuple(sorted(seed_result.ambiguous_target_keys)),
            lifted_targets=tuple(seed_result.lifted_targets),
        )


@dataclass(frozen=True)
class _SeedResult:
    seed_keys: set[str]
    missing_keys: set[str]
    ambiguous_target_keys: set[str]
    lifted_targets: list[CanonicalTargetLift]


def resolve_operation_targets(
    index: CanonicalIndex,
    op: CleanStep1Op,
    *,
    preferred_target_keys: list[str],
) -> tuple[_SeedResult, str | None]:
    """Resolve the targets and rewrite root without building a model prompt."""
    op_seeds: set[str] = set()
    preferred_seeds: set[str] = set()
    missing: set[str] = set()
    ambiguous: set[str] = set()
    lifted: list[CanonicalTargetLift] = []
    for key in preferred_target_keys:
        resolved = index.resolve_key(key)
        if resolved.canonical_key is not None:
            preferred_seeds.add(resolved.canonical_key)
        elif resolved.parent_key is not None:
            preferred_seeds.add(resolved.parent_key)
            missing.add(key)
        elif key:
            missing.add(key)

    for path in [*op.affected_targets, *op.result_targets]:
        resolved = _resolve_context_key(index, path.key)
        op_seeds.update(resolved.seed_keys)
        missing.update(resolved.missing_keys)
        ambiguous.update(resolved.ambiguous_target_keys)
        lifted.extend(resolved.lifted_targets)

    if op.insert_anchor is not None:
        resolved = _resolve_context_key(index, op.insert_anchor.target.key)
        op_seeds.update(resolved.seed_keys)
        missing.update(resolved.missing_keys)
        ambiguous.update(resolved.ambiguous_target_keys)
        lifted.extend(resolved.lifted_targets)

    if op_seeds:
        preferred_seeds = {
            preferred
            for preferred in preferred_seeds
            if any(_keys_overlap(preferred, op_seed) for op_seed in op_seeds)
        }
    seeds = _drop_ancestor_seed_keys(op_seeds | preferred_seeds)
    root = _rewrite_root_key(index, op=op, preferred_target_keys=preferred_target_keys, seed_keys=seeds)
    return _SeedResult(seeds, missing, ambiguous, lifted), root


def _resolve_context_key(index: CanonicalIndex, source_key: str) -> _SeedResult:
    resolved = index.resolve_key(source_key)
    if resolved.canonical_key is not None:
        return _SeedResult({resolved.canonical_key}, set(), set(), [])

    candidates = _suffix_candidates(index, source_key)
    if len(candidates) == 1:
        return _SeedResult({candidates[0]}, set(), set(), [])
    if len(candidates) > 1:
        parent_key = source_key
        while "/" in parent_key:
            parent_key = parent_key.rsplit("/", 1)[0]
            parent_candidates = _suffix_candidates(index, parent_key)
            if len(parent_candidates) == 1:
                lifted_to = parent_candidates[0]
                return _SeedResult(
                    {lifted_to},
                    set(),
                    {source_key},
                    [
                        CanonicalTargetLift(
                            source_key=source_key,
                            lifted_to_key=lifted_to,
                            candidate_keys=tuple(candidates),
                        )
                    ],
                )
        return _SeedResult(set(), {source_key}, {source_key}, [])

    parent_key = source_key
    while "/" in parent_key:
        parent_key = parent_key.rsplit("/", 1)[0]
        parent_candidates = _suffix_candidates(index, parent_key)
        if len(parent_candidates) == 1:
            return _SeedResult({parent_candidates[0]}, {source_key}, set(), [])
        if len(parent_candidates) > 1:
            return _SeedResult(set(), {source_key}, {source_key}, [])
    if resolved.parent_key is not None:
        return _SeedResult({resolved.parent_key}, {source_key}, set(), [])
    return _SeedResult(set(), {source_key}, set(), [])


def _suffix_candidates(index: CanonicalIndex, source_key: str) -> list[str]:
    return index.resolve_candidates_by_base_or_suffix(source_key)


def _base_key(key: str) -> str:
    return "/".join(_base_segment(_canonical_letter_depth_segment(part)) for part in key.split("/"))


def _base_segment(segment: str) -> str:
    head, sep, suffix = segment.rpartition("#")
    if sep and suffix.isdigit():
        return head
    return segment


def _canonical_letter_depth_segment(segment: str) -> str:
    node_type, sep, identifier = segment.partition(":")
    if not sep or node_type != "Buchstabe":
        return segment
    head, suffix_sep, suffix = identifier.rpartition("#")
    base_identifier = head if suffix_sep and suffix.isdigit() else identifier
    occurrence = f"#{suffix}" if suffix_sep and suffix.isdigit() else ""
    if base_identifier.isalpha() and len(base_identifier) == 2:
        return f"Doppelbuchstabe:{base_identifier}{occurrence}"
    if base_identifier.isalpha() and len(base_identifier) == 3:
        return f"Dreifachbuchstabe:{base_identifier}{occurrence}"
    return segment


def _rewrite_root_key(
    index: CanonicalIndex,
    *,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
    seed_keys: set[str],
) -> str | None:
    exact_op_keys = _uniquely_resolved_existing_op_target_keys(index, op)
    if exact_op_keys:
        return _deepest_common_existing_key(index, exact_op_keys)

    if op.action == NormalizationAction.ADD and op.scope in {OperationScope.STRUCTURE, OperationScope.TOC}:
        insert_parent = _insert_rewrite_parent(index, op)
        if insert_parent is not None:
            return insert_parent
        result_parent = _result_parent_for_add(index, op)
        preferred_parent = _preferred_parent_for_add(index, preferred_target_keys=preferred_target_keys)
        add_parent = _narrower_comparable_key(result_parent, preferred_parent)
        if add_parent is not None:
            return add_parent

    exact_preferred = _op_matching_preferred_keys(index, op=op, preferred_target_keys=preferred_target_keys)
    if exact_preferred:
        return _deepest_common_existing_key(index, exact_preferred)

    op_existing_keys = _resolved_op_target_keys(index, op)
    if op_existing_keys:
        return _deepest_common_existing_key(index, op_existing_keys)

    if seed_keys:
        return _deepest_common_existing_key(index, sorted(seed_keys))
    return None


def _op_matching_preferred_keys(
    index: CanonicalIndex,
    *,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
) -> list[str]:
    exact_preferred = []
    for key in preferred_target_keys:
        resolved = index.resolve_key(key)
        if resolved.canonical_key is not None:
            exact_preferred.append(resolved.canonical_key)
    if not exact_preferred:
        return []

    op_keys = _resolved_op_target_keys(index, op)
    if not op_keys:
        return exact_preferred
    matching = [
        preferred
        for preferred in exact_preferred
        if any(_base_key(preferred) == _base_key(op_key) for op_key in op_keys)
    ]
    return matching or exact_preferred


def _resolved_op_target_keys(index: CanonicalIndex, op: CleanStep1Op) -> list[str]:
    keys: list[str] = []
    for path in [*op.affected_targets, *op.result_targets]:
        resolved = _resolve_context_key(index, path.key)
        for key in sorted(resolved.seed_keys):
            if key not in keys:
                keys.append(key)
    return keys


def _uniquely_resolved_existing_op_target_keys(
    index: CanonicalIndex,
    op: CleanStep1Op,
) -> list[str]:
    keys: list[str] = []
    for path in [*op.affected_targets, *op.result_targets]:
        resolved = index.resolve_key(path.key)
        if resolved.canonical_key is not None and resolved.canonical_key not in keys:
            keys.append(resolved.canonical_key)
    return keys


def _insert_rewrite_parent(index: CanonicalIndex, op: CleanStep1Op) -> str | None:
    if op.insert_anchor is None:
        return None
    resolved = index.resolve_key(op.insert_anchor.target.key)
    anchor_key = resolved.canonical_key or resolved.parent_key
    if anchor_key is None:
        return None
    if op.insert_anchor.relation in {"before", "after"}:
        return index.parent_key(anchor_key)
    return anchor_key


def _preferred_parent_for_add(
    index: CanonicalIndex,
    *,
    preferred_target_keys: list[str],
) -> str | None:
    parents: list[str] = []
    for key in preferred_target_keys:
        resolved = index.resolve_key(key)
        if resolved.canonical_key is None:
            continue
        parent = index.parent_key(resolved.canonical_key) or resolved.canonical_key
        if parent not in parents:
            parents.append(parent)
    if not parents:
        return None
    return _deepest_common_existing_key(index, parents)


def _result_parent_for_add(index: CanonicalIndex, op: CleanStep1Op) -> str | None:
    parents: list[str] = []
    for path in op.result_targets:
        resolved = index.resolve_key(path.key)
        parent = resolved.parent_key
        if resolved.canonical_key is not None:
            parent = index.parent_key(resolved.canonical_key)
        elif parent is None:
            projected = index.project_unique_key(path.key)
            if projected is not None:
                projected_parent = projected.rsplit("/", 1)[0] if "/" in projected else None
                if projected_parent in index.nodes:
                    parent = projected_parent
        if parent is not None and parent not in parents:
            parents.append(parent)
    if not parents:
        return None
    return _deepest_common_existing_key(index, parents)


def _drop_ancestor_seed_keys(seed_keys: set[str]) -> set[str]:
    if len(seed_keys) <= 1:
        return seed_keys
    return {
        key
        for key in seed_keys
        if not any(other != key and other.startswith(f"{key}/") for other in seed_keys)
    }


def _deepest_common_existing_key(index: CanonicalIndex, keys: list[str]) -> str | None:
    if not keys:
        return None
    common = keys[0]
    for key in keys[1:]:
        common = _common_prefix_key(common, key)
        if not common:
            return None
    while common and common not in index.nodes:
        common = common.rsplit("/", 1)[0] if "/" in common else ""
    return common or None


def _common_prefix_key(left: str, right: str) -> str:
    left_parts = left.split("/")
    right_parts = right.split("/")
    common = []
    for left_part, right_part in zip(left_parts, right_parts, strict=False):
        if left_part != right_part:
            break
        common.append(left_part)
    return "/".join(common)


def _keys_overlap(left: str, right: str) -> bool:
    left_base = _base_key(left)
    right_base = _base_key(right)
    return (
        left_base == right_base
        or left_base.startswith(f"{right_base}/")
        or right_base.startswith(f"{left_base}/")
    )


def _narrower_comparable_key(left: str | None, right: str | None) -> str | None:
    if left is None:
        return right
    if right is None:
        return left
    if left == right or left.startswith(f"{right}/"):
        return left
    if right.startswith(f"{left}/"):
        return right
    return left


def _context_keys(
    index: CanonicalIndex,
    *,
    seed_keys: set[str],
    deep: bool,
) -> set[str]:
    include: set[str] = set()
    for key in seed_keys:
        node = index.find(key)
        if node is None:
            continue
        include.add(key)
        include.update(_ancestor_keys(key))
        include.update(child.key for child in node.children)
        if deep:
            include.update(descendant.key for child in node.children for descendant in _walk(child))
    return include


def _ancestor_keys(key: str) -> list[str]:
    ancestors: list[str] = []
    current = key
    while "/" in current:
        current = current.rsplit("/", 1)[0]
        ancestors.append(current)
    return ancestors


def _walk(node: CanonicalNode) -> list[CanonicalNode]:
    nodes = [node]
    for child in node.children:
        nodes.extend(_walk(child))
    return nodes


def _prune_document(document: CanonicalLawDocument, include_keys: set[str]) -> CanonicalLawDocument:
    return CanonicalLawDocument(
        law=document.law,
        date=document.date,
        nodes=[
            pruned
            for node in document.nodes
            if (pruned := _prune_node(node, include_keys)) is not None
        ],
    )


def _prune_node(node: CanonicalNode, include_keys: set[str]) -> CanonicalNode | None:
    children = [
        pruned
        for child in node.children
        if (pruned := _prune_node(child, include_keys)) is not None
    ]
    if node.key not in include_keys and not children:
        return None
    child_keys = {child.key for child in children}
    content = [
        part
        for part in node.content
        if part.kind != CanonicalContentKind.CHILD or part.child_key in child_keys
    ]
    # The renderer reads this view. Copying the original descendants here
    # would immediately discard them in favor of the pruned children.
    return node.model_copy(
        update={
            "children": children,
            "content": content,
        },
    )


__all__ = ["CanonicalContextSelection", "CanonicalContextSelector", "CanonicalTargetLift"]
