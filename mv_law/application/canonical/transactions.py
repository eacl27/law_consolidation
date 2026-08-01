from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from mv_law.application.contracts import CleanStep1Op


class CanonicalTransactionKind(StrEnum):
    REPLACE_NODE = "replace_node"
    CREATE_CHILD = "create_child"
    REMOVE_NODE = "remove_node"
    EDIT_CHILDREN = "edit_children"
    REPLACE_SUBTREE = "replace_subtree"
    MANUAL_REVIEW = "manual_review"


@dataclass(frozen=True)
class CanonicalWriteSet:
    kind: str
    root_key: str
    child_type: str | None = None

    def to_debug(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "root_key": self.root_key,
            "child_type": self.child_type,
        }


@dataclass(frozen=True)
class CanonicalDependency:
    reason: str
    before_op_id: str
    after_op_id: str
    grouped: bool

    def to_debug(self) -> dict[str, object]:
        return {
            "reason": self.reason,
            "before_op_id": self.before_op_id,
            "after_op_id": self.after_op_id,
            "grouped": self.grouped,
        }


@dataclass(frozen=True)
class CanonicalOpRecord:
    op: CleanStep1Op
    source_key: tuple[str | None, str] | None
    preferred_target_keys: list[str]


@dataclass(frozen=True)
class CanonicalTransaction:
    transaction_id: str
    ops: tuple[CleanStep1Op, ...]
    source_keys: tuple[tuple[str | None, str], ...]
    preferred_target_keys: list[str]
    rewrite_root_key: str | None
    kind: CanonicalTransactionKind
    write_set: CanonicalWriteSet
    dependencies: tuple[CanonicalDependency, ...] = ()
    lift_reason: str | None = None
    debug: dict[str, Any] = field(default_factory=dict)

    @property
    def batch_id(self) -> str:
        return self.transaction_id

    @property
    def transaction_kind(self) -> str:
        return self.kind.value

    @property
    def minimal_write_set(self) -> dict[str, object]:
        return self.write_set.to_debug()

    @property
    def dependency_reasons(self) -> tuple[str, ...]:
        return tuple(sorted({dependency.reason for dependency in self.dependencies}))

    def planner_debug(self) -> dict[str, object]:
        grouped = [dependency.to_debug() for dependency in self.dependencies if dependency.grouped]
        ordering = [dependency.to_debug() for dependency in self.dependencies if not dependency.grouped]
        return {
            "transaction_kind": self.kind.value,
            "minimal_write_set": self.write_set.to_debug(),
            "dependency_reasons": list(self.dependency_reasons),
            "dependencies": [dependency.to_debug() for dependency in self.dependencies],
            "grouped_dependencies": grouped,
            "ordering_dependencies": ordering,
            "lift_reason": self.lift_reason,
            "component_op_ids": [op.op_id for op in self.ops],
            **self.debug,
        }
