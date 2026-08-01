from __future__ import annotations

import copy
from collections import OrderedDict
from enum import StrEnum
from typing import Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field

from mv_law.consolidated.elements import LawElementDifference


class CanonicalContentKind(StrEnum):
    TEXT = "text"
    CHILD = "child"


class CanonicalContentPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: CanonicalContentKind = CanonicalContentKind.TEXT
    text: str | None = None
    child_key: str | None = None


class CanonicalNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_type: str = Field(min_length=1)
    identifier: str = Field(min_length=1)
    key: str = Field(min_length=1)
    title: str | None = None
    text: str | None = None
    own_text: str | None = None
    content: list[CanonicalContentPart] = Field(default_factory=list)
    children: list["CanonicalNode"] = Field(default_factory=list)

    @property
    def segment(self) -> str:
        return self.key.rsplit("/", 1)[-1]

    @property
    def parent_key(self) -> str | None:
        if "/" not in self.key:
            return None
        return self.key.rsplit("/", 1)[0]

    def direct_text(self) -> str:
        if self.own_text is not None:
            return self.own_text
        if self.content:
            return " ".join(
                part.text or ""
                for part in self.content
                if part.kind == CanonicalContentKind.TEXT and part.text
            ).strip()
        return self.text or ""

    def subtree_text(self) -> str:
        parts = [self.text or "", *(child.subtree_text() for child in self.children)]
        return " ".join(part for part in parts if part).strip()

    def replace_child_reference(self, *, old_key: str, new_key: str) -> None:
        self.content = _replace_child_reference(self.content, old_key=old_key, new_key=new_key)

    def remove_child_reference(self, child_key: str) -> None:
        self.content = _remove_child_reference(self.content, child_key)

    def insert_child_reference(
        self,
        child_key: str,
        *,
        anchor_key: str | None = None,
        relation: Literal["before", "after", "inside_start", "inside_end"] = "inside_end",
    ) -> None:
        self.content = _insert_child_reference(
            self.content,
            child_key,
            anchor_key=anchor_key,
            relation=relation,
        )


class CanonicalLawDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    law: str | None = None
    date: str | None = None
    nodes: list[CanonicalNode] = Field(default_factory=list)

    def copy_deep(self) -> "CanonicalLawDocument":
        return copy.deepcopy(self)

    def iter_nodes(self) -> Iterator[CanonicalNode]:
        def walk(nodes: list[CanonicalNode]) -> Iterator[CanonicalNode]:
            for node in nodes:
                yield node
                yield from walk(node.children)

        yield from walk(self.nodes)

    def key_index(self) -> dict[str, CanonicalNode]:
        return {node.key: node for node in self.iter_nodes()}

    def parent_index(self) -> dict[str, str | None]:
        out: dict[str, str | None] = {}

        def walk(nodes: list[CanonicalNode], parent_key: str | None) -> None:
            for node in nodes:
                out[node.key] = parent_key
                walk(node.children, node.key)

        walk(self.nodes, None)
        return out

    def find(self, key: str) -> CanonicalNode | None:
        return self.key_index().get(key)

    def parent_key(self, key: str) -> str | None:
        return self.parent_index().get(key)

    def find_parent_and_position(self, key: str) -> tuple[list[CanonicalNode], int] | None:
        if "/" not in key:
            siblings = self.nodes
        else:
            parent = self.find(key.rsplit("/", 1)[0])
            if parent is None:
                return None
            siblings = parent.children
        for index, node in enumerate(siblings):
            if node.key == key:
                return siblings, index
        return None

    def replace_node(self, key: str, replacement: CanonicalNode) -> bool:
        location = self.find_parent_and_position(key)
        if location is None:
            return False
        siblings, index = location
        siblings[index] = replacement
        parent_key = key.rsplit("/", 1)[0] if "/" in key else None
        if parent_key is not None:
            parent = self.find(parent_key)
            if parent is not None:
                parent.replace_child_reference(old_key=key, new_key=replacement.key)
        return True

    def delete_node(self, key: str) -> bool:
        location = self.find_parent_and_position(key)
        if location is None:
            return False
        siblings, index = location
        del siblings[index]
        parent_key = key.rsplit("/", 1)[0] if "/" in key else None
        if parent_key is not None:
            parent = self.find(parent_key)
            if parent is not None:
                parent.remove_child_reference(key)
        return True

    def insert_node(
        self,
        node: CanonicalNode,
        *,
        parent_key: str | None,
        anchor_key: str | None = None,
        relation: Literal["before", "after", "inside_start", "inside_end"] = "inside_end",
    ) -> bool:
        if parent_key is None:
            siblings = self.nodes
        else:
            parent = self.find(parent_key)
            if parent is None:
                return False
            siblings = parent.children

        if anchor_key:
            if relation in {"inside_start", "inside_end"}:
                anchor = self.find(anchor_key)
                if anchor is None:
                    return False
                target_children = anchor.children
                target_children.insert(0 if relation == "inside_start" else len(target_children), node)
                anchor.insert_child_reference(node.key, relation=relation)
                return True
            for index, sibling in enumerate(siblings):
                if sibling.key == anchor_key:
                    insert_at = index if relation == "before" else index + 1
                    siblings.insert(insert_at, node)
                    parent_key_for_anchor = anchor_key.rsplit("/", 1)[0] if "/" in anchor_key else None
                    parent = self.find(parent_key_for_anchor) if parent_key_for_anchor is not None else None
                    if parent is not None:
                        parent.insert_child_reference(node.key, anchor_key=anchor_key, relation=relation)
                    return True
            return False

        siblings.append(node)
        if parent_key is not None:
            parent = self.find(parent_key)
            if parent is not None:
                parent.insert_child_reference(node.key, relation="inside_end")
        return True

    def difference(self, other: "CanonicalLawDocument") -> "OrderedDict[str, LawElementDifference]":
        diffs: "OrderedDict[str, LawElementDifference]" = OrderedDict()

        def mark_subtree(node: CanonicalNode, change: LawElementDifference) -> None:
            diffs[node.key] = change
            for child in node.children:
                mark_subtree(child, change)

        def direct_changed(left: CanonicalNode, right: CanonicalNode) -> bool:
            if left.node_type != right.node_type:
                return True
            if _base_segment(left.segment) != _base_segment(right.segment):
                return True
            if (left.title or "") != (right.title or ""):
                return True
            if left.direct_text() != right.direct_text():
                return True
            return False

        def compare(left: CanonicalNode | None, right: CanonicalNode | None, key: str) -> bool:
            if left is None and right is None:
                return False
            if left is None:
                assert right is not None
                mark_subtree(right, LawElementDifference.ADDED)
                return True
            if right is None:
                mark_subtree(left, LawElementDifference.REMOVED)
                return True

            subtree_changed = False
            left_children = {child.segment: child for child in left.children}
            right_children = {child.segment: child for child in right.children}
            child_segments = _ordered_union([child.segment for child in left.children], [child.segment for child in right.children])
            for segment in child_segments:
                child_key = f"{key}/{segment}"
                if compare(left_children.get(segment), right_children.get(segment), child_key):
                    subtree_changed = True

            if direct_changed(left, right):
                diffs[key] = LawElementDifference.MODIFIED_DIRECTLY
                return True
            if subtree_changed:
                diffs[key] = LawElementDifference.MODIFIED_INDIRECTLY
                return True
            return False

        left_roots = {node.segment: node for node in self.nodes}
        right_roots = {node.segment: node for node in other.nodes}
        for segment in _ordered_union([node.segment for node in self.nodes], [node.segment for node in other.nodes]):
            compare(left_roots.get(segment), right_roots.get(segment), segment)
        return diffs


def _base_segment(segment: str) -> str:
    head, sep, suffix = segment.rpartition("#")
    if sep and suffix.isdigit():
        return head
    return segment


def _ordered_union(left: list[str], right: list[str]) -> list[str]:
    out: list[str] = []
    for item in left + right:
        if item not in out:
            out.append(item)
    return out


def text_part(text: str) -> CanonicalContentPart:
    return CanonicalContentPart(kind=CanonicalContentKind.TEXT, text=text)


def child_part(child_key: str) -> CanonicalContentPart:
    return CanonicalContentPart(kind=CanonicalContentKind.CHILD, child_key=child_key)


def _content_insert_index(
    content: list[CanonicalContentPart],
    *,
    anchor_key: str | None,
    relation: Literal["before", "after", "inside_start", "inside_end"],
) -> int:
    if anchor_key is None:
        return 0 if relation == "inside_start" else len(content)
    for index, part in enumerate(content):
        if part.kind == CanonicalContentKind.CHILD and part.child_key == anchor_key:
            return index if relation == "before" else index + 1
    return len(content)


def _replace_child_reference(
    content: list[CanonicalContentPart],
    *,
    old_key: str,
    new_key: str,
) -> list[CanonicalContentPart]:
    return [
        part.model_copy(update={"child_key": new_key})
        if part.kind == CanonicalContentKind.CHILD and part.child_key == old_key
        else part
        for part in content
    ]


def _remove_child_reference(
    content: list[CanonicalContentPart],
    child_key: str,
) -> list[CanonicalContentPart]:
    return [
        part
        for part in content
        if not (part.kind == CanonicalContentKind.CHILD and part.child_key == child_key)
    ]


def _insert_child_reference(
    content: list[CanonicalContentPart],
    child_key: str,
    *,
    anchor_key: str | None = None,
    relation: Literal["before", "after", "inside_start", "inside_end"] = "inside_end",
) -> list[CanonicalContentPart]:
    if any(part.kind == CanonicalContentKind.CHILD and part.child_key == child_key for part in content):
        return content
    index = _content_insert_index(content, anchor_key=anchor_key, relation=relation)
    return content[:index] + [child_part(child_key)] + content[index:]
