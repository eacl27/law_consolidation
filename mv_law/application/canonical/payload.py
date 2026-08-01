from __future__ import annotations

import copy
from dataclasses import dataclass, field
import re
from typing import Literal

from lxml import etree
from pydantic import BaseModel, ConfigDict, Field

from mv_law.application.canonical.models import (
    CanonicalContentPart,
    CanonicalContentKind,
    CanonicalLawDocument,
    CanonicalNode,
    child_part,
    text_part,
)


CanonicalPayloadNodeType = Literal[
    "section",
    "norm",
    "absatz",
    "num",
    "buchstabe",
    "doppelbuchstabe",
    "dreifachbuchstabe",
    "heading",
    "entry",
]


class CanonicalPayloadNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: CanonicalPayloadNodeType
    id: str = Field(min_length=1, max_length=256)
    occurrence: int | None = Field(default=None, ge=2)
    title: str | None = Field(default=None, max_length=2_000)
    text: str | None = Field(default=None, max_length=24_000)
    children: list["CanonicalPayloadNode"] = Field(
        default_factory=list,
        max_length=64,
    )


class CanonicalPayloadAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["update", "rename", "delete", "insert", "replace", "recast"]
    target_ref: str | None = None
    parent_ref: str | None = None
    anchor_ref: str | None = None
    relation: Literal["before", "after", "inside_start", "inside_end"] = "inside_end"
    text: str | None = Field(default=None, max_length=24_000)
    title: str | None = Field(default=None, max_length=2_000)
    node: CanonicalPayloadNode | None = None
    reason: str = Field(default="", max_length=640)


class CanonicalMaterializationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["apply", "not_applicable", "needs_review"]
    rewrite_root_ref: str | None = Field(default=None, max_length=64)
    xml: str | None = Field(default=None, max_length=24_000)
    actions: list[CanonicalPayloadAction] = Field(default_factory=list, max_length=16)
    reason: str = Field(default="", max_length=1_000)

    def payload_actions(self) -> list[CanonicalPayloadAction]:
        if self.decision != "apply":
            return []
        return self.actions

    def has_rewrite(self) -> bool:
        return self.decision == "apply" and bool(self.xml)


@dataclass
class CanonicalPayloadValidationIssue:
    code: str
    message: str
    action_index: int | None = None


@dataclass
class CanonicalPayloadValidationResult:
    ok: bool
    issues: list[CanonicalPayloadValidationIssue] = field(default_factory=list)


@dataclass
class CanonicalPayloadApplyResult:
    status: str
    changed_keys: list[str] = field(default_factory=list)
    issues: list[CanonicalPayloadValidationIssue] = field(default_factory=list)
    repairs: list[dict[str, str | None]] = field(default_factory=list)


@dataclass(frozen=True)
class CanonicalRewriteSafetyPolicy:
    preserve_descendants: bool = True
    allow_descendant_changes: bool = False
    require_reflect_pass: bool = False
    reason: str = "normal_update"

    def to_debug(self) -> dict[str, object]:
        return {
            "preserve_descendants": self.preserve_descendants,
            "allow_descendant_changes": self.allow_descendant_changes,
            "require_reflect_pass": self.require_reflect_pass,
            "reason": self.reason,
        }


class CanonicalPayloadValidator:
    def __init__(self, *, document: CanonicalLawDocument, ref_to_key: dict[str, str]) -> None:
        self.document = document
        self.ref_to_key = ref_to_key

    def validate(self, actions: list[CanonicalPayloadAction]) -> CanonicalPayloadValidationResult:
        issues: list[CanonicalPayloadValidationIssue] = []
        for index, action in enumerate(actions):
            issues.extend(self._validate_action(action, index=index))
        return CanonicalPayloadValidationResult(ok=not issues, issues=issues)

    def _validate_action(self, action: CanonicalPayloadAction, *, index: int) -> list[CanonicalPayloadValidationIssue]:
        issues: list[CanonicalPayloadValidationIssue] = []
        if action.action in {"update", "rename", "delete", "replace", "recast"} and not action.target_ref:
            issues.append(_issue("missing_target_ref", "Action requires target_ref.", index))
        if action.action in {"insert"} and not (action.parent_ref or action.anchor_ref):
            issues.append(_issue("missing_insert_location", "Insert requires parent_ref or anchor_ref.", index))
        for ref in [action.target_ref, action.parent_ref, action.anchor_ref]:
            if ref is not None and ref not in self.ref_to_key:
                issues.append(_issue("unknown_ref", f"Unknown canonical prompt ref {ref!r}.", index))
        if action.action in {"insert", "replace", "recast"} and action.node is None:
            issues.append(_issue("missing_node_payload", f"{action.action} requires node payload.", index))
        if action.node is not None:
            parent_key = self._parent_key_for_action(action)
            issues.extend(_validate_payload_node(action.node, parent_type=self._node_type(parent_key), index=index))
        return issues

    def _parent_key_for_action(self, action: CanonicalPayloadAction) -> str | None:
        if action.parent_ref is not None:
            return self.ref_to_key.get(action.parent_ref)
        if action.anchor_ref is not None:
            anchor_key = self.ref_to_key.get(action.anchor_ref)
            if anchor_key is not None and action.relation in {"before", "after"}:
                return self.document.parent_key(anchor_key)
            return anchor_key
        if action.target_ref is not None:
            target_key = self.ref_to_key.get(action.target_ref)
            if action.action in {"replace", "recast"}:
                return self.document.parent_key(target_key or "")
            return target_key
        return None

    def _node_type(self, key: str | None) -> str | None:
        if key is None:
            return None
        node = self.document.find(key)
        return None if node is None else _payload_type_for_node_type(node.node_type)


class CanonicalPayloadApplier:
    def __init__(self, *, document: CanonicalLawDocument, ref_to_key: dict[str, str]) -> None:
        self.document = document
        self.ref_to_key = ref_to_key

    def apply(self, actions: list[CanonicalPayloadAction]) -> CanonicalPayloadApplyResult:
        validation = CanonicalPayloadValidator(document=self.document, ref_to_key=self.ref_to_key).validate(actions)
        if not validation.ok:
            return CanonicalPayloadApplyResult(status="validation_failed", issues=validation.issues)

        changed: list[str] = []
        for action in actions:
            if action.action == "delete":
                key = self._key(action.target_ref)
                if key and self.document.delete_node(key):
                    changed.append(key)
                continue
            if action.action in {"update", "rename"}:
                key = self._key(action.target_ref)
                node = self.document.find(key or "")
                if node is None:
                    continue
                if action.text is not None:
                    node.text = action.text
                    node.own_text = action.text
                    node.content = [text_part(action.text)] if action.text else []
                if action.title is not None:
                    node.title = action.title
                changed.append(node.key)
                continue
            if action.action in {"replace", "recast"} and action.node is not None:
                target_key = self._key(action.target_ref)
                parent_key = self.document.parent_key(target_key or "")
                replacement = _payload_node_to_canonical(action.node, parent_key=parent_key)
                if target_key and self.document.replace_node(target_key, replacement):
                    changed.extend([target_key, replacement.key])
                continue
            if action.action == "insert" and action.node is not None:
                parent_key = self._key(action.parent_ref)
                anchor_key = self._key(action.anchor_ref)
                if parent_key is None and anchor_key is not None:
                    parent_key = self.document.parent_key(anchor_key) if action.relation in {"before", "after"} else anchor_key
                node = _payload_node_to_canonical(action.node, parent_key=parent_key)
                if self.document.insert_node(
                    node,
                    parent_key=parent_key,
                    anchor_key=anchor_key,
                    relation=action.relation,
                ):
                    changed.append(node.key)
        return CanonicalPayloadApplyResult(status="applied", changed_keys=changed)

    def _key(self, ref: str | None) -> str | None:
        return self.ref_to_key.get(ref or "")


class CanonicalXmlRewriteApplier:
    def __init__(
        self,
        *,
        document: CanonicalLawDocument,
        ref_to_key: dict[str, str],
        operation_action: str | None = None,
        operation_scope: str | None = None,
        expected_target_keys: set[str] | None = None,
        preserve_existing_descendants: bool = False,
        rewrite_safety_policy: CanonicalRewriteSafetyPolicy | None = None,
        llm_task_kind: str | None = None,
    ) -> None:
        self.document = document
        self.ref_to_key = ref_to_key
        self.operation_action = operation_action
        self.operation_scope = operation_scope
        self.expected_target_keys = expected_target_keys or set()
        self.auto_preserve_existing_descendants = preserve_existing_descendants
        self.rewrite_safety_policy = rewrite_safety_policy or CanonicalRewriteSafetyPolicy()
        self.llm_task_kind = llm_task_kind

    def apply(self, *, root_ref: str, xml: str) -> CanonicalPayloadApplyResult:
        root_key = self.ref_to_key.get(root_ref)
        if root_key is None:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("unknown_ref", f"Unknown rewrite root ref {root_ref!r}.")],
            )
        existing = self.document.find(root_key)
        if existing is None:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("unknown_root", f"Rewrite root {root_key!r} does not exist.")],
            )
        parsed = _parse_canonical_xml(xml)
        if parsed.issue is not None:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[parsed.issue],
                repairs=parsed.repairs,
            )
        element = parsed.element
        element, repairs = _select_rewrite_element(element, root_ref=root_ref, existing=existing)
        repairs = [*parsed.repairs, *repairs]
        try:
            replacement = _xml_element_to_canonical(element, expected_key=root_key)
        except ValueError as exc:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("invalid_canonical_xml", str(exc))],
                repairs=repairs,
            )
        if replacement.node_type != existing.node_type:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[
                    CanonicalPayloadValidationIssue(
                        "root_type_mismatch",
                        f"Expected root type {existing.node_type}, got {replacement.node_type}.",
                    )
                ],
                repairs=repairs,
            )
        if _base_segment(replacement.segment) != _base_segment(existing.segment):
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[
                    CanonicalPayloadValidationIssue(
                        "root_identifier_mismatch",
                        f"Expected root segment {existing.segment}, got {replacement.segment}.",
                    )
                ],
                repairs=repairs,
            )
        structural_issues = _validate_canonical_node_tree(replacement, parent_type=None)
        if structural_issues:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=structural_issues,
                repairs=repairs,
            )
        if (
            self.auto_preserve_existing_descendants
            and self.rewrite_safety_policy.preserve_descendants
            and _must_preserve_existing_descendants(
                operation_action=self.operation_action,
                operation_scope=self.operation_scope,
            )
        ):
            preserved = _preserve_existing_descendants(existing=existing, replacement=replacement)
            if preserved.repairs:
                replacement = preserved.node
                repairs = [*repairs, *preserved.repairs]
        semantic_issues = _validate_rewrite_semantics(
            existing=existing,
            replacement=replacement,
            operation_action=self.operation_action,
            operation_scope=self.operation_scope,
            expected_target_keys=self.expected_target_keys,
            llm_task_kind=self.llm_task_kind,
            rewrite_safety_policy=self.rewrite_safety_policy,
            validate_tree=False,
        )
        if semantic_issues:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=semantic_issues,
                repairs=repairs,
            )
        if not self.document.replace_node(root_key, replacement):
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("replace_failed", f"Could not replace {root_key!r}.")],
                repairs=repairs,
            )
        return CanonicalPayloadApplyResult(
            status="applied",
            changed_keys=[node.key for node in _iter_subtree(replacement)],
            repairs=repairs,
        )


class CanonicalXmlInsertApplier:
    def __init__(self, *, document: CanonicalLawDocument) -> None:
        self.document = document

    def apply(
        self,
        *,
        target_key: str,
        parent_key: str,
        xml: str,
        anchor_key: str | None = None,
        relation: Literal["before", "after", "inside_start", "inside_end"] = "inside_end",
        expected_target_keys: set[str] | None = None,
        llm_task_kind: str | None = None,
    ) -> CanonicalPayloadApplyResult:
        parent = self.document.find(parent_key)
        if parent is None:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("unknown_parent", f"Insert parent {parent_key!r} does not exist.")],
            )
        if self.document.find(target_key) is not None:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("insert_target_exists", f"Insert target {target_key!r} already exists.")],
            )
        parsed = _parse_canonical_xml(xml)
        if parsed.issue is not None:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[parsed.issue],
                repairs=parsed.repairs,
            )
        element = parsed.element
        if element is None:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("invalid_xml", "The XML parser did not return a root element.")],
                repairs=parsed.repairs,
            )
        root_contract_issues = _validate_created_root_contract(
            element=element,
            target_key=target_key,
            llm_task_kind=llm_task_kind,
        )
        if root_contract_issues:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=root_contract_issues,
                repairs=parsed.repairs,
            )
        try:
            node = _xml_element_to_canonical(element, expected_key=target_key)
        except ValueError as exc:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("invalid_canonical_xml", str(exc))],
                repairs=parsed.repairs,
            )
        parent_payload_type = _payload_type_for_node_type(parent.node_type)
        node_payload_type = _payload_type_for_node_type(node.node_type)
        if node_payload_type not in _ALLOWED_CHILDREN.get(parent_payload_type, set()):
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[
                    CanonicalPayloadValidationIssue(
                        "illegal_child_type",
                        f"{node_payload_type} is not allowed below {parent_payload_type}.",
                    )
                ],
            )
        semantic_issues = _validate_insert_semantics(
            parent=parent,
            node=node,
            target_key=target_key,
            expected_target_keys=expected_target_keys or set(),
            llm_task_kind=llm_task_kind,
        )
        if semantic_issues:
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=semantic_issues,
                repairs=parsed.repairs,
            )
        if not self.document.insert_node(
            node,
            parent_key=parent_key,
            anchor_key=anchor_key,
            relation=relation,
        ):
            return CanonicalPayloadApplyResult(
                status="validation_failed",
                issues=[CanonicalPayloadValidationIssue("insert_failed", f"Could not insert {target_key!r}.")],
            )
        return CanonicalPayloadApplyResult(
            status="applied",
            changed_keys=[item.key for item in _iter_subtree(node)],
            repairs=parsed.repairs,
        )


@dataclass
class _ParsedCanonicalXml:
    element: etree._Element | None
    repairs: list[dict[str, str | None]] = field(default_factory=list)
    issue: CanonicalPayloadValidationIssue | None = None


def _parse_canonical_xml(xml: str) -> _ParsedCanonicalXml:
    try:
        return _ParsedCanonicalXml(element=etree.fromstring(xml.encode("utf-8")))
    except etree.XMLSyntaxError as exc:
        message = str(exc)
        return _ParsedCanonicalXml(
            element=None,
            issue=CanonicalPayloadValidationIssue(
                "invalid_xml",
                (
                    "The XML is not well-formed. Close every opened element explicitly; "
                    f"parser error: {message}"
                ),
            ),
            repairs=[
                {
                    "code": "invalid_xml_rejected",
                    "error": message,
                }
            ],
        )


def _payload_node_to_canonical(node: CanonicalPayloadNode, *, parent_key: str | None) -> CanonicalNode:
    segment = _segment_for_payload_node(node)
    key = segment if parent_key is None else f"{parent_key}/{segment}"
    children = [_payload_node_to_canonical(child, parent_key=key) for child in node.children]
    content = []
    if node.text:
        content.append(text_part(node.text))
    content.extend(child_part(child.key) for child in children)
    return CanonicalNode(
        node_type=_node_type_for_payload_type(node.type),
        identifier=_identifier_with_occurrence(node.id, node.occurrence),
        key=key,
        title=node.title,
        text=node.text,
        own_text=node.text,
        content=content,
        children=children,
    )


def _xml_element_to_canonical(element: etree._Element, *, expected_key: str) -> CanonicalNode:
    node = _xml_element_to_node(element, parent_key=None)
    return _rekey_subtree(node, expected_key=expected_key)


def _select_rewrite_element(
    element: etree._Element,
    *,
    root_ref: str,
    existing: CanonicalNode,
) -> tuple[etree._Element, list[dict[str, str | None]]]:
    if _element_matches_existing_root(element, existing=existing):
        return element, []
    candidates = [
        candidate
        for candidate in element.iter()
        if candidate is not element
        and candidate.get("ref") == root_ref
        and _element_matches_existing_root(candidate, existing=existing)
    ]
    if len(candidates) == 1:
        repaired = candidates[0]
        return repaired, [
            {
                "code": "rewrite_root_unwrapped_by_ref",
                "from_tag": etree.QName(element).localname,
                "to_tag": etree.QName(repaired).localname,
                "ref": root_ref,
            }
        ]
    candidates = [
        candidate
        for candidate in element.iter()
        if candidate is not element and _element_matches_existing_root(candidate, existing=existing)
    ]
    if len(candidates) != 1:
        return element, []
    repaired = candidates[0]
    return repaired, [
        {
            "code": "rewrite_root_unwrapped_by_identifier",
            "from_tag": etree.QName(element).localname,
            "to_tag": etree.QName(repaired).localname,
            "ref": root_ref,
        }
    ]


def _element_matches_existing_root(element: etree._Element, *, existing: CanonicalNode) -> bool:
    tag = etree.QName(element).localname
    if _TAG_TO_NODE_TYPE.get(tag) != existing.node_type:
        return False
    identifier = (element.get("id") or "").strip()
    if tag in {"toc"}:
        identifier = identifier or "Inhaltsübersicht"
    if not identifier:
        return False
    occurrence_raw = (element.get("occurrence") or "").strip()
    occurrence = int(occurrence_raw) if occurrence_raw else None
    segment = f"{_TAG_TO_NODE_TYPE[tag]}:{_identifier_with_occurrence(identifier, occurrence)}"
    return _base_segment(segment) == _base_segment(existing.segment)


def _iter_subtree(node: CanonicalNode) -> list[CanonicalNode]:
    nodes = [node]
    for child in node.children:
        nodes.extend(_iter_subtree(child))
    return nodes


@dataclass(frozen=True)
class _PreservedDescendants:
    node: CanonicalNode
    repairs: list[dict[str, str | None]]


def _preserve_existing_descendants(*, existing: CanonicalNode, replacement: CanonicalNode) -> _PreservedDescendants:
    repairs: list[dict[str, str | None]] = []

    def merge(current_existing: CanonicalNode, current_replacement: CanonicalNode) -> CanonicalNode:
        existing_by_exact = {child.segment: child for child in current_existing.children}
        existing_by_base: dict[str, list[CanonicalNode]] = {}
        for child in current_existing.children:
            existing_by_base.setdefault(_base_segment(child.segment), []).append(child)
        replacement_exact_segments = {child.segment for child in current_replacement.children}
        merged_children: list[CanonicalNode] = []
        for child in current_replacement.children:
            existing_child = existing_by_exact.get(child.segment)
            if existing_child is None:
                base_matches = existing_by_base.get(_base_segment(child.segment), [])
                if len(base_matches) == 1:
                    existing_child = base_matches[0]
            merged_children.append(merge(existing_child, child) if existing_child is not None else child)
        for existing_child in current_existing.children:
            if existing_child.segment in replacement_exact_segments:
                continue
            merged_children.append(copy.deepcopy(existing_child))
            repairs.append(
                {
                    "code": "preserved_existing_descendant",
                    "key": existing_child.key,
                }
            )
        return current_replacement.model_copy(
            update={
                "children": merged_children,
                "content": _content_with_preserved_child_refs(current_replacement, merged_children),
            }
        )

    return _PreservedDescendants(node=merge(existing, replacement), repairs=repairs)


def _content_with_preserved_child_refs(
    replacement: CanonicalNode,
    children: list[CanonicalNode],
) -> list[CanonicalContentPart]:
    child_keys = {child.key for child in children}
    content = [
        part
        for part in replacement.content
        if part.kind != CanonicalContentKind.CHILD or part.child_key in child_keys
    ]
    referenced = {
        part.child_key
        for part in content
        if part.kind == CanonicalContentKind.CHILD and part.child_key is not None
    }
    for child in children:
        if child.key not in referenced:
            content.append(child_part(child.key))
    return content


def _xml_element_to_node(element: etree._Element, *, parent_key: str | None) -> CanonicalNode:
    tag = etree.QName(element).localname
    if tag not in _TAG_TO_NODE_TYPE:
        raise ValueError(f"Unsupported canonical XML tag: {tag}")
    identifier = (element.get("id") or "").strip()
    if tag in {"toc"}:
        identifier = identifier or "Inhaltsübersicht"
    if not identifier:
        raise ValueError(f"Canonical XML tag {tag} requires id.")
    occurrence_raw = (element.get("occurrence") or "").strip()
    occurrence = int(occurrence_raw) if occurrence_raw else None
    segment = f"{_TAG_TO_NODE_TYPE[tag]}:{_identifier_with_occurrence(identifier, occurrence)}"
    key = segment if parent_key is None else f"{parent_key}/{segment}"
    title = element.get("title")
    content = []
    children: list[CanonicalNode] = []
    text_parts: list[str] = []
    for child in element:
        child_tag = etree.QName(child).localname
        if child_tag == "text":
            text = "".join(child.itertext()).strip()
            if text:
                content.append(text_part(text))
                text_parts.append(text)
            continue
        child_node = _xml_element_to_node(child, parent_key=key)
        children.append(child_node)
        content.append(child_part(child_node.key))
    own_text = " ".join(text_parts).strip() or None
    return CanonicalNode(
        node_type=_TAG_TO_NODE_TYPE[tag],
        identifier=_identifier_with_occurrence(identifier, occurrence),
        key=key,
        title=title,
        text=own_text,
        own_text=own_text,
        content=content,
        children=children,
    )


def _validate_rewrite_semantics(
    *,
    existing: CanonicalNode,
    replacement: CanonicalNode,
    operation_action: str | None,
    operation_scope: str | None,
    expected_target_keys: set[str],
    llm_task_kind: str | None,
    rewrite_safety_policy: CanonicalRewriteSafetyPolicy,
    validate_tree: bool = True,
) -> list[CanonicalPayloadValidationIssue]:
    issues = _validate_canonical_node_tree(replacement, parent_type=None) if validate_tree else []
    issues.extend(
        _validate_rewrite_task_semantics(
            existing=existing,
            replacement=replacement,
            llm_task_kind=llm_task_kind,
            rewrite_safety_policy=rewrite_safety_policy,
        )
    )
    issues.extend(
        _validate_expected_direct_children(
            root_key=replacement.key,
            root=replacement,
            expected_target_keys=expected_target_keys,
        )
    )
    if rewrite_safety_policy.preserve_descendants and _must_preserve_existing_descendants(
        operation_action=operation_action,
        operation_scope=operation_scope,
    ):
        issues.extend(_validate_existing_descendants_preserved(existing=existing, replacement=replacement))
    return issues


def _validate_insert_semantics(
    *,
    parent: CanonicalNode,
    node: CanonicalNode,
    target_key: str,
    expected_target_keys: set[str],
    llm_task_kind: str | None,
) -> list[CanonicalPayloadValidationIssue]:
    issues = _validate_canonical_node_tree(
        node,
        parent_type=_payload_type_for_node_type(parent.node_type),
    )
    issues.extend(_validate_insert_task_semantics(node=node, target_key=target_key, llm_task_kind=llm_task_kind))
    issues.extend(
        _validate_expected_direct_children(
            root_key=target_key,
            root=node,
            expected_target_keys=expected_target_keys,
        )
    )
    issues.extend(
        _validate_invented_structural_wrappers(
            root_key=target_key,
            root=node,
            expected_target_keys=expected_target_keys,
        )
    )
    return issues


def _validate_rewrite_task_semantics(
    *,
    existing: CanonicalNode,
    replacement: CanonicalNode,
    llm_task_kind: str | None,
    rewrite_safety_policy: CanonicalRewriteSafetyPolicy,
) -> list[CanonicalPayloadValidationIssue]:
    if llm_task_kind == "update_title":
        return _validate_title_update(existing=existing, replacement=replacement)
    if llm_task_kind == "update_text":
        return _validate_text_update(
            existing=existing,
            replacement=replacement,
            allow_descendant_changes=rewrite_safety_policy.allow_descendant_changes,
        )
    if llm_task_kind == "update_toc_entry":
        return _validate_toc_entry_update(replacement)
    return []


def _validate_insert_task_semantics(
    *,
    node: CanonicalNode,
    target_key: str,
    llm_task_kind: str | None,
) -> list[CanonicalPayloadValidationIssue]:
    expected_node_type = target_key.rsplit("/", 1)[-1].split(":", 1)[0]
    if llm_task_kind == "create_toc_entry":
        issues = _validate_created_root_type(node=node, expected_node_type="TOCEntry")
        if not node.title and not node.own_text:
            issues.append(
                CanonicalPayloadValidationIssue(
                    "empty_toc_entry",
                    "A created TOC entry must contain a title or text.",
                )
            )
        return issues
    if llm_task_kind == "create_child":
        return _validate_created_root_type(node=node, expected_node_type=expected_node_type)
    return []


def _validate_created_root_contract(
    *,
    element: etree._Element,
    target_key: str,
    llm_task_kind: str | None,
) -> list[CanonicalPayloadValidationIssue]:
    if llm_task_kind not in {"create_child", "create_toc_entry"}:
        return []
    try:
        actual = _canonical_element_segment(element)
    except ValueError as exc:
        return [CanonicalPayloadValidationIssue("invalid_canonical_xml", str(exc))]
    expected = target_key.rsplit("/", 1)[-1]
    expected_node_type, _, expected_identifier = expected.partition(":")
    issues: list[CanonicalPayloadValidationIssue] = []
    if actual is None:
        return issues
    actual_node_type, _, actual_identifier = actual.partition(":")
    if actual_node_type != expected_node_type:
        issues.append(
            CanonicalPayloadValidationIssue(
                "task_root_type_mismatch",
                f"Task requires created root type {expected_node_type}, got {actual_node_type}.",
            )
        )
    if actual_identifier != expected_identifier:
        issues.append(
            CanonicalPayloadValidationIssue(
                "task_root_identifier_mismatch",
                f"Task requires created root segment {expected}, got {actual}.",
            )
        )
    return issues


def _canonical_element_segment(element: etree._Element) -> str | None:
    tag = etree.QName(element).localname
    node_type = _TAG_TO_NODE_TYPE.get(tag)
    if node_type is None:
        return None
    identifier = (element.get("id") or "").strip()
    if tag in {"toc"}:
        identifier = identifier or "Inhaltsübersicht"
    occurrence_raw = (element.get("occurrence") or "").strip()
    occurrence = int(occurrence_raw) if occurrence_raw else None
    return f"{node_type}:{_identifier_with_occurrence(identifier, occurrence)}"


def _validate_created_root_type(
    *,
    node: CanonicalNode,
    expected_node_type: str,
) -> list[CanonicalPayloadValidationIssue]:
    if node.node_type == expected_node_type:
        return []
    return [
        CanonicalPayloadValidationIssue(
            "task_root_type_mismatch",
            f"Task requires created root type {expected_node_type}, got {node.node_type}.",
        )
    ]


def _validate_title_update(
    *,
    existing: CanonicalNode,
    replacement: CanonicalNode,
) -> list[CanonicalPayloadValidationIssue]:
    issues: list[CanonicalPayloadValidationIssue] = []
    if _subtree_own_text_by_key(existing) != _subtree_own_text_by_key(replacement):
        issues.append(
            CanonicalPayloadValidationIssue(
                "title_update_changed_text",
                "Title update changed own text; use a broader replace_node task for title and text changes.",
            )
        )
    if _subtree_child_key_sets(existing) != _subtree_child_key_sets(replacement):
        issues.append(
            CanonicalPayloadValidationIssue(
                "title_update_changed_children",
                "Title update changed child structure; use replace_subtree for structural changes.",
            )
        )
    return issues


def _validate_text_update(
    *,
    existing: CanonicalNode,
    replacement: CanonicalNode,
    allow_descendant_changes: bool = False,
) -> list[CanonicalPayloadValidationIssue]:
    issues: list[CanonicalPayloadValidationIssue] = []
    if existing.title != replacement.title:
        issues.append(
            CanonicalPayloadValidationIssue(
                "text_update_changed_title",
                "Text update changed the title; use update_title or replace_node for title changes.",
            )
        )
    if not allow_descendant_changes and _subtree_child_key_sets(existing) != _subtree_child_key_sets(replacement):
        issues.append(
            CanonicalPayloadValidationIssue(
                "text_update_changed_children",
                "Text update must not add, remove, or restructure child nodes; update the existing node text instead.",
            )
        )
    return issues


def _validate_toc_entry_update(replacement: CanonicalNode) -> list[CanonicalPayloadValidationIssue]:
    if replacement.node_type == "TOCEntry":
        return []
    return [
        CanonicalPayloadValidationIssue(
            "toc_entry_update_wrong_root",
            f"TOC entry update requires TOCEntry root, got {replacement.node_type}.",
        )
    ]


def _validate_canonical_node_tree(
    node: CanonicalNode,
    *,
    parent_type: str | None,
) -> list[CanonicalPayloadValidationIssue]:
    issues: list[CanonicalPayloadValidationIssue] = []
    node_type = _payload_type_for_node_type(node.node_type)
    if parent_type is not None and node_type not in _ALLOWED_CHILDREN.get(parent_type, set()):
        issues.append(
            CanonicalPayloadValidationIssue(
                "illegal_child_type",
                f"{node_type} is not allowed below {parent_type}.",
            )
        )
    issues.extend(_validate_identifier_depth(node))
    for child in node.children:
        issues.extend(_validate_canonical_node_tree(child, parent_type=node_type))
    return issues


def _validate_identifier_depth(node: CanonicalNode) -> list[CanonicalPayloadValidationIssue]:
    identifier = _identifier_without_occurrence(node.identifier)
    if node.node_type == "Nummer" and re.fullmatch(r"[A-Za-z]{2,}", identifier):
        return [
            CanonicalPayloadValidationIssue(
                "alphabetic_num_identifier",
                f"Alphabetic marker {identifier!r} must not be encoded as <num>; use doppelbuchstabe or dreifachbuchstabe.",
            )
        ]
    if node.node_type == "Buchstabe" and re.fullmatch(r"[A-Za-z]+", identifier) and len(identifier) != 1:
        return [
            CanonicalPayloadValidationIssue(
                "wrong_letter_depth",
                f"Letter marker {identifier!r} is not a simple Buchstabe; use doppelbuchstabe or dreifachbuchstabe.",
            )
        ]
    if node.node_type == "Doppelbuchstabe" and re.fullmatch(r"[A-Za-z]+", identifier) and len(identifier) != 2:
        return [
            CanonicalPayloadValidationIssue(
                "wrong_doppelbuchstabe_depth",
                f"Doppelbuchstabe marker {identifier!r} must contain exactly two letters.",
            )
        ]
    if node.node_type == "Dreifachbuchstabe" and re.fullmatch(r"[A-Za-z]+", identifier) and len(identifier) != 3:
        return [
            CanonicalPayloadValidationIssue(
                "wrong_dreifachbuchstabe_depth",
                f"Dreifachbuchstabe marker {identifier!r} must contain exactly three letters.",
            )
        ]
    return []


def _validate_expected_direct_children(
    *,
    root_key: str,
    root: CanonicalNode,
    expected_target_keys: set[str],
) -> list[CanonicalPayloadValidationIssue]:
    expected_direct_segments = _expected_direct_child_segments(root_key, expected_target_keys)
    if not expected_direct_segments:
        return []
    actual_direct_segments = {_base_segment(child.segment) for child in root.children}
    issues: list[CanonicalPayloadValidationIssue] = []
    for segment in sorted(expected_direct_segments):
        if not segment.startswith("Nummer:") or segment in actual_direct_segments:
            continue
        nested_under_absatz = any(
            child.node_type == "Absatz"
            and any(_base_segment(grandchild.segment) == segment for grandchild in child.children)
            for child in root.children
        )
        if nested_under_absatz:
            issues.append(
                CanonicalPayloadValidationIssue(
                    "invented_absatz_wrapper",
                    f"Expected direct child {segment!r} under {root_key!r}; do not wrap it in an invented Absatz.",
                )
            )
    return issues


def _validate_invented_structural_wrappers(
    *,
    root_key: str,
    root: CanonicalNode,
    expected_target_keys: set[str],
) -> list[CanonicalPayloadValidationIssue]:
    expected_direct_segments = _expected_direct_child_segments(root_key, expected_target_keys)
    actual_direct_segments = {_base_segment(child.segment) for child in root.children}
    issues: list[CanonicalPayloadValidationIssue] = []
    if not expected_target_keys:
        return issues
    if (
        root.node_type == "Paragraph"
        and "Absatz:1" in actual_direct_segments
        and not any(segment.startswith("Absatz:") for segment in expected_direct_segments)
    ):
        issues.append(
            CanonicalPayloadValidationIssue(
                "invented_absatz_wrapper",
                "Created norm contains an Absatz wrapper, but no expected target requires an Absatz child. "
                "Encode direct norm text and direct children without artificial <absatz id=\"1\">.",
            )
        )
    if any(segment.startswith("Satz:") for segment in actual_direct_segments):
        issues.append(
            CanonicalPayloadValidationIssue(
                "invented_satz_node",
                "Created node contains a Satz child, but canonical application XML has no Satz nodes. "
                "Encode sentence-level changes in the nearest existing canonical node.",
            )
        )
    return issues


def _expected_direct_child_segments(root_key: str, expected_target_keys: set[str]) -> set[str]:
    segments: set[str] = set()
    root_base = _base_key(root_key)
    for key in expected_target_keys:
        key_base = _base_key(key)
        prefix = f"{root_base}/"
        if not key_base.startswith(prefix):
            continue
        remainder = key_base[len(prefix) :]
        if remainder:
            segments.add(remainder.split("/", 1)[0])
    return segments


def _validate_existing_descendants_preserved(
    *,
    existing: CanonicalNode,
    replacement: CanonicalNode,
) -> list[CanonicalPayloadValidationIssue]:
    existing_keys = {node.key for node in _iter_subtree(existing) if node.key != existing.key}
    replacement_keys = {node.key for node in _iter_subtree(replacement) if node.key != replacement.key}
    missing = sorted(existing_keys - replacement_keys)
    if not missing:
        return []
    preview = ", ".join(missing[:5])
    if len(missing) > 5:
        preview += f", ... ({len(missing)} total)"
    return [
        CanonicalPayloadValidationIssue(
            "unintended_descendant_deletion",
            f"Rewrite would remove existing descendants without delete/replace/recast intent: {preview}",
        )
    ]


def _subtree_own_text_by_key(node: CanonicalNode) -> dict[str, str | None]:
    return {item.key: item.own_text for item in _iter_subtree(node)}


def _subtree_child_key_sets(node: CanonicalNode) -> dict[str, tuple[str, ...]]:
    return {item.key: tuple(child.key for child in item.children) for item in _iter_subtree(node)}


def _must_preserve_existing_descendants(
    *,
    operation_action: str | None,
    operation_scope: str | None,
) -> bool:
    _ = operation_scope
    return operation_action not in {"delete", "replace", "recast"}


def _rekey_subtree(node: CanonicalNode, *, expected_key: str) -> CanonicalNode:
    segment = expected_key.rsplit("/", 1)[-1]
    node_type, identifier = segment.split(":", 1)
    if node.node_type != node_type:
        raise ValueError(f"Expected root node type {node_type}, got {node.node_type}.")
    node = node.model_copy(deep=True, update={"identifier": identifier, "key": expected_key})

    def rewrite_children(current: CanonicalNode) -> CanonicalNode:
        new_children = []
        for child in current.children:
            child_segment = child.segment
            new_key = f"{current.key}/{child_segment}"
            new_children.append(rewrite_children(child.model_copy(deep=True, update={"key": new_key})))
        child_keys = {child.key for child in new_children}
        new_content = []
        for part in current.content:
            if part.kind == CanonicalContentKind.TEXT:
                new_content.append(part)
            elif part.kind == CanonicalContentKind.CHILD:
                matching = next((key for key in child_keys if key.endswith(f"/{part.child_key.rsplit('/', 1)[-1]}")), None)
                if matching is not None:
                    new_content.append(child_part(matching))
        return current.model_copy(update={"children": new_children, "content": new_content})

    return rewrite_children(node)


def _validate_payload_node(
    node: CanonicalPayloadNode,
    *,
    parent_type: str | None,
    index: int,
) -> list[CanonicalPayloadValidationIssue]:
    issues: list[CanonicalPayloadValidationIssue] = []
    if parent_type is not None and node.type not in _ALLOWED_CHILDREN.get(parent_type, set()):
        issues.append(
            _issue(
                "illegal_child_type",
                f"{node.type} is not allowed below {parent_type}.",
                index,
            )
        )
    for child in node.children:
        issues.extend(_validate_payload_node(child, parent_type=node.type, index=index))
    return issues


def _segment_for_payload_node(node: CanonicalPayloadNode) -> str:
    return f"{_node_type_for_payload_type(node.type)}:{_identifier_with_occurrence(node.id, node.occurrence)}"


def _identifier_with_occurrence(identifier: str, occurrence: int | None) -> str:
    return identifier if occurrence is None else f"{identifier}#{occurrence}"


def _issue(code: str, message: str, index: int) -> CanonicalPayloadValidationIssue:
    return CanonicalPayloadValidationIssue(code=code, message=message, action_index=index)


def _base_segment(segment: str) -> str:
    head, sep, suffix = segment.rpartition("#")
    if sep and suffix.isdigit():
        return head
    return segment


def _base_key(key: str) -> str:
    return "/".join(_base_segment(part) for part in key.split("/"))


def _identifier_without_occurrence(identifier: str) -> str:
    head, sep, suffix = identifier.rpartition("#")
    if sep and suffix.isdigit():
        return head
    return identifier


def _node_type_for_payload_type(node_type: str) -> str:
    return {
        "section": "Chapter",
        "norm": "Paragraph",
        "absatz": "Absatz",
        "num": "Nummer",
        "buchstabe": "Buchstabe",
        "doppelbuchstabe": "Doppelbuchstabe",
        "dreifachbuchstabe": "Dreifachbuchstabe",
        "heading": "TOCHeading",
        "entry": "TOCEntry",
    }[node_type]


def _payload_type_for_node_type(node_type: str) -> str:
    return {
        "Chapter": "section",
        "Paragraph": "norm",
        "Absatz": "absatz",
        "Nummer": "num",
        "Buchstabe": "buchstabe",
        "Doppelbuchstabe": "doppelbuchstabe",
        "Dreifachbuchstabe": "dreifachbuchstabe",
        "TOC": "toc",
        "TOCHeading": "heading",
        "TOCEntry": "entry",
    }[node_type]


_TAG_TO_NODE_TYPE = {
    "section": "Chapter",
    "norm": "Paragraph",
    "absatz": "Absatz",
    "num": "Nummer",
    "buchstabe": "Buchstabe",
    "doppelbuchstabe": "Doppelbuchstabe",
    "dreifachbuchstabe": "Dreifachbuchstabe",
    "heading": "TOCHeading",
    "entry": "TOCEntry",
    "toc": "TOC",
}


_ALLOWED_CHILDREN: dict[str, set[str]] = {
    "toc": {"heading", "entry"},
    "heading": {"heading", "entry"},
    "section": {"section", "norm"},
    "norm": {"absatz", "num", "buchstabe"},
    "absatz": {"num", "buchstabe"},
    "num": {"num", "buchstabe"},
    "buchstabe": {"num", "doppelbuchstabe"},
    "doppelbuchstabe": {"num", "dreifachbuchstabe"},
    "dreifachbuchstabe": {"num"},
}
