from __future__ import annotations

from dataclasses import dataclass
from html import escape

from mv_law.application.canonical.models import (
    CanonicalContentKind,
    CanonicalLawDocument,
    CanonicalNode,
)


@dataclass(frozen=True)
class CanonicalPromptView:
    xml: str
    ref_to_key: dict[str, str]
    key_to_ref: dict[str, str]


class CanonicalPromptRenderer:
    """Render canonical legal trees as compact LLM-facing XML."""

    def __init__(self, *, include_refs: bool = True) -> None:
        self._include_refs = include_refs

    def render_document(self, document: CanonicalLawDocument) -> CanonicalPromptView:
        allocator = _RefAllocator()
        body_nodes = [node for node in document.nodes if _tag_for(node) not in {"toc", None}]
        toc_nodes = [node for node in document.nodes if _tag_for(node) == "toc"]
        lines = [f'<law id="{escape(document.law or "")}">']
        if toc_nodes:
            for node in toc_nodes:
                lines.extend(_render_node(node, allocator=allocator, depth=1, include_refs=self._include_refs))
        if body_nodes:
            lines.append("  <body>")
            for node in body_nodes:
                lines.extend(_render_node(node, allocator=allocator, depth=2, include_refs=self._include_refs))
            lines.append("  </body>")
        lines.append("</law>")
        return allocator.view("\n".join(lines) + "\n")

    def render_subtree(self, node: CanonicalNode, *, law: str | None = None) -> CanonicalPromptView:
        allocator = _RefAllocator()
        lines = [f'<context law="{escape(law or "")}">']
        lines.extend(_render_node(node, allocator=allocator, depth=1, include_refs=self._include_refs))
        lines.append("</context>")
        return allocator.view("\n".join(lines) + "\n")


class _RefAllocator:
    def __init__(self) -> None:
        self.ref_to_key: dict[str, str] = {}
        self.key_to_ref: dict[str, str] = {}

    def ref_for(self, key: str) -> str:
        existing = self.key_to_ref.get(key)
        if existing is not None:
            return existing
        ref = f"r{len(self.key_to_ref) + 1}"
        self.key_to_ref[key] = ref
        self.ref_to_key[ref] = key
        return ref

    def view(self, xml: str) -> CanonicalPromptView:
        return CanonicalPromptView(
            xml=xml,
            ref_to_key=dict(self.ref_to_key),
            key_to_ref=dict(self.key_to_ref),
        )


def _render_node(
    node: CanonicalNode,
    *,
    allocator: _RefAllocator,
    depth: int,
    include_refs: bool,
) -> list[str]:
    tag = _tag_for(node)
    if tag is None:
        return []
    attrs = _attrs_for(node, tag=tag, ref=allocator.ref_for(node.key), include_ref=include_refs)
    indent = "  " * depth
    child_lines = _render_content(node, allocator=allocator, depth=depth + 1, include_refs=include_refs)
    if not child_lines:
        return [f"{indent}<{tag}{attrs}/>"]
    return [
        f"{indent}<{tag}{attrs}>",
        *child_lines,
        f"{indent}</{tag}>",
    ]


def _render_content(
    node: CanonicalNode,
    *,
    allocator: _RefAllocator,
    depth: int,
    include_refs: bool,
) -> list[str]:
    children_by_key = {child.key: child for child in node.children}
    lines: list[str] = []
    rendered_child_keys: set[str] = set()
    for part in node.content:
        if part.kind == CanonicalContentKind.TEXT and part.text:
            lines.append(f'{"  " * depth}<text>{escape(part.text)}</text>')
            continue
        if part.kind == CanonicalContentKind.CHILD and part.child_key:
            child = children_by_key.get(part.child_key)
            if child is None:
                continue
            lines.extend(_render_node(child, allocator=allocator, depth=depth, include_refs=include_refs))
            rendered_child_keys.add(child.key)
    for child in node.children:
        if child.key not in rendered_child_keys:
            lines.extend(_render_node(child, allocator=allocator, depth=depth, include_refs=include_refs))
    if not lines and node.own_text:
        lines.append(f'{"  " * depth}<text>{escape(node.own_text)}</text>')
    return lines


def _attrs_for(node: CanonicalNode, *, tag: str, ref: str, include_ref: bool) -> str:
    attrs: dict[str, str] = {}
    if include_ref:
        attrs["ref"] = ref
    identifier, occurrence = _split_occurrence(node.segment.split(":", 1)[1])
    if tag not in {"toc", "body"}:
        attrs["id"] = identifier
    if occurrence is not None:
        attrs["occurrence"] = str(occurrence)
    if tag == "section":
        kind = _section_kind(node)
        if kind:
            attrs["kind"] = kind
    if node.title:
        attrs["title"] = node.title
    return "".join(f' {name}="{escape(value)}"' for name, value in attrs.items() if value)


def _tag_for(node: CanonicalNode) -> str | None:
    return {
        "TOC": "toc",
        "TOCHeading": "heading",
        "TOCEntry": "entry",
        "Chapter": "section",
        "Paragraph": "norm",
        "Absatz": "absatz",
        "Nummer": "num",
        "Buchstabe": "buchstabe",
        "Doppelbuchstabe": "doppelbuchstabe",
        "Dreifachbuchstabe": "dreifachbuchstabe",
    }.get(node.node_type)


def _section_kind(node: CanonicalNode) -> str | None:
    text = node.identifier
    first = text.split("-", 1)[0]
    if first and not first.isdigit():
        return first
    return None


def _split_occurrence(identifier: str) -> tuple[str, int | None]:
    head, sep, suffix = identifier.rpartition("#")
    if sep and suffix.isdigit():
        return head, int(suffix)
    return identifier, None
