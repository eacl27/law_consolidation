"""Single-step node-level canonical direct-editing baseline.

This baseline tests whether the staged pipeline's separate planning request,
cross-unit dependency planner, and reflection/reroute loop are needed when the
model directly targets and edits the minimal affected canonical XML node(s) in
one structured request per amendment unit.

Held constant with the staged pipeline (``qwen_seed0``):
* Blind inputs only: the amendment unit, its blind ``target_context``
  (``path_signals``, ``resolved_existing_targets``, and any synthetic paragraph
  framing header in ``parent_context_text``), and the working statute tree
  initialized from ``earlier_snapshot``. ``evaluation.json`` and
  ``later_snapshot`` are never read.
* Same canonical XML representation, scope configuration
  (``canonical_application_scope.yaml``), model, decoding parameters, sampling
  seed, output token cap (16,384), per-element XML character bound (24,000),
  deterministic XML tree validation, atomic per-unit rollback, run seal, and
  Section 5.2 three-criterion unit scorer.

Removed relative to the staged pipeline:
* No Stage-1 LLM planning call (``NodeDirectStep1Planner`` asks no model).
* No Stage-2 cross-unit dependency planner (``dependency_planner = false``;
  each unit runs as its own atomic transaction in amendment-law order).
* No Stage-4 LLM reflection or retry loop (at most one LLM call per unit).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from mv_law.application._core.jinja_prompt_builder import JinjaPromptBuilder
from mv_law.application.canonical.context import _ancestor_keys, _prune_document, _walk
from mv_law.application.canonical.importer import (
    canonical_document_from_application_document,
)
from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.materializer import (
    CanonicalMaterializationOutcome,
    CanonicalStructuredRunner,
    _dump_validation_issue,
    _truncate,
)
from mv_law.application.canonical.models import (
    CanonicalContentKind,
    CanonicalLawDocument,
    CanonicalNode,
    child_part,
)
from mv_law.application.canonical.mutator import CanonicalMutationResult
from mv_law.application.canonical.payload import (
    _ALLOWED_CHILDREN,
    CanonicalPayloadApplyResult,
    CanonicalPayloadValidationIssue,
    CanonicalXmlRewriteApplier,
    _iter_subtree,
    _parse_canonical_xml,
    _payload_type_for_node_type,
    _validate_canonical_node_tree,
    _validate_identifier_depth,
    _xml_element_to_node,
)
from mv_law.application.canonical.prompts import PROMPT_DIR
from mv_law.application.canonical.renderer import CanonicalPromptRenderer, CanonicalPromptView
from mv_law.application.canonical.scope_config import load_canonical_application_scope_config
from mv_law.application.canonical.transactions import CanonicalTransactionKind
from mv_law.application.contracts import (
    CleanStep1Op,
    CleanStep1Plan,
    NormalizationAction,
    OperationScope,
    Step1WireOp,
    Step1WirePlan,
    Step1WirePlanningIssue,
)
from mv_law.application.contracts.planning.step1_runner import hydrate_step1_wire_plan
from mv_law.matcher_graph.application_provenance.source_units import selector_paths

NODE_DIRECT_BASELINE_VERSION = "node_direct_edit_v1"

NODE_DIRECT_TASK_TITLE = "Änderungseinheit durch minimale Knoten-Operationen umsetzen"
NODE_DIRECT_TASK_INSTRUCTION = (
    "Setze alles, was die Änderungseinheit verlangt, in einem einzigen Schritt um. "
    "Adressiere mit `ref` jeweils nur den kleinsten betroffenen Knoten im gezeigten "
    "kanonischen XML-Ausschnitt (`replace`, `insert`, `delete`, `rename` oder `update_title`). "
    "Ersetze keinen übergeordneten Elternknoten mit unveränderten Geschwister-Unterelementen, "
    "wenn nur ein einzelnes Unterelement betroffen ist, und ändere nichts, was die "
    "Änderungseinheit nicht verlangt."
)

_PRIORITY_PARAGRAPH_ROLES = frozenset(
    {"affected", "anchor", "renumber_from", "renumber_to", "replacement", "inserted"}
)
_SYNTHETIC_PARAGRAPH_RE = re.compile(r"paragraph_context\(\s*§\s*([0-9]+[a-zA-Z]*)\s*\)")
_CONTAINER_RECAST_OR_REPEAL_RE = re.compile(
    r"wie folgt gefasst|(?:wird|werden)\s+aufgehoben|entfällt|entfallen",
    re.I,
)
_SECONDARY_XML_CHAR_BUDGET = 120_000
_FULL_CHAPTER_CHAR_BUDGET = 60_000
_MAX_CONTIGUOUS_RANGE_SIBLINGS = 30
_BODY_ALLOWED_CHILDREN: dict[str, set[str]] = {
    **_ALLOWED_CHILDREN,
    "body": {"section", "norm"},
}


class NodeDirectXmlEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["replace", "insert", "delete", "rename", "update_title"]
    ref: str = Field(min_length=2, max_length=32)
    relation: Literal["before", "after", "inside_start", "inside_end"] | None = None
    new_id: str | None = Field(default=None, max_length=256)
    title: str | None = Field(default=None, max_length=2_000)
    xml: str | None = Field(default=None, max_length=24_000)


class NodeDirectEditResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["apply", "not_applicable", "needs_review"]
    edits: list[NodeDirectXmlEdit] = Field(default_factory=list, max_length=24)
    reason: str = Field(default="", max_length=1_000)


@dataclass(frozen=True)
class NodeDirectUnitSpec:
    unit_id: str
    document_id: str | None
    law: str | None
    include_toc: bool
    framing_context_text: str | None
    priority_paragraphs: tuple[str, ...]
    secondary_paragraphs: tuple[str, ...]
    paragraph_ranges: tuple[tuple[str, str], ...]
    toc_queries: tuple[str, ...]
    chapter_targets: tuple[tuple[str, frozenset[str]], ...]
    has_recast_or_repeal_phrase: bool


@dataclass
class NodeDirectBook:
    """Per-window record shared between ``NodeDirectStep1Planner`` and ``NodeDirectMaterializer``."""

    decisions: list[dict[str, Any]] = field(default_factory=list)
    specs: dict[tuple[str | None, str], NodeDirectUnitSpec] = field(default_factory=dict)


@dataclass(frozen=True)
class _NodeDirectContextSelection:
    view: CanonicalPromptView
    selected_keys: tuple[str, ...]
    shell_only_keys: frozenset[str]


def _extract_synthetic_framing(parent_context_text: str | None) -> tuple[str | None, list[str]]:
    raw = (parent_context_text or "").strip()
    if not raw:
        return None, []
    matches = _SYNTHETIC_PARAGRAPH_RE.findall(raw)
    if not matches and "synthetic-parent" not in raw:
        return None, []
    paragraphs: list[str] = []
    for ident in matches:
        key = f"Paragraph:{ident.strip()}"
        if key not in paragraphs:
            paragraphs.append(key)
    return raw[:1_500], paragraphs


def build_unit_spec(
    *,
    source_text: str,
    target_context: dict[str, Any] | None,
    document_id: str | None,
    unit_id: str,
    law: str | None,
) -> NodeDirectUnitSpec:
    ctx = target_context or {}
    scope = load_canonical_application_scope_config()
    include_toc = scope.include_toc_for_law(law)
    framing_text, synthetic_paragraphs = _extract_synthetic_framing(
        ctx.get("parent_context_text")
    )

    priority_paragraphs: list[str] = list(synthetic_paragraphs)
    secondary_paragraphs: list[str] = []
    paragraph_ranges: list[tuple[str, str]] = []
    toc_queries: list[str] = []
    chapter_roles: dict[str, set[str]] = {}

    for signal in ctx.get("path_signals") or []:
        if not isinstance(signal, dict) or signal.get("suppressed"):
            continue
        roles = {str(item) for item in (signal.get("role_hints") or []) if item}
        selector = signal.get("selector") or {}
        if isinstance(selector, dict) and selector.get("shape") == "range":
            from_p = selector.get("from_path")
            to_p = selector.get("to_path")
            from_segs = (from_p or {}).get("segments") or [] if isinstance(from_p, dict) else []
            to_segs = (to_p or {}).get("segments") or [] if isinstance(to_p, dict) else []
            if (
                from_segs
                and to_segs
                and from_segs[0].get("type") == "Paragraph"
                and to_segs[0].get("type") == "Paragraph"
            ):
                fid = str(from_segs[0].get("identifier") or "").strip()
                tid = str(to_segs[0].get("identifier") or "").strip()
                if fid and tid:
                    pair = (f"Paragraph:{fid}", f"Paragraph:{tid}")
                    if pair not in paragraph_ranges:
                        paragraph_ranges.append(pair)

        for path in selector_paths(selector):
            segments = path.get("segments") or []
            if not segments:
                continue
            first_type = segments[0].get("type")
            first_id = str(segments[0].get("identifier") or "").strip()
            if first_type == "Paragraph" and first_id:
                pkey = f"Paragraph:{first_id}"
                if roles & _PRIORITY_PARAGRAPH_ROLES:
                    if pkey not in priority_paragraphs:
                        priority_paragraphs.append(pkey)
                else:
                    if pkey not in secondary_paragraphs and pkey not in priority_paragraphs:
                        secondary_paragraphs.append(pkey)
            elif first_type == "TOC" and include_toc:
                parts = ["TOC:Inhaltsübersicht"]
                for seg in segments[1:]:
                    stype = seg.get("type")
                    sid = str(seg.get("identifier") or "").strip()
                    if stype in {"TOCEntry", "TOCHeading"} and sid:
                        parts.append(f"{stype}:{sid}")
                query = "/".join(parts)
                if query not in toc_queries:
                    toc_queries.append(query)
            elif first_type == "Chapter" and first_id:
                parts = [
                    f"Chapter:{str(seg.get('identifier') or '').strip()}"
                    for seg in segments
                    if seg.get("type") == "Chapter" and str(seg.get("identifier") or "").strip()
                ]
                if parts:
                    chapter_roles.setdefault("/".join(parts), set()).update(roles)

    for resolved_item in ctx.get("resolved_existing_targets") or []:
        if not isinstance(resolved_item, dict):
            continue
        rkey = resolved_item.get("resolved_key")
        if not isinstance(rkey, str) or not rkey:
            continue
        roles = {str(item) for item in (resolved_item.get("role_hints") or []) if item}
        if rkey.startswith("TOC:"):
            if include_toc and rkey not in toc_queries:
                toc_queries.append(rkey)
        elif "/Paragraph:" in rkey or rkey.startswith("Paragraph:"):
            p_seg = rkey.rsplit("/", 1)[-1]
            if p_seg.startswith("Paragraph:"):
                if roles & _PRIORITY_PARAGRAPH_ROLES:
                    if p_seg not in priority_paragraphs:
                        priority_paragraphs.append(p_seg)
                elif p_seg not in priority_paragraphs and p_seg not in secondary_paragraphs:
                    secondary_paragraphs.append(p_seg)
        elif rkey.startswith("Chapter:"):
            chapter_roles.setdefault(rkey, set()).update(roles)

    secondary_paragraphs = [
        item for item in secondary_paragraphs if item not in priority_paragraphs
    ]
    return NodeDirectUnitSpec(
        unit_id=unit_id,
        document_id=document_id,
        law=law,
        include_toc=include_toc,
        framing_context_text=framing_text,
        priority_paragraphs=tuple(priority_paragraphs),
        secondary_paragraphs=tuple(secondary_paragraphs),
        paragraph_ranges=tuple(paragraph_ranges),
        toc_queries=tuple(toc_queries),
        chapter_targets=tuple(
            (ckey, frozenset(croles)) for ckey, croles in chapter_roles.items()
        ),
        has_recast_or_repeal_phrase=bool(_CONTAINER_RECAST_OR_REPEAL_RE.search(source_text)),
    )


class NodeDirectStep1Planner:
    """Deterministic unit-level trigger for single-step node direct editing; asks no model."""

    reads_snapshot_only = True

    def __init__(self, *, book: NodeDirectBook) -> None:
        self._book = book
        self._document: CanonicalLawDocument | None = None
        self._index: CanonicalIndex | None = None
        self._fallback_paragraph: str | None = None

    def _canonical(self, consolidated_law: Any) -> tuple[CanonicalLawDocument, CanonicalIndex]:
        if self._document is None or self._index is None:
            self._document = canonical_document_from_application_document(consolidated_law)
            self._index = CanonicalIndex(self._document)
            paragraphs = [
                node.segment
                for node in self._document.iter_nodes()
                if node.node_type == "Paragraph"
            ]
            self._fallback_paragraph = paragraphs[-1] if paragraphs else None
        return self._document, self._index

    def _placeholder_wire_key(
        self,
        *,
        spec: NodeDirectUnitSpec,
        index: CanonicalIndex,
    ) -> str | None:
        for candidate in (*spec.priority_paragraphs, *spec.secondary_paragraphs):
            if index.resolve_key(candidate).canonical_key is not None:
                return candidate.split("#", 1)[0]
        if self._fallback_paragraph is not None:
            return self._fallback_paragraph.split("#", 1)[0]
        return None

    async def plan(
        self,
        source_text: str,
        consolidated_law: Any,
        *,
        target_context: dict[str, Any] | None = None,
        document_id: str | None = None,
        unit_id: str,
        path_index: int,
    ) -> CleanStep1Plan:
        del path_index
        document, index = self._canonical(consolidated_law)
        spec = build_unit_spec(
            source_text=source_text,
            target_context=target_context,
            document_id=document_id,
            unit_id=unit_id,
            law=document.law,
        )
        has_candidates = bool(
            spec.priority_paragraphs
            or spec.secondary_paragraphs
            or spec.paragraph_ranges
            or spec.toc_queries
            or spec.chapter_targets
        )
        placeholder = self._placeholder_wire_key(spec=spec, index=index) if has_candidates else None
        decision: dict[str, Any] = {
            "unit_id": unit_id,
            "document_id": document_id,
            "priority_paragraphs": list(spec.priority_paragraphs),
            "secondary_paragraphs": list(spec.secondary_paragraphs),
            "toc_queries": list(spec.toc_queries),
            "chapter_targets": [key for key, _roles in spec.chapter_targets],
        }
        if not has_candidates or placeholder is None:
            reason = "no_target_signal_in_scope" if not has_candidates else "no_anchor_in_statute"
            decision["abstained"] = reason
            self._book.decisions.append(decision)
            return hydrate_step1_wire_plan(
                Step1WirePlan(
                    ops=[],
                    planning_issues=[
                        Step1WirePlanningIssue(
                            code=f"node_direct_edit_{reason}",
                            severity="warning",
                            message="The node-level direct-editing baseline has no in-scope target signal for this unit.",
                        )
                    ],
                ),
                source_text=source_text,
                document_id=document_id,
                unit_id=unit_id,
            )

        self._book.specs[(document_id, unit_id)] = spec
        self._book.decisions.append(decision)
        return hydrate_step1_wire_plan(
            Step1WirePlan(
                ops=[
                    Step1WireOp(
                        action=NormalizationAction.RECAST,
                        affected_target_keys=[placeholder],
                        scope=OperationScope.STRUCTURE,
                    )
                ]
            ),
            source_text=source_text,
            document_id=document_id,
            unit_id=unit_id,
        )


class NodeDirectPromptRenderer:
    """Render German prompts for single-step node-level direct editing."""

    def __init__(self, *, prompt_dir: Path = PROMPT_DIR) -> None:
        self._prompts = JinjaPromptBuilder(prompts_dir=prompt_dir)

    def render(
        self,
        *,
        amendment_text: str,
        canonical_xml: str,
        framing_context_text: str | None = None,
        task_title: str = NODE_DIRECT_TASK_TITLE,
        task_instruction: str = NODE_DIRECT_TASK_INSTRUCTION,
    ) -> list[dict[str, str]]:
        system = self._prompts.render("system_node_direct_edit.de.j2")
        user = self._prompts.render(
            "user_node_direct_edit.de.j2",
            amendment_text=amendment_text,
            canonical_xml=canonical_xml,
            framing_context_text=framing_context_text,
            task_title=task_title,
            task_instruction=task_instruction,
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]


def select_node_direct_context(
    *,
    document: CanonicalLawDocument,
    spec: NodeDirectUnitSpec,
    renderer: CanonicalPromptRenderer | None = None,
) -> _NodeDirectContextSelection:
    xml_renderer = renderer or CanonicalPromptRenderer(include_refs=True)
    index = CanonicalIndex(document)
    include_keys: set[str] = set()
    seed_keys: list[str] = []
    added_paragraph_count = 0

    def add_seed(key: str) -> None:
        if key not in seed_keys:
            seed_keys.append(key)

    def add_full_subtree(canonical_key: str) -> bool:
        node = document.find(canonical_key)
        if node is None:
            return False
        add_seed(canonical_key)
        include_keys.update(_ancestor_keys(canonical_key))
        for desc in _walk(node):
            include_keys.add(desc.key)
        return True

    for p_query in spec.priority_paragraphs:
        resolved = index.resolve_key(p_query)
        if resolved.canonical_key is not None and add_full_subtree(resolved.canonical_key):
            added_paragraph_count += 1

    for start_q, end_q in spec.paragraph_ranges:
        start_ck = index.resolve_key(start_q).canonical_key
        end_ck = index.resolve_key(end_q).canonical_key
        if start_ck is None or end_ck is None:
            continue
        parent_key = document.parent_key(start_ck)
        if parent_key != document.parent_key(end_ck):
            continue
        siblings = (
            document.nodes
            if parent_key is None
            else (document.find(parent_key).children if document.find(parent_key) else [])
        )
        sibling_keys = [sib.key for sib in siblings]
        if start_ck in sibling_keys and end_ck in sibling_keys:
            i_start = sibling_keys.index(start_ck)
            i_end = sibling_keys.index(end_ck)
            if i_start > i_end:
                i_start, i_end = i_end, i_start
            if i_end - i_start <= _MAX_CONTIGUOUS_RANGE_SIBLINGS:
                for sib_key in sibling_keys[i_start : i_end + 1]:
                    if add_full_subtree(sib_key):
                        added_paragraph_count += 1

    if spec.include_toc:
        for toc_q in spec.toc_queries:
            resolved = index.resolve_key(toc_q)
            ck = resolved.canonical_key
            if ck is not None and ck != "TOC:Inhaltsübersicht":
                add_full_subtree(ck)
                parent_key = document.parent_key(ck)
                parent_node = document.find(parent_key) if parent_key else None
                if parent_node is not None:
                    sib_keys = [child.key for child in parent_node.children]
                    if ck in sib_keys:
                        pos = sib_keys.index(ck)
                        for neighbor_key in sib_keys[max(0, pos - 2) : min(len(sib_keys), pos + 3)]:
                            add_full_subtree(neighbor_key)
            else:
                toc_root = ck or resolved.parent_key
                if toc_root is not None:
                    add_full_subtree(toc_root)

    for chap_q, chap_roles in spec.chapter_targets:
        resolved = index.resolve_key(chap_q)
        ck = resolved.canonical_key
        if ck is None:
            continue
        cnode = document.find(ck)
        if cnode is None:
            continue
        approx_chars = len(cnode.subtree_text())
        if (
            "affected" in chap_roles
            and spec.has_recast_or_repeal_phrase
            and approx_chars <= _FULL_CHAPTER_CHAR_BUDGET
        ):
            add_full_subtree(ck)
        else:
            add_seed(ck)
            include_keys.add(ck)
            include_keys.update(_ancestor_keys(ck))
            for child in cnode.children:
                include_keys.add(child.key)

    if added_paragraph_count == 0:
        for p_query in spec.secondary_paragraphs:
            resolved = index.resolve_key(p_query)
            if resolved.canonical_key is not None:
                add_full_subtree(resolved.canonical_key)
    elif spec.secondary_paragraphs:
        current_view = xml_renderer.render_document(_prune_document(document, include_keys))
        current_chars = len(current_view.xml)
        for p_query in spec.secondary_paragraphs:
            if current_chars >= _SECONDARY_XML_CHAR_BUDGET:
                break
            resolved = index.resolve_key(p_query)
            if resolved.canonical_key is None:
                continue
            pnode = document.find(resolved.canonical_key)
            if pnode is None:
                continue
            trial_keys = set(include_keys)
            trial_keys.update(_ancestor_keys(resolved.canonical_key))
            for desc in _walk(pnode):
                trial_keys.add(desc.key)
            trial_view = xml_renderer.render_document(_prune_document(document, trial_keys))
            if len(trial_view.xml) <= _SECONDARY_XML_CHAR_BUDGET:
                include_keys = trial_keys
                add_seed(resolved.canonical_key)
                current_chars = len(trial_view.xml)

    if not include_keys:
        return _NodeDirectContextSelection(
            view=CanonicalPromptView(xml="", ref_to_key={}, key_to_ref={}),
            selected_keys=(),
            shell_only_keys=frozenset(),
        )

    shell_only = frozenset(
        key
        for key in include_keys
        if (orig := document.find(key)) is not None
        and any(desc.key not in include_keys for desc in _walk(orig))
    )
    pruned = _prune_document(document, include_keys)
    view = xml_renderer.render_document(pruned)
    return _NodeDirectContextSelection(
        view=view,
        selected_keys=tuple(seed_keys),
        shell_only_keys=shell_only,
    )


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


def _clean_new_identifier(raw_new_id: str | None) -> str | None:
    value = (raw_new_id or "").strip()
    if not value or "/" in value or ":" in value:
        return None
    if value.startswith("§"):
        value = value.lstrip("§").strip()
    return value or None


def apply_node_direct_edits(
    *,
    document: CanonicalLawDocument,
    edits: list[NodeDirectXmlEdit],
    ref_to_key: dict[str, str],
    shell_only_keys: frozenset[str] = frozenset(),
) -> CanonicalPayloadApplyResult:
    """Validate and apply all edits of one unit atomically on ``document``."""

    live_ref_to_key = dict(ref_to_key)
    live_shell_only = set(shell_only_keys)
    after_insert_cursor: dict[str, str] = {}
    executed_indices: set[int] = set()
    changed_keys: list[str] = []
    repairs: list[dict[str, str | None]] = []

    def add_changed(keys: list[str]) -> None:
        for key in keys:
            if key not in changed_keys:
                changed_keys.append(key)

    def fail(code: str, message: str, *, index: int) -> CanonicalPayloadApplyResult:
        return CanonicalPayloadApplyResult(
            status="validation_failed",
            issues=[CanonicalPayloadValidationIssue(code=code, message=message, action_index=index)],
            repairs=repairs,
        )

    def collect_rename_batch(start_index: int) -> list[int]:
        first_ref = edits[start_index].ref
        first_key = live_ref_to_key.get(first_ref)
        if first_key is None:
            return [start_index]
        parent_key = document.parent_key(first_key)
        batch_indices = [start_index]
        cursor = start_index + 1
        while cursor < len(edits):
            if cursor in executed_indices:
                cursor += 1
                continue
            candidate = edits[cursor]
            if candidate.action != "rename":
                break
            cand_key = live_ref_to_key.get(candidate.ref)
            if cand_key is None or document.parent_key(cand_key) != parent_key:
                break
            batch_indices.append(cursor)
            cursor += 1
        return batch_indices

    def execute_rename_batch(batch_indices: list[int]) -> CanonicalPayloadApplyResult | None:
        mappings: list[tuple[int, str, str, str]] = []
        for b_idx in batch_indices:
            item = edits[b_idx]
            old_key = live_ref_to_key.get(item.ref)
            if old_key is None:
                return fail("unknown_ref", f"Unknown canonical prompt ref {item.ref!r}.", index=b_idx)
            old_node = document.find(old_key)
            if old_node is None:
                return fail("rename_source_missing", f"Rename source {old_key!r} does not exist.", index=b_idx)
            new_ident = _clean_new_identifier(item.new_id)
            if new_ident is None:
                return fail("invalid_rename_id", f"Invalid rename new_id {item.new_id!r}.", index=b_idx)
            parent_key = document.parent_key(old_key)
            new_seg = f"{old_node.node_type}:{new_ident}"
            new_key = new_seg if parent_key is None else f"{parent_key}/{new_seg}"
            depth_issues = _validate_identifier_depth(
                old_node.model_copy(update={"identifier": new_ident, "key": new_key})
            )
            if depth_issues:
                issue = depth_issues[0]
                return fail(issue.code, issue.message, index=b_idx)
            mappings.append((b_idx, item.ref, old_key, new_key))

        old_keys = [old for _i, _r, old, _new in mappings]
        new_keys = [new for _i, _r, _old, new in mappings]
        if len(set(old_keys)) != len(old_keys):
            return fail(
                "rename_duplicate_source",
                "Multiple rename edits target the same source node.",
                index=batch_indices[0],
            )
        if len(set(new_keys)) != len(new_keys):
            return fail(
                "rename_duplicate_result",
                "Multiple rename edits produce the same destination identifier.",
                index=batch_indices[0],
            )
        existing_keys = set(document.key_index())
        old_key_set = set(old_keys)
        for b_idx, _ref, _old_key, new_key in mappings:
            if new_key in existing_keys and new_key not in old_key_set:
                return fail(
                    "rename_target_collision",
                    f"Rename destination {new_key!r} already exists.",
                    index=b_idx,
                )

        renamed_by_old: dict[str, CanonicalNode] = {}
        for _b_idx, _ref, old_key, new_key in mappings:
            node = document.find(old_key)
            assert node is not None
            renamed_by_old[old_key] = _rekey_canonical_subtree(node, new_key)

        parent_key = document.parent_key(mappings[0][2])
        siblings = (
            document.nodes
            if parent_key is None
            else (document.find(parent_key).children if document.find(parent_key) else [])
        )
        for pos, sibling in enumerate(list(siblings)):
            replacement = renamed_by_old.get(sibling.key)
            if replacement is not None:
                siblings[pos] = replacement
        parent_node = document.find(parent_key) if parent_key is not None else None
        if parent_node is not None:
            for _b_idx, _ref, old_key, new_key in mappings:
                parent_node.replace_child_reference(old_key=old_key, new_key=new_key)

        for b_idx, ref_name, old_key, new_key in mappings:
            live_ref_to_key[ref_name] = new_key
            if old_key in live_shell_only:
                live_shell_only.discard(old_key)
                live_shell_only.add(new_key)
            executed_indices.add(b_idx)
            add_changed([old_key, new_key])
        return None

    for idx in range(len(edits)):
        if idx in executed_indices:
            continue
        edit = edits[idx]
        if edit.ref not in live_ref_to_key:
            return fail("unknown_ref", f"Unknown canonical prompt ref {edit.ref!r}.", index=idx)

        if edit.action == "rename":
            batch = collect_rename_batch(idx)
            err = execute_rename_batch(batch)
            if err is not None:
                return err
            continue

        if edit.action == "delete":
            if edit.xml and edit.xml.strip():
                return fail(
                    "unexpected_xml_for_delete",
                    "Delete action must set xml to null; use replace to modify node text.",
                    index=idx,
                )
            target_key = live_ref_to_key[edit.ref]
            if target_key in live_shell_only:
                return fail(
                    "cannot_delete_pruned_container",
                    f"Container {target_key!r} has unshown descendants and cannot be deleted as a shell.",
                    index=idx,
                )
            if not document.delete_node(target_key):
                return fail(
                    "delete_target_missing",
                    f"Could not delete canonical target {target_key!r}.",
                    index=idx,
                )
            live_ref_to_key.pop(edit.ref, None)
            after_insert_cursor.pop(edit.ref, None)
            executed_indices.add(idx)
            add_changed([target_key])
            continue

        if edit.action == "update_title":
            if edit.title is None:
                return fail("missing_title", "update_title requires a title string.", index=idx)
            if edit.xml and edit.xml.strip():
                return fail(
                    "unexpected_xml_for_update_title",
                    "update_title must set xml to null.",
                    index=idx,
                )
            target_key = live_ref_to_key[edit.ref]
            node = document.find(target_key)
            if node is None:
                return fail("unknown_root", f"Target {target_key!r} does not exist.", index=idx)
            node.title = edit.title.strip() or None
            executed_indices.add(idx)
            add_changed([target_key])
            continue

        if edit.action == "replace":
            if not edit.xml or not edit.xml.strip():
                return fail("missing_xml", "replace requires non-empty canonical xml.", index=idx)
            target_key = live_ref_to_key[edit.ref]
            if target_key in live_shell_only:
                return fail(
                    "cannot_replace_pruned_container",
                    (
                        f"Container {target_key!r} has unshown descendants; "
                        "use update_title, rename, insert, or target a fully shown child node."
                    ),
                    index=idx,
                )
            res = CanonicalXmlRewriteApplier(
                document=document,
                ref_to_key=live_ref_to_key,
                operation_action="recast",
                operation_scope="structure",
                preserve_existing_descendants=False,
            ).apply(
                root_ref=edit.ref,
                xml=edit.xml.strip(),
            )
            repairs.extend(res.repairs)
            if res.status != "applied":
                issues = [
                    CanonicalPayloadValidationIssue(
                        code=issue.code,
                        message=issue.message,
                        action_index=idx,
                    )
                    for issue in res.issues
                ] or [
                    CanonicalPayloadValidationIssue(
                        code="replace_failed",
                        message=f"Could not replace {target_key!r}.",
                        action_index=idx,
                    )
                ]
                return CanonicalPayloadApplyResult(
                    status="validation_failed",
                    issues=issues,
                    repairs=repairs,
                )
            executed_indices.add(idx)
            add_changed(res.changed_keys)
            continue

        if edit.action == "insert":
            if not edit.xml or not edit.xml.strip():
                return fail("missing_xml", "insert requires non-empty canonical xml.", index=idx)
            if edit.relation not in {"before", "after", "inside_start", "inside_end"}:
                return fail(
                    "missing_insert_relation",
                    "insert requires relation in {'before', 'after', 'inside_start', 'inside_end'}.",
                    index=idx,
                )
            parsed = _parse_canonical_xml(edit.xml.strip())
            repairs.extend(parsed.repairs)
            if parsed.issue is not None or parsed.element is None:
                issue = parsed.issue or CanonicalPayloadValidationIssue(
                    "invalid_xml", "The XML parser did not return a root element."
                )
                return fail(issue.code, issue.message, index=idx)

            ref_key = live_ref_to_key[edit.ref]
            if edit.relation in {"before", "after"}:
                parent_key = document.parent_key(ref_key)
            else:
                parent_key = ref_key

            if parent_key is None:
                parent_payload_type = "body"
            else:
                parent_node = document.find(parent_key)
                if parent_node is None:
                    return fail(
                        "unknown_parent",
                        f"Insert parent {parent_key!r} does not exist.",
                        index=idx,
                    )
                parent_payload_type = _payload_type_for_node_type(parent_node.node_type)

            try:
                new_node = _xml_element_to_node(parsed.element, parent_key=parent_key)
            except ValueError as exc:
                return fail("invalid_canonical_xml", str(exc), index=idx)

            node_payload_type = _payload_type_for_node_type(new_node.node_type)
            if node_payload_type not in _BODY_ALLOWED_CHILDREN.get(parent_payload_type, set()):
                return fail(
                    "illegal_child_type",
                    f"{node_payload_type} is not allowed below {parent_payload_type}.",
                    index=idx,
                )
            tree_issues = _validate_canonical_node_tree(new_node, parent_type=None)
            if tree_issues:
                first_issue = tree_issues[0]
                return fail(first_issue.code, first_issue.message, index=idx)

            if document.find(new_node.key) is not None:
                for future_idx in range(idx + 1, len(edits)):
                    if future_idx in executed_indices:
                        continue
                    future_edit = edits[future_idx]
                    if future_edit.action == "rename" and live_ref_to_key.get(future_edit.ref) == new_node.key:
                        pending_batch = collect_rename_batch(future_idx)
                        err = execute_rename_batch(pending_batch)
                        if err is not None:
                            return err
                        break

            if document.find(new_node.key) is not None:
                return fail(
                    "insert_target_exists",
                    f"Insert target {new_node.key!r} already exists.",
                    index=idx,
                )

            ref_key = live_ref_to_key[edit.ref]
            if edit.relation == "after":
                anchor_key = after_insert_cursor.get(edit.ref, ref_key)
            elif edit.relation == "before":
                anchor_key = ref_key
            else:
                anchor_key = ref_key

            if not document.insert_node(
                new_node,
                parent_key=parent_key,
                anchor_key=anchor_key,
                relation=edit.relation,
            ):
                return fail(
                    "insert_failed",
                    f"Could not insert {new_node.key!r}.",
                    index=idx,
                )
            if edit.relation == "after":
                after_insert_cursor[edit.ref] = new_node.key
            executed_indices.add(idx)
            add_changed([item.key for item in _iter_subtree(new_node)])
            continue

        return fail("unsupported_action", f"Unsupported edit action {edit.action!r}.", index=idx)

    return CanonicalPayloadApplyResult(
        status="applied",
        changed_keys=changed_keys,
        repairs=repairs,
    )


@dataclass(frozen=True)
class _NodeDirectValidationFeedback:
    attempt_index: int
    issues: list[dict[str, object]]
    repairs: list[dict[str, str | None]]
    response_json: str


def _render_node_direct_validation_feedback(
    feedback: list[_NodeDirectValidationFeedback],
) -> str:
    lines = [
        "Die vorige Antwort wurde noch nicht angewendet, weil mindestens eine Operation die deterministische XML-/Strukturvalidierung nicht bestanden hat.",
        "Korrigiere die `edits`-Liste für die aktuell angegebene Änderungseinheit (beachte die zulässigen Kind-Elemente, vollständigen Zielknoten-Tags bei `replace`/`insert`, eindeutigen Ziel-Bezeichner und gültigen `ref`-Attribute aus dem gezeigten XML-Ausschnitt) und gib wieder ausschließlich gültiges JSON zurück.",
        "",
        "Korrekturfeedback:",
    ]
    for item in feedback:
        lines.append(f"\nVersuch {item.attempt_index}: trigger=deterministic_validation")
        for issue in item.issues:
            action_idx = issue.get("action_index")
            where = f" (edits[{action_idx}])" if action_idx is not None else ""
            lines.append(f"- {issue.get('code')}{where}: {issue.get('message')}")
        for repair in item.repairs:
            lines.append(f"- repair {repair.get('code')}: {repair}")
        if item.response_json:
            lines.append("Vorherige JSON-Antwort:")
            lines.append("```json")
            lines.append(_truncate(item.response_json, limit=12_000))
            lines.append("```")
    return "\n".join(lines)


class NodeDirectMaterializer:
    """Structured node-level edit materializer per amendment unit; optional validation-only revisions."""

    def __init__(
        self,
        *,
        runner: CanonicalStructuredRunner,
        book: NodeDirectBook,
        prompt_renderer: NodeDirectPromptRenderer | None = None,
        xml_renderer: CanonicalPromptRenderer | None = None,
        request_namespace: str | None = None,
        max_validation_revisions: int = 0,
    ) -> None:
        if max_validation_revisions < 0:
            raise ValueError("max_validation_revisions must be >= 0")
        self._runner = runner
        self._book = book
        self._prompt_renderer = prompt_renderer or NodeDirectPromptRenderer()
        self._xml_renderer = xml_renderer or CanonicalPromptRenderer(include_refs=True)
        self._request_namespace = request_namespace or "canonical"
        self._max_validation_revisions = max_validation_revisions

    def _logical_request_id(
        self,
        *,
        request_scope: str | None,
        op_id: str,
        attempt_index: int = 1,
    ) -> str:
        parts = [self._request_namespace]
        if request_scope is not None:
            normalized = request_scope.strip()
            if not normalized:
                raise ValueError("request_scope must not be blank")
            parts.append(normalized)
        parts.extend((op_id, "materialize", str(attempt_index)))
        return ":".join(parts)

    def _spec_for_op(self, *, document: CanonicalLawDocument, op: CleanStep1Op) -> NodeDirectUnitSpec:
        found = self._book.specs.get((op.document_id, op.unit_id))
        if found is not None:
            return found
        paragraphs = tuple(
            path.segments[0].type.value + ":" + path.segments[0].identifier
            for path in (*op.affected_targets, *op.result_targets)
            if path.segments and path.segments[0].type.value == "Paragraph"
        )
        scope = load_canonical_application_scope_config()
        return NodeDirectUnitSpec(
            unit_id=op.unit_id or op.op_id,
            document_id=op.document_id,
            law=document.law,
            include_toc=scope.include_toc_for_law(document.law),
            framing_context_text=None,
            priority_paragraphs=paragraphs,
            secondary_paragraphs=(),
            paragraph_ranges=(),
            toc_queries=(),
            chapter_targets=(),
            has_recast_or_repeal_phrase=False,
        )

    async def materialize(
        self,
        *,
        document: CanonicalLawDocument,
        op: CleanStep1Op,
        amendment_text: str,
        preferred_target_keys: list[str] | None = None,
        rewrite_root_key_override: str | None = None,
        task_hint_override: str | None = None,
        transaction_kind: CanonicalTransactionKind | None = None,
        request_scope: str | None = None,
        outside_given_targets: Callable[[CanonicalLawDocument, CanonicalLawDocument], list[str]]
        | None = None,
    ) -> CanonicalMaterializationOutcome:
        del (
            preferred_target_keys,
            rewrite_root_key_override,
            task_hint_override,
            transaction_kind,
            outside_given_targets,
        )
        spec = self._spec_for_op(document=document, op=op)
        selection = select_node_direct_context(
            document=document,
            spec=spec,
            renderer=self._xml_renderer,
        )
        if not selection.view.ref_to_key:
            return CanonicalMaterializationOutcome(
                op_id=op.op_id,
                result=CanonicalMutationResult(
                    op_id=op.op_id,
                    status="needs_review",
                    transaction_type="review",
                    errors=[
                        {
                            "code": "canonical_context_empty",
                            "message": "No canonical prompt context could be selected from the live statute tree.",
                        }
                    ],
                ),
                selected_keys=selection.selected_keys,
                decision="needs_review",
                reason="No canonical prompt context could be selected.",
                debug={"baseline": NODE_DIRECT_BASELINE_VERSION},
            )

        base_messages = self._prompt_renderer.render(
            amendment_text=amendment_text,
            canonical_xml=selection.view.xml,
            framing_context_text=spec.framing_context_text,
        )
        debug_prompt: dict[str, object] = {
            "baseline": NODE_DIRECT_BASELINE_VERSION,
            "max_validation_revisions": self._max_validation_revisions,
            "prompt": {
                "context_xml": _truncate(selection.view.xml, limit=20_000),
                "context_xml_chars": len(selection.view.xml),
                "context_xml_truncated": len(selection.view.xml) > 20_000,
                "framing_context_text": spec.framing_context_text,
            },
            "ref_to_key": dict(sorted(selection.view.ref_to_key.items())),
            "shell_only_keys": sorted(selection.shell_only_keys),
        }

        retry_feedback: list[_NodeDirectValidationFeedback] = []
        attempts: list[dict[str, object]] = []

        for attempt_index in range(1, self._max_validation_revisions + 2):
            messages = (
                [dict(m) for m in base_messages]
                if not retry_feedback
                else [
                    *[dict(m) for m in base_messages],
                    {
                        "role": "user",
                        "content": _render_node_direct_validation_feedback(retry_feedback),
                    },
                ]
            )
            raw_response = await self._runner.run_structured_messages(
                role="step",
                extractor_name="application_canonical_tx",
                step_name="canonical_apply_rewrite",
                prompt_name="canonical_node_direct_edit",
                prompt_version="v1",
                messages=messages,
                output_type=NodeDirectEditResponse,
                logical_request_id=self._logical_request_id(
                    request_scope=request_scope,
                    op_id=op.op_id,
                    attempt_index=attempt_index,
                ),
            )
            response = (
                raw_response
                if isinstance(raw_response, NodeDirectEditResponse)
                else NodeDirectEditResponse.model_validate(raw_response)
            )
            response_summary: dict[str, object] = {
                "decision": response.decision,
                "reason": response.reason,
                "edit_count": len(response.edits),
                "edits": [edit.model_dump(mode="json") for edit in response.edits],
            }
            debug_base: dict[str, object] = {
                **debug_prompt,
                "response": response_summary,
            }

            if response.decision != "apply":
                attempts.append(
                    {
                        "attempt_index": attempt_index,
                        "trigger": "initial" if attempt_index == 1 else "deterministic_validation",
                        "status": response.decision,
                        "response": response_summary,
                    }
                )
                return CanonicalMaterializationOutcome(
                    op_id=op.op_id,
                    result=CanonicalMutationResult(
                        op_id=op.op_id,
                        status=response.decision,
                        transaction_type="review",
                        errors=[
                            {
                                "code": f"canonical_node_direct_edit_{response.decision}",
                                "message": response.reason or response.decision,
                            }
                        ],
                    ),
                    selected_keys=selection.selected_keys,
                    decision=response.decision,
                    reason=response.reason,
                    debug={
                        **debug_base,
                        "attempts": attempts,
                        "accepted_attempt_index": None,
                    },
                )

            trial_document = document.copy_deep()
            applied = apply_node_direct_edits(
                document=trial_document,
                edits=response.edits,
                ref_to_key=selection.view.ref_to_key,
                shell_only_keys=selection.shell_only_keys,
            )
            errors = [_dump_validation_issue(issue) for issue in applied.issues]
            attempts.append(
                {
                    "attempt_index": attempt_index,
                    "trigger": "initial" if attempt_index == 1 else "deterministic_validation",
                    "status": applied.status,
                    "changed_key_count": len(applied.changed_keys),
                    "repairs": applied.repairs,
                    "validation_issues": errors,
                    "response": response_summary,
                }
            )
            if applied.status != "applied":
                if attempt_index <= self._max_validation_revisions:
                    retry_feedback.append(
                        _NodeDirectValidationFeedback(
                            attempt_index=attempt_index,
                            issues=errors,
                            repairs=applied.repairs,
                            response_json=response.model_dump_json(indent=2),
                        )
                    )
                    continue
                return CanonicalMaterializationOutcome(
                    op_id=op.op_id,
                    result=CanonicalMutationResult(
                        op_id=op.op_id,
                        status="needs_review",
                        transaction_type="node_direct_edit",
                        errors=errors,
                    ),
                    selected_keys=selection.selected_keys,
                    decision=response.decision,
                    reason=response.reason,
                    debug={
                        **debug_base,
                        "attempts": attempts,
                        "accepted_attempt_index": None,
                        "repairs": applied.repairs,
                        "validation_issues": errors,
                        "atomic_shadow": {
                            "committed": False,
                            "partial_apply_allowed": False,
                        },
                    },
                )

            document.nodes = trial_document.nodes
            status = "applied_verified" if applied.changed_keys else "applied_no_effect"
            return CanonicalMaterializationOutcome(
                op_id=op.op_id,
                result=CanonicalMutationResult(
                    op_id=op.op_id,
                    status=status,
                    transaction_type="node_direct_edit",
                    changed_keys=applied.changed_keys,
                ),
                selected_keys=selection.selected_keys,
                decision=response.decision,
                reason=response.reason,
                changed_keys=applied.changed_keys,
                debug={
                    **debug_base,
                    "attempts": attempts,
                    "accepted_attempt_index": attempt_index,
                    "repairs": applied.repairs,
                    "atomic_shadow": {
                        "committed": True,
                        "partial_apply_allowed": False,
                    },
                },
            )
        raise AssertionError("unreachable validation revision loop exit")


__all__ = [
    "NODE_DIRECT_BASELINE_VERSION",
    "NODE_DIRECT_TASK_INSTRUCTION",
    "NODE_DIRECT_TASK_TITLE",
    "NodeDirectBook",
    "NodeDirectEditResponse",
    "NodeDirectMaterializer",
    "NodeDirectPromptRenderer",
    "NodeDirectStep1Planner",
    "NodeDirectUnitSpec",
    "NodeDirectXmlEdit",
    "apply_node_direct_edits",
    "build_unit_spec",
    "select_node_direct_context",
]
