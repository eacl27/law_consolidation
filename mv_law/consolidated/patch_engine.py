from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

from lxml import etree
from pydantic import BaseModel, ConfigDict, Field

from mv_law.consolidated.document import ConsolidatedLawDocument
from mv_law.consolidated.identifiers import (
    paragraph_range_tokens,
)
from mv_law.consolidated.structure import LawElement, LawStructureType, ParagraphIdentifier
from mv_law.consolidated.target_resolution import resolve_deepest_path
from mv_law.consolidated.xml_utils import remove_keep_tail


# ---------
# XML sanitization helpers (LLM output)
# ---------

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
_NUL_HEX_BYTE_RE = re.compile(r"\x00([0-9a-fA-F]{2})")


def sanitize_model_xml(s: str) -> str:
    """
    Best-effort sanitize XML fragments coming from an LLM.

    Observed failure mode: some model outputs contain sequences like:
      NUL + "a7"  (intended: § / U+00A7)
      NUL + "e4"  (intended: ä / U+00E4)
    i.e. the model tries to emit byte-style escapes, but the backslash is missing and we receive
    literal NUL control characters followed by hex digits. If we simply *remove* control chars,
    we lose semantic content (e.g. "§" becomes "a7"), which can break paragraph detection and
    downstream structure parsing (e.g. Paragraph becomes Block).

    Strategy:
    - First, decode occurrences of NUL + two hex digits into the corresponding U+00XX character.
    - Then remove remaining XML 1.0 illegal control characters defensively.
    """
    if not s:
        return ""

    def _decode_nul_hex(m: re.Match) -> str:
        try:
            return chr(int(m.group(1), 16))
        except Exception:
            return ""

    s = _NUL_HEX_BYTE_RE.sub(_decode_nul_hex, s)
    s = _CONTROL_CHARS_RE.sub("", s)
    return s


# ---------
# Pydantic models (engine-level patch actions)
# ---------

PatchTargetType = Literal["Chapter", "TOC", "Block", "Paragraph", "Absatz", "Satz", "Nummer", "Buchstabe"]
DeleteMode = Literal["mark_weggefallen", "physical_renumber", "physical_preserve_numbers"]


class PatchTargetPathSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: PatchTargetType
    index: str

    def to_law_type(self) -> LawStructureType:
        return LawStructureType(self.type)


class PatchTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: list[PatchTargetPathSegment] = Field(..., min_length=1)


class UpdateAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["update"] = "update"
    target: PatchTarget
    xml: str = Field(..., description="Replacement XML. Must have exactly one top-level element.")


class DeleteAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["delete"] = "delete"
    target: PatchTarget
    mark_weggefallen: bool = Field(
        default=False,
        description="If True and target is an Absatz, replace content with '(N) (weggefallen)' instead of deleting. "
        "Use this when the Absatz should be marked as removed but subsequent Absätze keep their numbering.",
    )
    delete_mode: DeleteMode | None = Field(
        default=None,
        description=(
            "Optional deterministic Absatz-delete mode. When unset, mark_weggefallen preserves the old behavior: "
            "true marks the Absatz as weggefallen, false physically deletes and renumbers siblings."
        ),
    )


class AddAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["add"] = "add"
    insert_after: PatchTarget = Field(..., description="Insert as sibling after this target.")
    xml: str = Field(..., description="XML fragment to insert (may contain multiple top-level elements).")


class MoveAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["move"] = "move"
    target: PatchTarget = Field(..., description="The existing node to move (as a sibling).")
    insert_after: PatchTarget = Field(..., description="Insert the node as sibling after this target.")
    rename_to: str | None = Field(
        default=None,
        description=(
            "Optional new identifier for the moved node (move+rename). "
            "For Nummer/Buchstabe this updates the paired <DT> label."
        ),
    )


class RenameAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["rename"] = "rename"
    target: PatchTarget
    rename_to: str = Field(..., description="New identifier for the target (e.g. Paragraph number without §).")


PatchAction = UpdateAction | DeleteAction | AddAction | MoveAction | RenameAction


def resolve_deepest_target(structure, target: PatchTarget) -> tuple[LawElement | None, PatchTarget]:
    """
    Resolve `target.path` in the given structure tree, truncating silently to the deepest existing prefix.
    Returns (resolved_element_or_None, resolved_target).
    """
    path = list(target.path or [])
    if not path:
        return None, target
    el, resolved_path = resolve_deepest_path(structure, path, allow_toc_sentinel=True, chapter_match_mode="kennzahl_or_bez")
    return el, PatchTarget(path=list(resolved_path))


def _target_path_equal(left: PatchTarget, right: PatchTarget) -> bool:
    if len(left.path) != len(right.path):
        return False
    return all(
        lseg.type == rseg.type and str(lseg.index) == str(rseg.index)
        for lseg, rseg in zip(left.path, right.path, strict=False)
    )


def _target_with_last_index(target: PatchTarget, index: str) -> PatchTarget | None:
    path = list(target.path or [])
    if not path:
        return None
    path[-1] = PatchTargetPathSegment(type=path[-1].type, index=str(index))
    return PatchTarget(path=path)


def parse_xml_fragment(xml_fragment: str) -> list[etree._Element]:
    """
    Parse XML fragment that may contain multiple top-level elements by wrapping.
    Returns a list of etree elements.
    """
    # Some model outputs occasionally contain illegal XML 1.0 control chars (e.g. NUL \x00),
    # or NUL+hex sequences (e.g. "\x00a7") which we can decode back to U+00A7 ("§").
    xml_fragment = sanitize_model_xml(xml_fragment or "")
    wrapped = f"<wrapper>{xml_fragment}</wrapper>"
    root = etree.fromstring(wrapped.encode("utf-8"))
    out: list[etree._Element] = []
    for n in list(root):
        if isinstance(n, etree._Element):
            out.append(n)
    return out


def _delete_with_dt_if_dd(node: etree._Element) -> None:
    # Special case for DL lists: remove label DT if present immediately before DD.
    if node.tag != "DD":
        remove_keep_tail(node)
        return
    prev = node.getprevious()
    if prev is not None and isinstance(prev, etree._Element) and prev.tag == "DT":
        remove_keep_tail(prev)
    remove_keep_tail(node)


def _paired_dt_for_dd(node: etree._Element) -> etree._Element | None:
    if node.tag != "DD":
        return None
    prev = node.getprevious()
    while prev is not None and isinstance(prev, etree._Element) and prev.tag != "DT":
        prev = prev.getprevious()
    if prev is not None and isinstance(prev, etree._Element) and prev.tag == "DT":
        return prev
    return None


def _list_item_label_for_rename(rename_to: str, old_label: str | None = None) -> str:
    value = rename_to.strip()
    if not value:
        return value
    if value.endswith((".", ")")):
        return value
    if value[0].isdigit():
        return f"{value}."
    if value[0].isalpha():
        return f"{value})"
    old = (old_label or "").strip()
    if old.endswith("."):
        return f"{value}."
    if old.endswith(")"):
        return f"{value})"
    return value


def _chapter_gliederungseinheit(node: etree._Element) -> etree._Element | None:
    if node.tag == "gliederungseinheit":
        return node
    if node.tag != "norm":
        return None
    nodes = list(node.xpath("./metadaten/gliederungseinheit"))
    if nodes and isinstance(nodes[0], etree._Element):
        return nodes[0]
    return None


def _norm_text_node(node: etree._Element) -> etree._Element | None:
    if node.tag == "text":
        return node
    if node.tag != "norm":
        return None
    nodes = list(node.xpath("./textdaten/text"))
    if nodes and isinstance(nodes[0], etree._Element):
        return nodes[0]
    return None


def _norm_toc_node(node: etree._Element) -> etree._Element | None:
    if node.tag == "TOC":
        return node
    if node.tag != "norm":
        return None
    nodes = list(node.xpath("./textdaten/text/TOC"))
    if nodes and isinstance(nodes[0], etree._Element):
        return nodes[0]
    return None


# Regex to match Absatz number prefix like "(1)", "(2)", "(1a)", etc.
# Groups: (1) = full prefix like "1" or "1a", (2) = number part, (3) = optional letter
_ABSATZ_PREFIX_RE = re.compile(r"^\((\d+)([a-z])?\)\s*")

# Regex to match only "(1)" prefix (spurious single-absatz numbering)
_SPURIOUS_ONE_PREFIX_RE = re.compile(r"^\(1\)\s*")


def _renumber_absatz_siblings(parent: etree._Element) -> None:
    """
    Renumber all <P> elements within the parent that have an Absatz prefix (N) or (Na).

    After deleting an Absatz, the remaining Absätze need to be renumbered correctly:
    - Main numbers (1, 2, 3, ...) are renumbered sequentially
    - Letter suffixes (a, b, c, ...) within a group are renumbered sequentially

    Example: If (2) is deleted from [(1), (1a), (2), (3), (3a), (3b)]:
    - (1) stays (1), (1a) stays (1a)
    - (3) becomes (2), (3a) becomes (2a), (3b) becomes (2b)

    Example: If (3a) is deleted from [(3), (3a), (3b)]:
    - (3) stays (3), (3b) becomes (3a)
    """
    # Find all direct <P> children (Absätze are direct children of Content)
    p_elements = [child for child in parent if isinstance(child, etree._Element) and child.tag == "P"]

    # Parse all Absätze: list of (element, original_num, original_letter_or_None)
    parsed: list[tuple[etree._Element, int, str | None]] = []
    for p in p_elements:
        text = p.text or ""
        match = _ABSATZ_PREFIX_RE.match(text)
        if match:
            num = int(match.group(1))
            letter = match.group(2)  # None if no letter
            parsed.append((p, num, letter))

    if not parsed:
        return

    # Group by original main number to detect letter sequences
    # We need to track which main numbers exist and renumber them
    main_numbers_seen: set[int] = set()
    for _, num, _ in parsed:
        main_numbers_seen.add(num)

    # Create mapping from old main numbers to new main numbers
    sorted_main = sorted(main_numbers_seen)
    main_num_mapping: dict[int, int] = {}
    new_num = 1
    for old_num in sorted_main:
        main_num_mapping[old_num] = new_num
        new_num += 1

    # Now renumber each Absatz
    # For letter suffixes, we need to renumber within each group
    # Group elements by their (new) main number
    from collections import defaultdict

    groups: dict[int, list[tuple[etree._Element, str | None]]] = defaultdict(list)
    for p, old_num, letter in parsed:
        new_main = main_num_mapping[old_num]
        groups[new_main].append((p, letter))

    # Renumber each group
    for new_main, elements in groups.items():
        # Separate main absatz (no letter) from sub-absätze (with letter)
        main_absatz = [(p, letter) for p, letter in elements if letter is None]
        sub_absaetze = [(p, letter) for p, letter in elements if letter is not None]

        # Renumber main absatz (should be at most one)
        for p, _ in main_absatz:
            text = p.text or ""
            p.text = _ABSATZ_PREFIX_RE.sub(f"({new_main}) ", text)

        # Renumber sub-absätze with sequential letters
        sub_absaetze_sorted = sorted(sub_absaetze, key=lambda x: x[1] or "")
        for idx, (p, _) in enumerate(sub_absaetze_sorted):
            new_letter = chr(ord("a") + idx)
            text = p.text or ""
            p.text = _ABSATZ_PREFIX_RE.sub(f"({new_main}{new_letter}) ", text)


def _has_absatz_numbering(node: etree._Element) -> bool:
    """
    Check if an XML element (norm or Content) uses Absatz numbering.

    Returns True if:
    - There are multiple <P> elements with (N) prefixes, OR
    - There's at least one <P> with a prefix other than (1)

    Returns False if there's only one <P> without numbering or only with (1).
    """
    # Find all <P> elements (recursively for norm, direct for Content)
    if node.tag == "norm":
        p_elements = list(node.xpath(".//Content/P"))
    elif node.tag == "Content":
        p_elements = [child for child in node if isinstance(child, etree._Element) and child.tag == "P"]
    else:
        p_elements = list(node.xpath(".//P")) if hasattr(node, "xpath") else []

    if not p_elements:
        return False

    # Count P elements with Absatz prefixes
    prefixed_count = 0
    has_non_one_prefix = False

    for p in p_elements:
        if not isinstance(p, etree._Element):
            continue
        text = p.text or ""
        match = _ABSATZ_PREFIX_RE.match(text)
        if match:
            prefixed_count += 1
            # Check if it's not just "(1)" - either different number or has a letter suffix
            num = match.group(1)
            letter = match.group(2)
            if num != "1" or letter is not None:
                has_non_one_prefix = True

    # If there are multiple prefixed Absätze or any non-(1) prefix, it uses numbering
    return prefixed_count > 1 or has_non_one_prefix


def _strip_spurious_absatz_one_prefix(node: etree._Element, reference_node: etree._Element | None) -> None:
    """
    Strip spurious (1) prefix from <P> elements if the reference doesn't use Absatz numbering.

    This fixes the LLM hallucination where it adds (1) to paragraphs that have only one Absatz.
    """
    # Check if reference uses numbering
    if reference_node is not None and _has_absatz_numbering(reference_node):
        return  # Reference uses numbering, keep (1) if present

    # Find all <P> elements in the node
    if node.tag == "P":
        p_elements = [node]
    elif node.tag == "norm":
        p_elements = list(node.xpath(".//Content/P"))
    elif node.tag == "Content":
        p_elements = [child for child in node if isinstance(child, etree._Element) and child.tag == "P"]
    else:
        p_elements = list(node.xpath(".//P")) if hasattr(node, "xpath") else []

    # If there's only one <P> with (1) prefix, strip it
    prefixed_ones = []
    for p in p_elements:
        if not isinstance(p, etree._Element):
            continue
        text = p.text or ""
        if _SPURIOUS_ONE_PREFIX_RE.match(text):
            prefixed_ones.append(p)

    # Only strip if there's exactly one <P> with (1) and no other prefixed P elements
    if len(prefixed_ones) == 1:
        other_prefixed = sum(
            1 for p in p_elements
            if isinstance(p, etree._Element)
            and _ABSATZ_PREFIX_RE.match(p.text or "")
            and p not in prefixed_ones
        )
        if other_prefixed == 0:
            # Safe to strip the spurious (1)
            p = prefixed_ones[0]
            p.text = _SPURIOUS_ONE_PREFIX_RE.sub("", p.text or "")


def _is_weggefallen_norm(norm: etree._Element) -> bool:
    """
    Best-effort detection whether a paragraph norm is a weggefallen-placeholder.

    In the dataset this appears mainly as:
    - <metadaten><titel>(weggefallen)</titel></metadaten> with empty <Content><P/></Content>
    - or sometimes a text-level marker like <P>(weggefallen)</P> without a titel.
    """
    try:
        titel = (norm.findtext(".//metadaten/titel") or "").strip().lower()
        if "weggefallen" in titel:
            return True
        content = norm.find(".//textdaten/text/Content")
        if content is not None:
            txt = etree.tostring(content, encoding="unicode", method="text").strip().lower()
            if "weggefallen" in txt:
                return True
    except Exception:
        return False
    return False


def _ensure_weggefallen_norm(norm: etree._Element) -> None:
    """
    Mutate an existing <norm> into a weggefallen placeholder:
    - ensure <metadaten><titel format="XML">(weggefallen)</titel>
    - ensure <textdaten><text format="XML"><Content><P/></Content>...</text>
    """
    # metadaten/titel
    md = norm.find("metadaten")
    if md is None:
        md = etree.SubElement(norm, "metadaten")
    titel_el = md.find("titel")
    if titel_el is None:
        titel_el = etree.SubElement(md, "titel")
    titel_el.set("format", "XML")
    titel_el.text = "(weggefallen)"

    # textdaten/text/Content
    td = norm.find("textdaten")
    if td is None:
        td = etree.SubElement(norm, "textdaten")
    text_el = td.find("text")
    if text_el is None:
        text_el = etree.SubElement(td, "text")
    if not (text_el.get("format") or "").strip():
        text_el.set("format", "XML")
    content = text_el.find("Content")
    if content is None:
        content = etree.SubElement(text_el, "Content")
    content.clear()
    etree.SubElement(content, "P")

    # Keep dataset shape: ensure <fussnoten/> exists under textdaten.
    if td.find("fussnoten") is None:
        etree.SubElement(td, "fussnoten")


def _set_enbez(norm: etree._Element, enbez: str) -> None:
    md = norm.find("metadaten")
    if md is None:
        md = etree.SubElement(norm, "metadaten")
    enbez_el = md.find("enbez")
    if enbez_el is None:
        enbez_el = etree.SubElement(md, "enbez")
    enbez_el.text = enbez


def _paragraph_bounds(pid: ParagraphIdentifier) -> tuple[str, str] | None:
    if not isinstance(pid, ParagraphIdentifier) or not pid.start:
        return None
    if pid.is_range:
        if not pid.end:
            return None
        return (pid.start, pid.end)
    return (pid.start, pid.start)


def _weggefallen_enbez_for_bounds(start: str, end: str, *, prefix_xxxx: bool) -> str:
    prefix = "(XXXX) " if prefix_xxxx else ""
    if ParagraphIdentifier._compare_paragraphs(start, end) == 0:
        return f"{prefix}§ {start}"
    return f"{prefix}§§ {start} bis {end}"


def _min_para(a: str, b: str) -> str:
    return a if ParagraphIdentifier._compare_paragraphs(a, b) <= 0 else b


def _max_para(a: str, b: str) -> str:
    return a if ParagraphIdentifier._compare_paragraphs(a, b) >= 0 else b


def _has_xxxx_prefix(raw: str) -> bool:
    r = (raw or "").strip()
    return r.startswith("(XXXX)") or "(XXXX)" in r


def _xpath_sort_key(xpath: str) -> tuple[int, ...]:
    """
    Best-effort sortable key for document order stability.
    Extracts all bracket indices (...[12]...) in order; missing => empty tuple.
    """
    nums = [int(m) for m in re.findall(r"\[(\d+)\]", xpath or "")]
    return tuple(nums)


@dataclass(frozen=True)
class _ParagraphNorm:
    element: LawElement
    norm: etree._Element
    identifier: ParagraphIdentifier


def _paragraph_norms(doc: ConsolidatedLawDocument) -> list[_ParagraphNorm]:
    items: list[_ParagraphNorm] = []
    for paragraph in list(doc.structure.paragraphs or []):
        pid = getattr(paragraph, "identifier", None)
        if not isinstance(pid, ParagraphIdentifier):
            continue
        xpath = getattr(paragraph, "xpath", "") or ""
        if not xpath:
            continue
        nodes = doc.xml_tree.xpath(xpath)
        if not nodes or not isinstance(nodes[0], etree._Element):
            continue
        norm = nodes[0]
        if norm.tag != "norm":
            continue
        items.append(_ParagraphNorm(element=paragraph, norm=norm, identifier=pid))
    return items


def _canonicalize_weggefallen_paragraph_ranges(doc: ConsolidatedLawDocument) -> bool:
    """
    Keep `(weggefallen)` paragraph ranges consistent after concrete paragraph inserts.

    If the XML contains a range placeholder like `§§ 899 bis 915h (weggefallen)`
    and concrete paragraph norms inside that range, the placeholder is shrunk,
    split, or removed so the resulting structure describes the actual view.
    """
    changed = False
    items = _paragraph_norms(doc)
    concrete_tokens: set[str] = set()
    for item in items:
        pid = item.identifier
        if pid.is_range or not pid.start:
            continue
        if _is_weggefallen_norm(item.norm):
            continue
        concrete_tokens.add(pid.start)

    if not concrete_tokens:
        return False

    for item in list(items):
        pid = item.identifier
        bounds = _paragraph_bounds(pid)
        if bounds is None or not pid.is_range:
            continue
        if not _is_weggefallen_norm(item.norm):
            continue
        tokens = paragraph_range_tokens(bounds[0], bounds[1])
        if not tokens:
            continue
        filled = set(tokens) & concrete_tokens
        if not filled:
            continue

        remaining_groups: list[list[str]] = []
        current: list[str] = []
        for token in tokens:
            if token in filled:
                if current:
                    remaining_groups.append(current)
                    current = []
                continue
            current.append(token)
        if current:
            remaining_groups.append(current)

        parent = item.norm.getparent()
        if parent is None:
            continue
        prefix_xxxx = _has_xxxx_prefix(pid.raw or "")

        if not remaining_groups:
            remove_keep_tail(item.norm)
            changed = True
            continue

        first_group = remaining_groups[0]
        _set_enbez(
            item.norm,
            _weggefallen_enbez_for_bounds(first_group[0], first_group[-1], prefix_xxxx=prefix_xxxx),
        )
        _ensure_weggefallen_norm(item.norm)
        changed = True

        insert_after = item.norm
        for group in remaining_groups[1:]:
            clone = deepcopy(item.norm)
            _set_enbez(
                clone,
                _weggefallen_enbez_for_bounds(group[0], group[-1], prefix_xxxx=prefix_xxxx),
            )
            _ensure_weggefallen_norm(clone)
            clone.tail = item.norm.tail
            parent.insert(list(parent).index(insert_after) + 1, clone)
            insert_after = clone

    if changed:
        doc.sync_structure()
    return changed


@dataclass(frozen=True)
class ApplyResult:
    action: PatchAction
    ok: bool
    reason: str | None = None


class PatchApplyError(Exception):
    """
    Structured patch-application error for a single action.
    """

    def __init__(
        self,
        *,
        action: PatchAction,
        reason: str,
        resolved_target: PatchTarget | None = None,
        xpath: str | None = None,
        details: dict | None = None,
    ):
        super().__init__(reason)
        self.action = action
        self.reason = reason
        self.resolved_target = resolved_target
        self.xpath = xpath
        self.details = details or {}

    def to_dict(self) -> dict:
        return {
            "reason": self.reason,
            "action": getattr(self.action, "model_dump", lambda: self.action)(),
            "resolved_target": getattr(self.resolved_target, "model_dump", lambda: self.resolved_target)(),
            "xpath": self.xpath,
            "details": self.details,
        }


class PatchApplyBatchError(Exception):
    """
    Structured batch error containing one or more PatchApplyError entries.

    `partial_doc` is the document state after attempting the full batch (best-effort),
    consistent with the non-raising apply behavior.
    """

    def __init__(self, *, errors: list[PatchApplyError], partial_doc: ConsolidatedLawDocument | None):
        super().__init__(f"{len(errors)} patch action(s) failed")
        self.errors = errors
        self.partial_doc = partial_doc

    def to_dict(self) -> dict:
        return {"count": len(self.errors), "errors": [e.to_dict() for e in self.errors]}


class ConsolidatedLawPatchEngine:
    """
    Apply structured patch actions to a *copied* ConsolidatedLawDocument.

    Key properties:
    - resolves targets against the current (post-op) structure before each operation
    - applies a safe ordering: renames, deletes (reverse), updates, moves, then adds
    - keeps XML stable by preserving tails where applicable
    """

    def __init__(self, *, require_same_tag_on_update: bool = True):
        self.require_same_tag_on_update = bool(require_same_tag_on_update)

    def apply_actions_or_raise(
        self,
        base: ConsolidatedLawDocument,
        actions: list[PatchAction],
        *,
        copy_base: bool = True,
    ) -> ConsolidatedLawDocument:
        doc, _results, errors = self._apply_actions_core(base, actions, copy_base=copy_base)
        if errors:
            raise PatchApplyBatchError(errors=errors, partial_doc=doc)
        return doc

    def apply_actions(
        self,
        base: ConsolidatedLawDocument,
        actions: list[PatchAction],
        *,
        copy_base: bool = True,
    ) -> tuple[ConsolidatedLawDocument, list[ApplyResult]]:
        doc, results, _errors = self._apply_actions_core(base, actions, copy_base=copy_base)
        return doc, results

    def _apply_actions_core(
        self,
        base: ConsolidatedLawDocument,
        actions: list[PatchAction],
        *,
        copy_base: bool,
    ) -> tuple[ConsolidatedLawDocument, list[ApplyResult], list[PatchApplyError]]:
        doc = base.copy() if copy_base else base
        results: list[ApplyResult] = []
        errors: list[PatchApplyError] = []

        renames: list[RenameAction] = [a for a in actions if isinstance(a, RenameAction)]
        deletes: list[DeleteAction] = [a for a in actions if isinstance(a, DeleteAction)]
        updates: list[UpdateAction] = [a for a in actions if isinstance(a, UpdateAction)]
        moves: list[MoveAction] = [a for a in actions if isinstance(a, MoveAction)]
        adds: list[AddAction] = [a for a in actions if isinstance(a, AddAction)]

        def sort_key_for_target(t: PatchTarget) -> tuple[int, ...]:
            el, _ = resolve_deepest_target(doc.structure, t)
            return _xpath_sort_key(getattr(el, "xpath", "")) if el else tuple()

        renames_sorted = [r for (_k, r) in sorted([(sort_key_for_target(r.target), r) for r in renames], key=lambda kv: kv[0])]
        deletes_sorted = [
            d for (_k, d) in sorted([(sort_key_for_target(d.target), d) for d in deletes], key=lambda kv: kv[0], reverse=True)
        ]
        updates_sorted = [u for (_k, u) in sorted([(sort_key_for_target(u.target), u) for u in updates], key=lambda kv: kv[0])]
        moves_sorted = [m for (_k, m) in sorted([(sort_key_for_target(m.target), m) for m in moves], key=lambda kv: kv[0])]
        adds_sorted = [
            a for (_k, a) in sorted([(sort_key_for_target(a.insert_after), a) for a in adds], key=lambda kv: kv[0])
        ]

        def record(action: PatchAction, ok: bool, reason: str | None, *, target: PatchTarget | None) -> None:
            results.append(ApplyResult(action=action, ok=ok, reason=reason))
            if ok:
                return
            struct_el, resolved = (None, None)
            try:
                if target is not None:
                    struct_el, resolved = resolve_deepest_target(doc.structure, target)
            except Exception:
                struct_el, resolved = None, None
            xpath = getattr(struct_el, "xpath", None) if struct_el is not None else None
            errors.append(
                PatchApplyError(
                    action=action,
                    reason=reason or "apply_failed",
                    resolved_target=resolved if isinstance(resolved, PatchTarget) else None,
                    xpath=xpath,
                )
            )

        for r in renames_sorted:
            ok, reason = self._rename(doc, r)
            record(r, ok, reason, target=r.target)

        for d in deletes_sorted:
            ok, reason = self._remove(doc, d)
            record(d, ok, reason, target=d.target)

        for u in updates_sorted:
            ok, reason = self._update(doc, u)
            record(u, ok, reason, target=u.target)

        for m in moves_sorted:
            ok, reason = self._move(doc, m)
            record(m, ok, reason, target=m.target)

        for a in adds_sorted:
            ok, reason = self._add(doc, a)
            record(a, ok, reason, target=a.insert_after)

        return doc, results, errors

    def _rename(self, doc: ConsolidatedLawDocument, action: RenameAction) -> tuple[bool, str | None]:
        """
        Deterministic renumber/rename without LLM Step2.

        Supported:
        - Paragraph: update <metadaten><enbez> to '§ {rename_to}'
        - Chapter: update <gliederungskennzahl> if present, else <gliederungsbez> fallback (best-effort)
        """
        struct_el, resolved = resolve_deepest_target(doc.structure, action.target)
        if struct_el is None or not resolved.path:
            return False, "target_not_found"
        if not _target_path_equal(resolved, action.target):
            return False, "target_not_found"

        xpath = getattr(struct_el, "xpath", "") or ""
        nodes = doc.xml_tree.xpath(xpath)
        if not nodes or not isinstance(nodes[0], etree._Element):
            return False, "xpath_not_found"
        node = nodes[0]

        seg = resolved.path[-1]
        rename_to = (action.rename_to or "").strip()
        if not rename_to:
            return False, "empty_rename_to"
        renamed_target = _target_with_last_index(action.target, rename_to)
        if renamed_target is not None and not _target_path_equal(renamed_target, action.target):
            existing_el, existing_resolved = resolve_deepest_target(doc.structure, renamed_target)
            if existing_el is not None and _target_path_equal(existing_resolved, renamed_target):
                return False, "rename_target_collision"

        if seg.type == "Paragraph":
            if node.tag != "norm":
                return False, "not_a_norm"
            _set_enbez(node, f"§ {rename_to}")
            doc.sync_structure()
            return True, None

        if seg.type == "Chapter":
            # Chapter elements are represented as <norm> nodes that contain <metadaten><gliederungseinheit>...</...>.
            # But we keep this flexible and accept direct <gliederungseinheit> too (best-effort).
            ge: etree._Element | None = None
            if node.tag == "norm":
                ge_nodes = list(node.xpath(".//metadaten/gliederungseinheit"))
                if ge_nodes and isinstance(ge_nodes[0], etree._Element):
                    ge = ge_nodes[0]
            elif node.tag == "gliederungseinheit":
                ge = node
            else:
                return False, "not_a_chapter_norm"

            kenn = ge.find("gliederungskennzahl") if ge is not None else None
            if kenn is not None:
                kenn.text = rename_to
            else:
                bez = ge.find("gliederungsbez") if ge is not None else None
                if ge is None:
                    return False, "chapter_gliederungseinheit_missing"
                if bez is None:
                    bez = etree.SubElement(ge, "gliederungsbez")
                bez.text = rename_to
            doc.sync_structure()
            return True, None

        if seg.type == "Absatz":
            if node.tag != "P":
                return False, "not_an_absatz_p"
            text = node.text or ""
            match = _ABSATZ_PREFIX_RE.match(text)
            if not match:
                return False, "absatz_prefix_missing"
            node.text = f"({rename_to}) " + text[match.end() :]
            doc.sync_structure()
            return True, None

        if seg.type in {"Nummer", "Buchstabe"}:
            if node.tag != "DD":
                return False, "not_a_dd"
            dt = _paired_dt_for_dd(node)
            if dt is None:
                return False, "dt_not_found"
            dt.text = _list_item_label_for_rename(rename_to, dt.text)
            doc.sync_structure()
            return True, None

        return False, "unsupported_target_type"

    def _resolve_xml_node(self, doc: ConsolidatedLawDocument, target: PatchTarget) -> tuple[etree._Element | None, str | None]:
        el, resolved = resolve_deepest_target(doc.structure, target)
        if el is None or not resolved.path:
            return None, "target_not_found"
        xpath = getattr(el, "xpath", "") or ""
        nodes = doc.xml_tree.xpath(xpath)
        if not nodes or not isinstance(nodes[0], etree._Element):
            return None, "xpath_not_found"
        return nodes[0], None

    def _remove(self, doc: ConsolidatedLawDocument, action: DeleteAction) -> tuple[bool, str | None]:
        # Special rule: Paragraph deletions are never physical deletes.
        # Instead we mark the paragraph norm as "(weggefallen)" and merge with adjacent weggefallen paragraphs.
        struct_el, resolved = resolve_deepest_target(doc.structure, action.target)
        if (
            struct_el is not None
            and getattr(struct_el, "type", None) == LawStructureType.PARAGRAPH
            and resolved.path
            and len(resolved.path) == 1
            and resolved.path[0].type == "Paragraph"
        ):
            xpath = getattr(struct_el, "xpath", "") or ""
            nodes = doc.xml_tree.xpath(xpath)
            if not nodes or not isinstance(nodes[0], etree._Element):
                return False, "xpath_not_found"
            norm = nodes[0]
            if norm.tag != "norm":
                # Defensive: paragraph norms should resolve to <norm>.
                return False, "not_a_norm"

            # Mark this paragraph as weggefallen first (affects subsequent cluster detection).
            _ensure_weggefallen_norm(norm)

            # Find contiguous weggefallen paragraphs around this one (paragraph-only adjacency).
            paras = list(doc.structure.paragraphs or [])
            try:
                i0 = next(i for i, p in enumerate(paras) if getattr(p, "xpath", None) == xpath)
            except StopIteration:
                # If we can't locate in paragraph list, we still keep the mark.
                doc.sync_structure()
                return True, None

            def is_wg(p: LawElement) -> bool:
                px = getattr(p, "xpath", "") or ""
                if not px:
                    return False
                ns = doc.xml_tree.xpath(px)
                if not ns or not isinstance(ns[0], etree._Element):
                    return False
                return _is_weggefallen_norm(ns[0])

            left = i0
            while left - 1 >= 0 and is_wg(paras[left - 1]):
                left -= 1
            right = i0
            while right + 1 < len(paras) and is_wg(paras[right + 1]):
                right += 1

            cluster = paras[left : right + 1]
            if len(cluster) <= 1:
                doc.sync_structure()
                return True, None

            # Compute merged enbez bounds; if parsing fails, fall back to mark-only.
            bounds: list[tuple[str, str]] = []
            prefix_any = False
            for p in cluster:
                pid = getattr(p, "identifier", None)
                if not isinstance(pid, ParagraphIdentifier):
                    bounds = []
                    break
                b = _paragraph_bounds(pid)
                if b is None:
                    bounds = []
                    break
                bounds.append(b)
                prefix_any = prefix_any or _has_xxxx_prefix(getattr(pid, "raw", "") or "")

            if not bounds:
                doc.sync_structure()
                return True, None

            start = bounds[0][0]
            end = bounds[0][1]
            for a, b in bounds[1:]:
                start = _min_para(start, a)
                end = _max_para(end, b)

            prefix = "(XXXX) " if prefix_any else ""
            if ParagraphIdentifier._compare_paragraphs(start, end) == 0:
                merged_enbez = f"{prefix}§ {start}"
            else:
                merged_enbez = f"{prefix}§§ {start} bis {end}"

            # Keep the leftmost placeholder norm, update its enbez, remove the others.
            keep = cluster[0]
            keep_xpath = getattr(keep, "xpath", "") or ""
            keep_nodes = doc.xml_tree.xpath(keep_xpath)
            if not keep_nodes or not isinstance(keep_nodes[0], etree._Element):
                doc.sync_structure()
                return True, None
            keep_norm = keep_nodes[0]
            if keep_norm.tag != "norm":
                doc.sync_structure()
                return True, None
            _ensure_weggefallen_norm(keep_norm)
            _set_enbez(keep_norm, merged_enbez)

            for p in cluster[1:]:
                px = getattr(p, "xpath", "") or ""
                ns = doc.xml_tree.xpath(px)
                if not ns or not isinstance(ns[0], etree._Element):
                    continue
                n = ns[0]
                if n is keep_norm:
                    continue
                if n.tag == "norm":
                    remove_keep_tail(n)

            doc.sync_structure()
            return True, None

        # Default deletion behavior (non-paragraph, or deeper targets)
        node, err = self._resolve_xml_node(doc, action.target)
        if node is None:
            return False, err

        # Check if we're deleting an Absatz
        is_absatz_deletion = (
            resolved.path
            and resolved.path[-1].type == "Absatz"
            and node.tag == "P"
        )

        delete_mode = action.delete_mode
        if delete_mode is None and is_absatz_deletion:
            delete_mode = "mark_weggefallen" if action.mark_weggefallen else "physical_renumber"

        # Handle Absatz deletion with explicit mode / mark_weggefallen flag.
        if is_absatz_deletion and delete_mode == "mark_weggefallen":
            # Replace content with "(N) (weggefallen)" instead of deleting
            absatz_index = resolved.path[-1].index
            node.text = f"({absatz_index}) (weggefallen)"
            # Remove all children (tail text, sub-elements)
            for child in list(node):
                node.remove(child)
            doc.sync_structure()
            return True, None

        # Standard deletion: remove node and renumber if Absatz
        parent_for_renumber = node.getparent() if is_absatz_deletion else None

        _delete_with_dt_if_dd(node)

        # Renumber remaining Absätze after deletion
        if parent_for_renumber is not None and delete_mode != "physical_preserve_numbers":
            _renumber_absatz_siblings(parent_for_renumber)

        doc.sync_structure()
        return True, None

    def _update(self, doc: ConsolidatedLawDocument, action: UpdateAction) -> tuple[bool, str | None]:
        # Resolve the structure element so we can use fragment-level replacement where supported.
        struct_el, resolved_target = resolve_deepest_target(doc.structure, action.target)
        if struct_el is None or not resolved_target.path:
            return False, "target_not_found"

        # Norm-level update support:
        # Some processors (e.g. norm-focused) prefer returning a full `<norm>...</norm>` replacement.
        # This must be accepted for norm-backed targets (TOC/CHAPTER/BLOCK/PARAGRAPH), even though
        # fragment replacement for TOC/CHAPTER/BLOCK usually expects a subtree (<TOC>, <gliederungseinheit>, <text>).
        # Defensive sanitize: models may output illegal control chars (e.g. NUL \x00),
        # or NUL+hex sequences that should be decoded back to U+00XX chars.
        xml_clean = sanitize_model_xml(action.xml or "")
        try:
            new_node = etree.fromstring(xml_clean.encode("utf-8"))
        except Exception:
            new_node = None

        if isinstance(new_node, etree._Element) and new_node.tag == "norm" and getattr(struct_el, "type", None) in {
            LawStructureType.TOC,
            LawStructureType.CHAPTER,
            LawStructureType.BLOCK,
            LawStructureType.PARAGRAPH,
        }:
            old_node, err = self._resolve_xml_node(doc, action.target)
            if old_node is None:
                return False, err
            if old_node.tag != "norm":
                return False, "not_a_norm"
            parent = old_node.getparent()
            if parent is None:
                return False, "no_parent"

            # Strip spurious (1) prefix if the original doesn't use Absatz numbering
            _strip_spurious_absatz_one_prefix(new_node, old_node)

            new_node.tail = old_node.tail
            parent.replace(old_node, new_node)
            doc.sync_structure()
            _canonicalize_weggefallen_paragraph_ranges(doc)
            return True, None

        if isinstance(new_node, etree._Element) and getattr(struct_el, "type", None) == LawStructureType.CHAPTER:
            old_node, err = self._resolve_xml_node(doc, action.target)
            if old_node is None:
                return False, err
            if new_node.tag == "gliederungseinheit":
                old_ge = _chapter_gliederungseinheit(old_node)
                if old_ge is None:
                    return False, "chapter_gliederungseinheit_missing"
                parent = old_ge.getparent()
                if parent is None:
                    return False, "no_parent"
                new_node.tail = old_ge.tail
                parent.replace(old_ge, new_node)
                doc.sync_structure()
                return True, None

        if isinstance(new_node, etree._Element) and getattr(struct_el, "type", None) == LawStructureType.TOC:
            old_node, err = self._resolve_xml_node(doc, action.target)
            if old_node is None:
                return False, err
            if new_node.tag == "text":
                old_text = _norm_text_node(old_node)
                if old_text is None:
                    return False, "toc_text_missing"
                parent = old_text.getparent()
                if parent is None:
                    return False, "no_parent"
                new_node.tail = old_text.tail
                parent.replace(old_text, new_node)
                doc.sync_structure()
                return True, None
            if new_node.tag == "TOC":
                old_toc = _norm_toc_node(old_node)
                if old_toc is not None:
                    parent = old_toc.getparent()
                    if parent is None:
                        return False, "no_parent"
                    new_node.tail = old_toc.tail
                    parent.replace(old_toc, new_node)
                    doc.sync_structure()
                    return True, None
                old_text = _norm_text_node(old_node)
                if old_text is None:
                    return False, "toc_node_missing"
                parent = old_text.getparent()
                if parent is None:
                    return False, "no_parent"
                new_text = etree.Element("text", {"format": "XML"})
                new_text.append(new_node)
                new_text.tail = old_text.tail
                parent.replace(old_text, new_text)
                doc.sync_structure()
                return True, None

        # Fragment-level replacement handles Satz slices and node-backed replacements with tag checks.
        if doc.structure.replace_xml_fragment(struct_el, xml_clean):
            doc.sync_structure()
            _canonicalize_weggefallen_paragraph_ranges(doc)
            return True, None

        # Fallback: if fragment replacement failed, treat as no-op (invalid update).
        return False, "fragment_replace_failed"

    def _move(self, doc: ConsolidatedLawDocument, action: MoveAction) -> tuple[bool, str | None]:
        struct_el, resolved = resolve_deepest_target(doc.structure, action.target)
        if struct_el is None or not resolved.path:
            return False, "target_not_found"
        seg = resolved.path[-1]

        node, err = self._resolve_xml_node(doc, action.target)
        if node is None:
            return False, err
        anchor, err2 = self._resolve_xml_node(doc, action.insert_after)
        if anchor is None:
            return False, err2

        parent = node.getparent()
        a_parent = anchor.getparent()
        if parent is None or a_parent is None:
            return False, "no_parent"
        if parent is not a_parent:
            return False, "different_parent"
        if node is anchor:
            return False, "same_node"

        rename_to = (action.rename_to or "").strip()

        def rename_if_requested() -> tuple[bool, str | None]:
            if not rename_to:
                return True, None
            if seg.type == "Paragraph":
                if node.tag != "norm":
                    return False, "not_a_norm"
                _set_enbez(node, f"§ {rename_to}")
                return True, None
            if seg.type == "Chapter":
                # Similar to _rename but within move.
                ge: etree._Element | None = None
                if node.tag == "norm":
                    ge_nodes = list(node.xpath(".//metadaten/gliederungseinheit"))
                    if ge_nodes and isinstance(ge_nodes[0], etree._Element):
                        ge = ge_nodes[0]
                elif node.tag == "gliederungseinheit":
                    ge = node
                if ge is None:
                    return False, "not_a_chapter_norm"
                kenn = ge.find("gliederungskennzahl")
                if kenn is not None:
                    kenn.text = rename_to
                else:
                    bez = ge.find("gliederungsbez")
                    if bez is None:
                        bez = etree.SubElement(ge, "gliederungsbez")
                    bez.text = rename_to
                return True, None
            if seg.type == "Absatz":
                if node.tag != "P":
                    return False, "not_a_p"
                if not node.text:
                    return False, "absatz_prefix_missing"
                m = re.match(r"^\\(\\s*\\d+\\s*\\)", node.text)
                if not m:
                    return False, "absatz_prefix_missing"
                node.text = f"({rename_to})" + node.text[m.end() :]
                return True, None
            if seg.type in {"Nummer", "Buchstabe"}:
                # Label lives in DT; handled separately when moving DT+DD as a unit.
                return True, None
            if seg.type == "Satz":
                return False, "unsupported_target_type"
            return False, "unsupported_target_type"

        # Special: Nummer/Buchstabe targets resolve to <DD> but must move (<DT>, <DD>) as a unit.
        if seg.type in {"Nummer", "Buchstabe"}:
            if node.tag != "DD" or anchor.tag != "DD":
                return False, "not_a_dd"
            dt = _paired_dt_for_dd(node)
            if dt is None or not isinstance(dt, etree._Element) or dt.tag != "DT":
                return False, "dt_not_found"

            a_dt = _paired_dt_for_dd(anchor)
            if a_dt is None or not isinstance(a_dt, etree._Element) or a_dt.tag != "DT":
                return False, "anchor_dt_not_found"

            if rename_to:
                dt.text = _list_item_label_for_rename(rename_to, dt.text)

            # Remove in order: DT then DD (keep tails).
            try:
                parent.remove(dt)
                parent.remove(node)
            except Exception:
                return False, "remove_failed"

            try:
                idx = list(parent).index(anchor)
            except Exception:
                return False, "anchor_index_not_found"

            # Insert after anchor DD: DT then DD.
            dt.tail = anchor.tail or "\n"
            node.tail = anchor.tail or "\n"
            parent.insert(idx + 1, dt)
            parent.insert(idx + 2, node)
            doc.sync_structure()
            return True, None

        ok, reason = rename_if_requested()
        if not ok:
            return False, reason

        # Default: move one node.
        try:
            parent.remove(node)
        except Exception:
            return False, "remove_failed"
        try:
            idx = list(parent).index(anchor)
        except Exception:
            return False, "anchor_index_not_found"

        node.tail = anchor.tail or "\n"
        parent.insert(idx + 1, node)
        doc.sync_structure()
        return True, None

    def _add(self, doc: ConsolidatedLawDocument, action: AddAction) -> tuple[bool, str | None]:
        anchor, err = self._resolve_xml_node(doc, action.insert_after)
        if anchor is None:
            return False, err

        parent = anchor.getparent()
        if parent is None:
            return False, "no_parent"

        insert_nodes = parse_xml_fragment(action.xml)
        if not insert_nodes:
            return False, "empty_insert"

        # Strip spurious (1) prefix from inserted nodes if anchor doesn't use Absatz numbering
        for n in insert_nodes:
            _strip_spurious_absatz_one_prefix(n, anchor)

        idx = list(parent).index(anchor)
        for i, n in enumerate(insert_nodes, start=1):
            n.tail = anchor.tail or "\n"
            parent.insert(idx + i, n)

        doc.sync_structure()
        _canonicalize_weggefallen_paragraph_ranges(doc)
        return True, None
