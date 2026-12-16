"""Rule-based baseline: the staged pipeline with the model replaced by rules.

The baseline keeps everything around the model: the dependency planner, the
transactions, the structural validation of a rewritten element, the traces,
the seal and the scorer. Only the two places that ask the model are replaced:

* ``RuleStep1Planner`` plans at most one operation per amendment unit from the
  wording of the instruction and from the unit's path signals.
* ``RuleMaterializer`` rewrites the selected element by string operations and
  has no reflection step.

Four instruction families are handled, and nothing else:

  R1 replace  NOUN "X" durch NOUN "Y" ... ersetzt (several pairs joined by
              "und"; "jeweils" replaces every occurrence), and end punctuation
              replaced by other punctuation.
  R2 repeal   "wird aufgehoben" for a whole node (a delete operation, which
              the pipeline executes without a model), or "Satz N wird
              aufgehoben" for a sentence of a node without sub-items.
  R3 delete   NOUN "X" wird gestrichen, in both word orders.
  R4 append   "folgender Satz wird angefügt: ..." at the end of the node.

A unit is not handled when its instruction contains a structural phrase (new
wording, insertion, renumbering), when two families apply, or when no path
signal names a provision. The rewriter abstains when the words to replace or
delete do not occur, when they occur more than once and the instruction does
not say "jeweils", when a sentence cannot be counted, or when the rewritten
element exceeds the response bound that also holds for the model.

Inputs are the amendment unit, its path signals and the earlier snapshot. The
later snapshot and the reviewed links are never read.

The patterns come from an earlier analysis script of the authors. Two things
differ from it. That script matched a deletion only in the word order "das Wort
X wird gestrichen", which federal amending acts rarely use, so its deletion
rule never fired; here both orders match. And that script decided a repeal by
looking at the later snapshot; here a repeal is a delete operation executed on
the earlier snapshot alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from lxml import etree

from mv_law.application.canonical.materializer import (
    CanonicalLLMMaterializer,
    CanonicalMaterializationReflectReview,
)
from mv_law.application.canonical.payload import CanonicalMaterializationResponse
from mv_law.application.canonical.renderer import CanonicalPromptRenderer
from mv_law.application.contracts import CleanStep1Op, VisibleTargetSegmentType
from mv_law.application.contracts.planning.step1_runner import hydrate_step1_wire_plan
from mv_law.application.contracts.step1 import (
    CleanStep1Plan,
    NormalizationAction,
    OperationScope,
    Step1WireOp,
    Step1WirePlan,
    Step1WirePlanningIssue,
)

RULE_BASELINE_VERSION = "rule_applier_v1"

_Q = r'[„"“‚‘\']'
# The article may open a sentence, hence the optional capital.
_NOUN = (
    r"(?:[Dd]as Wort|[Dd]ie Wörter|[Dd]ie Angabe|[Dd]ie Angaben|[Dd]ie Zahl|"
    r"[Dd]ie Zahlen|[Dd]ie Bezeichnung|[Dd]ie Bezeichnungen|[Dd]er Punkt|"
    r"[Dd]as Komma|[Dd]as Semikolon)"
)
_PAIR = re.compile(
    rf"{_NOUN}\s+{_Q}(?P<old>.+?){_Q}\s+(?:jeweils\s+)?durch\s+{_NOUN}\s+"
    rf"{_Q}(?P<new>.+?){_Q}(?=\s+(?:und|sowie|ersetzt|,))",
    re.S,
)
_PUNCT = re.compile(
    r"(?P<punct>der Punkt am Ende|das Komma am Ende|das Semikolon am Ende)\s+durch"
    r"\s+(?:ein|einen|das|den)\s+(?P<newp>Komma|Semikolon|Punkt)\s+ersetzt"
)
_REPEAL_SATZ = re.compile(
    r"(?:^|\s)(?:Satz|Sätze|die Sätze)\s+(?P<a>\d+)(?:\s+(?:und|bis)\s+(?P<b>\d+))?"
    r"\s+(?:wird|werden)\s+aufgehoben"
)
_REPEAL = re.compile(r"(?:wird|werden)\s+aufgehoben")
# Both word orders: "wird das Wort X gestrichen" (the usual one) and
# "das Wort X wird gestrichen".
_DELETE = re.compile(
    rf"{_NOUN}\s+{_Q}(?P<old>.+?){_Q}\s+(?:(?:wird|werden)\s+)?(?:jeweils\s+)?"
    r"gestrichen",
    re.S,
)
_APPEND = re.compile(
    r"(?:folgender Satz|folgende Sätze|die folgenden Sätze|folgender Halbsatz)\s+"
    rf"(?:wird|werden)\s+angefügt:?\s*{_Q}(?P<new>.+){_Q}\s*$",
    re.S,
)
_APPEND_INVERTED = re.compile(
    r"(?:wird|werden)\s+(?:folgender Satz|folgende Sätze|die folgenden Sätze)\s+"
    rf"angefügt:?\s*{_Q}(?P<new>.+){_Q}\s*$",
    re.S,
)
_STRUCTURAL = re.compile(
    r"wie folgt gefasst|eingefügt|vorangestellt|wie folgt geändert|wird Absatz|"
    r"werden die Absätze|wird Satz|wird Nummer|werden die Nummern"
)
_SENTENCE_SPLIT = re.compile(r'(?<=[.;!?])\s+(?=(?:[A-ZÄÖÜ§(„"]|\d))')
_GRAPH_HEADER = re.compile(r"^(?:\|  |   )*\|- ")
_QUOTE_TABLE = str.maketrans(
    {"„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'"}
)
_PUNCTUATION = {
    "der Punkt am Ende": ".",
    "das Komma am Ende": ",",
    "das Semikolon am Ende": ";",
}
_NEW_PUNCTUATION = {"Komma": ",", "Semikolon": ";", "Punkt": "."}
_VISIBLE_TYPES = {item.value for item in VisibleTargetSegmentType}
_TASK_HINT_OP_ID = re.compile(r"^\d+\. op_id=(?P<op_id>[^;]+);", re.M)


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _shadow(text: str) -> str:
    """Quote-normalised copy of the same length, used for matching only."""

    return text.translate(_QUOTE_TABLE)


def instruction_text(rendered_graph_text: str) -> str:
    """Return the wording of the unit: the text lines under its last header."""

    lines = rendered_graph_text.splitlines()
    headers = [index for index, line in enumerate(lines) if _GRAPH_HEADER.match(line)]
    if not headers:
        return _collapse_whitespace(" ".join(lines))
    parts = []
    for line in lines[max(headers) + 1 :]:
        if "'" in line:
            body = line.split("'", 1)[1]
            parts.append(body[:-1] if body.endswith("'") else body)
    return _collapse_whitespace(" ".join(parts))


@dataclass(frozen=True)
class RuleEdit:
    """What one handled unit asks for, parsed from its wording."""

    rule: str
    # (words to find, matched on the quote-normalised text; replacement as written)
    replacements: tuple[tuple[str, str], ...] = ()
    punctuation: tuple[tuple[str, str], ...] = ()
    deletions: tuple[str, ...] = ()
    every_occurrence: bool = False
    sentence_range: tuple[int, int] | None = None
    appended: str | None = None


def parse_instruction(text: str) -> RuleEdit | None:
    """Classify the wording of a unit; ``None`` means not handled."""

    plain = _collapse_whitespace(text)
    shadow = _shadow(plain)
    if _STRUCTURAL.search(shadow):
        return None
    pairs = list(_PAIR.finditer(shadow))
    puncts = list(_PUNCT.finditer(shadow))
    deletions = list(_DELETE.finditer(shadow))
    repeal_sentence = _REPEAL_SATZ.search(shadow)
    repeal = _REPEAL.search(shadow)
    append = _APPEND.search(shadow) or _APPEND_INVERTED.search(shadow)
    every = " jeweils " in f" {shadow} "
    if (
        (pairs or puncts)
        and "ersetzt" in shadow
        and not repeal
        and not deletions
        and not append
    ):
        return RuleEdit(
            rule="R1_replace",
            replacements=tuple(
                (
                    shadow[match.start("old") : match.end("old")],
                    plain[match.start("new") : match.end("new")],
                )
                for match in pairs
            ),
            punctuation=tuple(
                (
                    _PUNCTUATION[match.group("punct")],
                    _NEW_PUNCTUATION[match.group("newp")],
                )
                for match in puncts
            ),
            every_occurrence=every,
        )
    if repeal and not pairs and not deletions and not append:
        if repeal_sentence:
            first = int(repeal_sentence.group("a"))
            last = int(repeal_sentence.group("b") or first)
            return RuleEdit(rule="R2_repeal_sentence", sentence_range=(first, last))
        return RuleEdit(rule="R2_repeal_node")
    if deletions and not pairs and not repeal and not append:
        return RuleEdit(
            rule="R3_delete",
            deletions=tuple(
                shadow[match.start("old") : match.end("old")] for match in deletions
            ),
            every_occurrence=every,
        )
    if append and not pairs and not repeal and not deletions:
        return RuleEdit(
            rule="R4_append",
            appended=plain[append.start("new") : append.end("new")].strip(),
        )
    return None


def target_key_from_signals(path_signals: list[dict[str, Any]]) -> str | None:
    """Deepest provision named by the unit's path signals, without sentences."""

    best: str | None = None
    best_score = -1
    for signal in path_signals:
        if signal.get("suppressed"):
            continue
        roles = signal.get("role_hints") or []
        selector = signal.get("selector") or {}
        if selector.get("shape") == "single":
            paths = [selector.get("path")]
        else:
            paths = list(selector.get("paths") or [])
        for path in paths:
            segments = (path or {}).get("segments") or []
            if not segments or segments[0].get("type") != "Paragraph":
                continue
            parts: list[str] = []
            usable = True
            for segment in segments:
                kind = segment.get("type")
                identifier = str(segment.get("identifier") or "").strip()
                if kind == "Satz":
                    continue
                if not identifier:
                    continue
                if kind == "Buchstabe" and re.fullmatch(r"[A-Za-z]{2}", identifier):
                    kind = "Doppelbuchstabe"
                elif kind == "Buchstabe" and re.fullmatch(r"[A-Za-z]{3}", identifier):
                    kind = "Dreifachbuchstabe"
                if kind not in _VISIBLE_TYPES:
                    usable = False
                    break
                parts.append(f"{kind}:{identifier}")
            if not usable or not parts:
                continue
            score = len(segments) + (1 if "affected" in roles else 0)
            if score > best_score:
                best_score = score
                best = "/".join(parts)
    return best


@dataclass
class RuleBook:
    """Edits of one window, written by the planner and read by the rewriter."""

    edits: dict[str, RuleEdit] = field(default_factory=dict)
    ops: dict[str, CleanStep1Op] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)


class RuleStep1Planner:
    """Plan one operation per handled unit; has the interface of the planner."""

    reads_snapshot_only = True

    def __init__(self, *, book: RuleBook) -> None:
        self._book = book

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
        del consolidated_law, path_index
        edit = parse_instruction(instruction_text(source_text))
        target = target_key_from_signals(
            list((target_context or {}).get("path_signals") or [])
        )
        if edit is None or target is None:
            reason = "instruction_not_covered" if edit is None else "no_target_signal"
            self._book.decisions.append(
                {"unit_id": unit_id, "document_id": document_id, "rule": None,
                 "reason": reason}
            )
            return hydrate_step1_wire_plan(
                Step1WirePlan(
                    ops=[],
                    planning_issues=[
                        Step1WirePlanningIssue(
                            code=f"rule_baseline_{reason}",
                            severity="warning",
                            message="The rule baseline does not handle this unit.",
                        )
                    ],
                ),
                source_text=source_text,
                document_id=document_id,
                unit_id=unit_id,
            )
        delete_node = edit.rule == "R2_repeal_node"
        plan = hydrate_step1_wire_plan(
            Step1WirePlan(
                ops=[
                    Step1WireOp(
                        action=(
                            NormalizationAction.DELETE
                            if delete_node
                            else NormalizationAction.UPDATE
                        ),
                        affected_target_keys=[target],
                        scope=(
                            OperationScope.STRUCTURE
                            if delete_node
                            else OperationScope.CONTENT
                        ),
                        rationale=f"{RULE_BASELINE_VERSION}:{edit.rule}",
                    )
                ]
            ),
            source_text=source_text,
            document_id=document_id,
            unit_id=unit_id,
        )
        for op in plan.ops:
            self._book.edits[op.op_id] = edit
            self._book.ops[op.op_id] = op
        self._book.decisions.append(
            {"unit_id": unit_id, "document_id": document_id, "rule": edit.rule,
             "target": target}
        )
        return plan


class NoModelRunner:
    """Stands where a model runner is expected and refuses every call."""

    async def run_structured_messages(self, **_kwargs: Any) -> Any:
        raise RuntimeError("the rule baseline must not call a model")


class RuleAbstention(Exception):
    """A rule cannot be applied with certainty; the unit goes to review."""


class RuleMaterializer(CanonicalLLMMaterializer):
    """Rewrite the selected element by rule; no model call, no reflection."""

    def __init__(self, *, book: RuleBook, request_namespace: str | None = None) -> None:
        super().__init__(
            runner=NoModelRunner(),
            max_reflect=0,
            request_namespace=request_namespace,
        )
        self._book = book
        self._requests: dict[str, dict[str, Any]] = {}

    async def materialize(  # type: ignore[override]
        self, *, document, op, amendment_text, **kwargs
    ):
        self._requests[op.op_id] = {
            "document": document,
            "member_op_ids": _member_op_ids(
                op=op,
                task_hint=kwargs.get("task_hint_override"),
            ),
            "root_key": None,
        }
        try:
            return await super().materialize(
                document=document,
                op=op,
                amendment_text=amendment_text,
                **kwargs,
            )
        finally:
            self._requests.pop(op.op_id, None)

    def _prompt_state(  # type: ignore[override]
        self, *, op, rewrite_root_key, **kwargs
    ):
        self._requests[op.op_id]["root_key"] = rewrite_root_key
        return super()._prompt_state(op=op, rewrite_root_key=rewrite_root_key, **kwargs)

    async def _run_materialization_attempt(  # type: ignore[override]
        self,
        *,
        messages,
        op_id,
        attempt_index,
        request_scope=None,
    ) -> CanonicalMaterializationResponse:
        del messages, attempt_index, request_scope
        request = self._requests[op_id]
        try:
            xml = self._rewrite(
                document=request["document"],
                root_key=request["root_key"],
                member_op_ids=request["member_op_ids"],
            )
            return CanonicalMaterializationResponse(
                decision="apply",
                rewrite_root_ref=None,
                xml=xml,
                actions=[],
                reason=RULE_BASELINE_VERSION,
            )
        except (RuleAbstention, ValueError) as exc:
            # ``ValueError`` covers a rewritten element above the response
            # bound of the shared response model.
            return CanonicalMaterializationResponse(
                decision="needs_review",
                xml=None,
                actions=[],
                reason=f"{RULE_BASELINE_VERSION}: {exc}"[:1000],
            )

    async def _reflect_response(self, **_kwargs: Any):  # type: ignore[override]
        return CanonicalMaterializationReflectReview(
            passed=True,
            issues=[],
            explanation="The rule baseline has no reflection step.",
        )

    def _rewrite(
        self,
        *,
        document,
        root_key: str | None,
        member_op_ids: list[str],
    ) -> str:
        if root_key is None:
            raise RuleAbstention("no rewrite root was selected")
        root_node = document.find(root_key)
        if root_node is None:
            raise RuleAbstention("the rewrite root does not exist")
        if not member_op_ids:
            raise RuleAbstention("no planned rule belongs to this transaction")
        view = CanonicalPromptRenderer(include_refs=True).render_subtree(
            root_node,
            law=document.law,
        )
        context = etree.fromstring(view.xml.encode("utf-8"))
        root_element = context[0]
        element_by_key = {
            view.ref_to_key[element.get("ref")]: element
            for element in root_element.iter()
            if element.get("ref") in view.ref_to_key
        }
        for member in member_op_ids:
            edit = self._book.edits.get(member)
            member_op = self._book.ops.get(member)
            if edit is None or member_op is None:
                raise RuleAbstention(f"no rule is planned for operation {member}")
            selection = self._context_selector.select(document=document, op=member_op)
            if selection.ambiguous_target_keys or len(selection.selected_keys) != 1:
                raise RuleAbstention("the target of the rule is missing or ambiguous")
            target = element_by_key.get(selection.selected_keys[0])
            if target is None:
                raise RuleAbstention(
                    "the target of the rule lies outside the rewrite root"
                )
            _apply_edit(target, edit)
        for element in root_element.iter():
            element.attrib.pop("ref", None)
        return etree.tostring(root_element, encoding="unicode")


def _member_op_ids(*, op: CleanStep1Op, task_hint: str | None) -> list[str]:
    """Operations of a transaction: its own id, or the ids in the joint hint."""

    listed = _TASK_HINT_OP_ID.findall(task_hint or "")
    return [item.strip() for item in listed] if listed else [op.op_id]


def _text_elements(target: etree._Element) -> list[etree._Element]:
    return [element for element in target.iter("text")]


def _replace_in_texts(
    target: etree._Element,
    *,
    old: str,
    new: str,
    every_occurrence: bool,
) -> None:
    texts = _text_elements(target)
    total = sum(_shadow(element.text or "").count(old) for element in texts)
    if total == 0:
        raise RuleAbstention("the words to change do not occur in the target")
    if total > 1 and not every_occurrence:
        raise RuleAbstention(
            "the words to change occur more than once and the instruction "
            "does not say 'jeweils'"
        )
    for element in texts:
        original = element.text or ""
        shadow = _shadow(original)
        if old not in shadow:
            continue
        pieces: list[str] = []
        position = 0
        while True:
            found = shadow.find(old, position)
            if found < 0:
                break
            pieces.append(original[position:found])
            pieces.append(new)
            position = found + len(old)
        pieces.append(original[position:])
        element.text = "".join(pieces)


def _apply_edit(target: etree._Element, edit: RuleEdit) -> None:
    if edit.rule == "R1_replace":
        for old, new in edit.replacements:
            _replace_in_texts(
                target,
                old=old,
                new=new,
                every_occurrence=edit.every_occurrence,
            )
        for old_mark, new_mark in edit.punctuation:
            texts = [
                element
                for element in _text_elements(target)
                if (element.text or "").strip()
            ]
            last = (texts[-1].text or "").rstrip() if texts else ""
            if not last.endswith(old_mark):
                raise RuleAbstention("the end punctuation to replace was not found")
            texts[-1].text = last[: -len(old_mark)] + new_mark
        return
    if edit.rule == "R3_delete":
        for old in edit.deletions:
            _replace_in_texts(
                target,
                old=old,
                new="",
                every_occurrence=edit.every_occurrence,
            )
        for element in _text_elements(target):
            element.text = re.sub(r" {2,}", " ", element.text or "").strip()
        return
    if edit.rule == "R4_append":
        assert edit.appended is not None
        children = list(target)
        if children and children[-1].tag == "text":
            children[-1].text = f"{(children[-1].text or '').rstrip()} {edit.appended}"
        else:
            appended = etree.SubElement(target, "text")
            appended.text = edit.appended
        return
    if edit.rule == "R2_repeal_sentence":
        assert edit.sentence_range is not None
        children = list(target)
        if len(children) != 1 or children[0].tag != "text":
            raise RuleAbstention(
                "sentences can only be counted in a node without sub-items"
            )
        sentences = [
            part for part in _SENTENCE_SPLIT.split(children[0].text or "") if part
        ]
        first, last = edit.sentence_range
        if len(sentences) < last or len(sentences) <= last - first + 1:
            raise RuleAbstention("the sentence to repeal cannot be counted")
        children[0].text = " ".join(
            sentence
            for number, sentence in enumerate(sentences, start=1)
            if not first <= number <= last
        )
        return
    raise RuleAbstention(f"rule {edit.rule} has no rewrite")


__all__ = [
    "NoModelRunner",
    "RULE_BASELINE_VERSION",
    "RuleBook",
    "RuleEdit",
    "RuleMaterializer",
    "RuleStep1Planner",
    "instruction_text",
    "parse_instruction",
    "target_key_from_signals",
]
