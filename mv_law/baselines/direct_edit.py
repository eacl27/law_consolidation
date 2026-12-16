"""Direct-editing baseline: one model request per amendment unit and affected section.

The baseline asks whether the stages between an instruction and its rewrite
are needed at all. It keeps the inputs, the model, the decoding settings, the
response bound, the traces, the seal and the scorer of the staged pipeline and
removes the model planning step, the dependency planner and the reflection
step:

* ``DirectStep1Planner`` asks no model. For every section (§) that the unit's
  path signals name as affected it plans one operation on that section; when
  no section is named as affected, it uses the sections the signals name as
  context or without a role. When the text of a section exceeds the response
  bound, the operation goes to the largest element inside the section that
  the signals name and that fits the bound, one per named element. A unit
  without such a target is not handled (an abstention).
* ``DirectMaterializer`` sends one request per operation: the system prompt of
  the staged rewrite step, the unit's text, the current text of the whole
  target element, and the instruction to return the element after the change.
  There is no reflection and no second attempt. The answer passes the same
  structural validation as every rewrite of the staged pipeline.
* A direct-editing run sets ``dependency_planner = false``: every operation is
  its own transaction, in the order of the units, so a later unit of a window
  sees the text an earlier one produced.

The operation is a recast of its target. A recast shows the model the whole
element (other operations show the target and its children only) and takes
the answer as the complete new element, so that sub-items can be added or
removed inside the section. The scorer reads change kinds from the diff of the
texts, not from the operation, so the label of the operation does not enter
the score.

Known limits: a new section beside the named one (``Nach § 5 wird folgender
§ 5a eingefügt``) cannot be created inside a section, and a new sub-item of a
section above the response bound has no target that fits; such units abstain.

The response bound is the one of the shared response model (24,000
characters). A run can set a larger one (``direct_edit_max_characters`` in its
configuration): the planner then takes every section up to that length as a
whole, and the answer may be that long. Nothing else changes; the token cap of
the call and the context window of the model still hold.

Inputs are the amendment unit, its path signals and the earlier snapshot. The
later snapshot and the reviewed links are never read.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any

from lxml import etree
from pydantic import Field, create_model

from mv_law.application.canonical.importer import canonical_document_from_application_document
from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.materializer import (
    CanonicalLLMMaterializer,
    CanonicalMaterializationReflectReview,
)
from mv_law.application.canonical.models import CanonicalLawDocument
from mv_law.application.canonical.payload import CanonicalMaterializationResponse
from mv_law.application.canonical.renderer import CanonicalPromptRenderer
from mv_law.application.contracts import VisibleTargetSegmentType
from mv_law.application.contracts.planning.step1_runner import hydrate_step1_wire_plan
from mv_law.application.contracts.step1 import (
    CleanStep1Plan,
    NormalizationAction,
    OperationScope,
    Step1WireOp,
    Step1WirePlan,
    Step1WirePlanningIssue,
)

DIRECT_BASELINE_VERSION = "direct_edit_v1"

DIRECT_TASK_TITLE = "Änderungsbefehl im angegebenen Element umsetzen"
DIRECT_TASK_INSTRUCTION = (
    "Setze alles, was die Änderungseinheit für das angegebene Element verlangt, in einem Schritt um. "
    "Gib das vollständige Element in der Fassung nach der Änderung zurück, mit allen geänderten, "
    "neuen und unveränderten Unterelementen. Ändere nichts, was die Änderungseinheit nicht verlangt."
)

_VISIBLE_TYPES = {item.value for item in VisibleTargetSegmentType}
# Roles under which a named section is only a neighbour of the change.
_NEIGHBOUR_ROLES = {"anchor", "inserted"}


def _max_length(model: Any, name: str) -> int:
    for item in model.model_fields[name].metadata:
        bound = getattr(item, "max_length", None)
        if bound is not None:
            return int(bound)
    raise RuntimeError(f"{model.__name__}.{name} has no length bound")


def response_xml_bound() -> int:
    """Largest ``xml`` answer the shared response model accepts (characters)."""

    return _max_length(CanonicalMaterializationResponse, "xml")


def response_model(
    max_characters: int | None = None,
) -> type[CanonicalMaterializationResponse]:
    """The response model of a direct-editing request.

    Without ``max_characters``, or with a value up to the shared bound, this is
    the shared model itself. With a larger value it is the same model whose
    ``xml`` field takes an element of that many characters. Name, fields and
    all other bounds are those of the shared model, so a server that receives
    the schema without string lengths (profile field ``schema_string_bounds``
    set to ``validated_after_parsing``) receives the same schema either way.
    """

    if max_characters is None or max_characters <= response_xml_bound():
        return CanonicalMaterializationResponse
    return create_model(
        CanonicalMaterializationResponse.__name__,
        __base__=CanonicalMaterializationResponse,
        __module__=CanonicalMaterializationResponse.__module__,
        xml=(str | None, Field(default=None, max_length=max_characters)),
    )


def plan_op_bound() -> int:
    """Most operations one planned unit may hold."""

    return _max_length(Step1WirePlan, "ops")


def _wire_parts(path: dict[str, Any] | None) -> list[str] | None:
    """Segments of a signal path as wire-key parts; ``None`` if not usable.

    The same reading as the rule baseline: sentences are dropped (the canonical
    tree has no sentence nodes), two- and three-letter items are the deeper
    letter levels, and only visible segment types are kept.
    """

    segments = (path or {}).get("segments") or []
    if not segments or segments[0].get("type") != "Paragraph":
        return None
    parts: list[str] = []
    for segment in segments:
        kind = segment.get("type")
        identifier = str(segment.get("identifier") or "").strip()
        if kind == "Satz" or not identifier:
            continue
        if kind == "Buchstabe" and re.fullmatch(r"[A-Za-z]{2}", identifier):
            kind = "Doppelbuchstabe"
        elif kind == "Buchstabe" and re.fullmatch(r"[A-Za-z]{3}", identifier):
            kind = "Dreifachbuchstabe"
        if kind not in _VISIBLE_TYPES:
            return None
        parts.append(f"{kind}:{identifier}")
    return parts or None


@dataclass
class NamedSection:
    """A section named by a unit's signals, with what the signals say about it."""

    key: str
    roles: set[str] = field(default_factory=set)
    # Wire keys of the named elements inside the section (deeper than the section).
    inner_keys: list[str] = field(default_factory=list)


def named_sections(path_signals: list[dict[str, Any]]) -> list[NamedSection]:
    """Sections the unit is about, in the order of the signals.

    Sections named as affected come first and alone; without such a section,
    the sections named as context or without a role. A section named only as
    an anchor or as inserted is never a target: the change lies beside it, or
    it does not exist yet.
    """

    sections: dict[str, NamedSection] = {}
    for signal in path_signals:
        if signal.get("suppressed"):
            continue
        roles = set(signal.get("role_hints") or [])
        selector = signal.get("selector") or {}
        if selector.get("shape") == "single":
            paths = [selector.get("path")]
        else:
            paths = list(selector.get("paths") or [])
        for path in paths:
            parts = _wire_parts(path)
            if parts is None:
                continue
            section = sections.setdefault(parts[0], NamedSection(key=parts[0]))
            section.roles.update(roles)
            if len(parts) > 1:
                inner = "/".join(parts)
                if inner not in section.inner_keys:
                    section.inner_keys.append(inner)
    affected = [item for item in sections.values() if "affected" in item.roles]
    if affected:
        return affected
    return [
        item
        for item in sections.values()
        if not item.roles or item.roles - _NEIGHBOUR_ROLES
    ]


@dataclass
class DirectBook:
    """Decisions of one window, written by the planner for the run record."""

    decisions: list[dict[str, Any]] = field(default_factory=list)


class DirectStep1Planner:
    """Plan one operation per affected section; asks no model."""

    reads_snapshot_only = True

    def __init__(self, *, book: DirectBook, max_characters: int | None = None) -> None:
        self._book = book
        self._bound = response_xml_bound() if max_characters is None else max_characters
        self._renderer = CanonicalPromptRenderer(include_refs=False)
        self._document: CanonicalLawDocument | None = None
        self._index: CanonicalIndex | None = None
        self._sizes: dict[str, int] = {}

    def _canonical(self, consolidated_law: Any) -> tuple[CanonicalLawDocument, CanonicalIndex]:
        # One planner serves one window; every unit is planned on the same
        # earlier snapshot, so the canonical tree is built once.
        if self._document is None or self._index is None:
            self._document = canonical_document_from_application_document(consolidated_law)
            self._index = CanonicalIndex(self._document)
        return self._document, self._index

    def _size(self, document: CanonicalLawDocument, key: str) -> int:
        """Characters of the element as the prompt shows it (without the wrapper)."""

        if key not in self._sizes:
            node = document.find(key)
            if node is None:
                self._sizes[key] = 0
            else:
                view = self._renderer.render_subtree(node, law=document.law)
                element = etree.fromstring(view.xml.encode("utf-8"))[0]
                element.tail = None
                self._sizes[key] = len(etree.tostring(element, encoding="unicode"))
        return self._sizes[key]

    def _targets(
        self,
        section: NamedSection,
        *,
        document: CanonicalLawDocument,
        index: CanonicalIndex,
    ) -> tuple[list[dict[str, Any]], str | None]:
        resolved = index.resolve_key(section.key)
        if resolved.canonical_key is None:
            return [], f"section_{resolved.status}"
        size = self._size(document, resolved.canonical_key)
        if size <= self._bound:
            return [
                {"target": section.key, "level": "section", "characters": size}
            ], None
        chosen: list[tuple[str, str, int]] = []
        for inner in section.inner_keys:
            parts = inner.split("/")
            # The largest named element inside the section that exists and fits.
            for length in range(2, len(parts) + 1):
                key = "/".join(parts[:length])
                inner_resolved = index.resolve_key(key)
                if inner_resolved.canonical_key is None:
                    break
                inner_size = self._size(document, inner_resolved.canonical_key)
                if inner_size <= self._bound:
                    chosen.append((key, inner_resolved.canonical_key, inner_size))
                    break
        kept: list[tuple[str, str, int]] = []
        for key, canonical, inner_size in chosen:
            if any(
                canonical == other or canonical.startswith(f"{other}/")
                for _key, other, _size in kept
            ):
                continue
            kept = [
                item for item in kept if not item[1].startswith(f"{canonical}/")
            ]
            kept.append((key, canonical, inner_size))
        if not kept:
            return [], "section_exceeds_bound_without_fitting_element"
        return [
            {
                "target": key,
                "level": "inside_section",
                "characters": inner_size,
                "section_characters": size,
            }
            for key, _canonical, inner_size in kept
        ], None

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
        sections = named_sections(list((target_context or {}).get("path_signals") or []))
        targets: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        for section in sections:
            found, reason = self._targets(section, document=document, index=index)
            for item in found:
                item["section"] = section.key
            targets.extend(found)
            if reason is not None:
                skipped.append({"section": section.key, "reason": reason})
        decision: dict[str, Any] = {
            "unit_id": unit_id,
            "document_id": document_id,
            "targets": targets,
            "skipped": skipped,
        }
        if not targets or len(targets) > plan_op_bound():
            reason = (
                "no_section_named"
                if not sections
                else "no_usable_target"
                if not targets
                else "more_targets_than_a_plan_holds"
            )
            decision["abstained"] = reason
            self._book.decisions.append(decision)
            return hydrate_step1_wire_plan(
                Step1WirePlan(
                    ops=[],
                    planning_issues=[
                        Step1WirePlanningIssue(
                            code=f"direct_edit_{reason}",
                            severity="warning",
                            message="The direct-editing baseline has no target for this unit.",
                        )
                    ],
                ),
                source_text=source_text,
                document_id=document_id,
                unit_id=unit_id,
            )
        self._book.decisions.append(decision)
        return hydrate_step1_wire_plan(
            Step1WirePlan(
                ops=[
                    Step1WireOp(
                        action=NormalizationAction.RECAST,
                        affected_target_keys=[item["target"]],
                        scope=OperationScope.STRUCTURE,
                    )
                    for item in targets
                ]
            ),
            source_text=source_text,
            document_id=document_id,
            unit_id=unit_id,
        )


class DirectMaterializer(CanonicalLLMMaterializer):
    """One rewrite request per operation, with the direct-editing task; no reflection."""

    def __init__(
        self,
        *,
        runner: Any,
        request_namespace: str | None = None,
        max_characters: int | None = None,
    ) -> None:
        super().__init__(runner=runner, max_reflect=0, request_namespace=request_namespace)
        self._response_type = response_model(max_characters)

    async def _run_materialization_attempt(  # type: ignore[override]
        self,
        *,
        messages: list[dict[str, str]],
        op_id: str,
        attempt_index: int,
        request_scope: str | None = None,
    ) -> CanonicalMaterializationResponse:
        if self._response_type is CanonicalMaterializationResponse:
            return await super()._run_materialization_attempt(
                messages=messages,
                op_id=op_id,
                attempt_index=attempt_index,
                request_scope=request_scope,
            )
        # The request of the staged rewrite step; only the response model differs.
        response = await self._runner.run_structured_messages(
            role="step",
            extractor_name="application_canonical_tx",
            step_name="canonical_apply_rewrite",
            prompt_name="canonical_apply_rewrite",
            prompt_version="v2",
            messages=messages,
            output_type=self._response_type,
            logical_request_id=self._logical_request_id(
                request_scope=request_scope,
                op_id=op_id,
                stage="materialize",
                attempt_index=attempt_index,
            ),
        )
        if not isinstance(response, self._response_type):
            response = self._response_type.model_validate(response)
        return response

    def _prompt_state(self, *, llm_task, **kwargs):  # type: ignore[override]
        if llm_task is not None:
            llm_task = dataclasses.replace(
                llm_task,
                title=DIRECT_TASK_TITLE,
                instruction=DIRECT_TASK_INSTRUCTION,
            )
        return super()._prompt_state(llm_task=llm_task, **kwargs)

    async def _reflect_response(self, **_kwargs: Any):  # type: ignore[override]
        return CanonicalMaterializationReflectReview(
            passed=True,
            issues=[],
            explanation="The direct-editing baseline has no reflection step.",
        )
