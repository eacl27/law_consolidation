from __future__ import annotations

import ast
from pathlib import Path
import re
from typing import Any

from mv_law.application._core.jinja_prompt_builder import JinjaPromptBuilder
from mv_law.consolidated.document import ConsolidatedLawDocument
from mv_law.llm import LLMStructuredResponseError, StructuredLLM

from ..step1 import (
    CleanStep1Op,
    CleanStep1Plan,
    PlanningIssue,
    Step1WirePlan,
)
from ..targets import (
    InsertAnchor,
    VisibleTargetPath,
    VisibleTargetSegment,
    VisibleTargetSegmentType,
)
from .prompt_payload import build_step1_payload


_MAX_WIRE_PLAN_CHARS = 24_000
_MAX_EVIDENCE_LINE_CHARS = 320
_MAX_SOURCE_QUOTE_CHARS = 1_200
_GRAPH_LINE_REF_RE = re.compile(
    r"(?:^|[\s|\u2500-\u257f])L(?P<ref>[1-9]\d*)\s*(?::|=)?\s+(?P<text>.+?)\s*$"
)


class ApplicationStep1Planner:
    reads_snapshot_only = True

    def __init__(
        self,
        *,
        runner: StructuredLLM,
        request_namespace: str | None = None,
        oracle_targets: bool = False,
    ):
        self.runner = runner
        self.request_namespace = request_namespace
        # Only the labelled supplied-targets condition sets this; the blind
        # prompt is the same text as before the switch existed.
        self.oracle_targets = oracle_targets
        self.prompts = JinjaPromptBuilder(
            prompts_dir=Path(__file__).resolve().parents[1] / "prompts",
        )

    async def plan(
        self,
        source_text: str,
        consolidated_law: ConsolidatedLawDocument,
        *,
        target_context: dict[str, Any] | None = None,
        document_id: str | None = None,
        unit_id: str,
        path_index: int,
    ) -> CleanStep1Plan:
        payload = build_step1_payload(
            source_text=source_text,
            consolidated_law=consolidated_law,
            target_context=target_context,
            document_id=document_id,
            unit_id=unit_id,
            path_index=path_index,
        )
        system_prompt = self.prompts.render(
            "Step1_Plan.j2",
            allowed_types=[item.value for item in VisibleTargetSegmentType],
            oracle_targets=self.oracle_targets,
        )
        human_prompt = self.prompts.render("HumanPayload.j2", payload=payload)
        wire_plan = await self.runner.run_structured_messages(
            role="step",
            extractor_name="application_canonical_tx",
            step_name="step1_plan",
            prompt_name="Step1_Plan.j2",
            prompt_version="v3",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": human_prompt},
            ],
            output_type=Step1WirePlan,
            logical_request_id=(
                f"{self.request_namespace or 'step1'}:"
                f"{document_id or 'doc'}:{unit_id}:{path_index}"
            ),
        )
        if not isinstance(wire_plan, Step1WirePlan):
            wire_plan = Step1WirePlan.model_validate(wire_plan)
        return hydrate_step1_wire_plan(
            wire_plan,
            source_text=source_text,
            document_id=document_id,
            unit_id=unit_id,
        )


def hydrate_step1_wire_plan(
    plan: Step1WirePlan,
    *,
    source_text: str,
    document_id: str | None,
    unit_id: str,
) -> CleanStep1Plan:
    """Hydrate the bounded model response from trusted local request data."""

    wire_chars = len(plan.model_dump_json())
    if wire_chars > _MAX_WIRE_PLAN_CHARS:
        raise LLMStructuredResponseError(
            "Step1 wire plan exceeds the bounded local hydration contract "
            f"({_MAX_WIRE_PLAN_CHARS} characters)."
        )
    evidence_by_ref = _source_evidence_by_line_ref(source_text)
    shown_refs = _source_line_refs(source_text)
    ops: list[CleanStep1Op] = []
    for index, wire_op in enumerate(plan.ops, start=1):
        evidence_refs = list(dict.fromkeys(wire_op.evidence_line_refs))
        missing_refs = [ref for ref in evidence_refs if ref not in shown_refs]
        if missing_refs:
            raise LLMStructuredResponseError(
                "Step1 referenced source evidence lines that are not present in the "
                f"request: {missing_refs}."
            )
        # The request shows empty lines with a reference too (``L28 ''``); citing
        # one is not an error, but such a line carries no evidence text.
        evidence_refs = [ref for ref in evidence_refs if ref in evidence_by_ref]
        insert_anchor = None
        if wire_op.insert_anchor is not None:
            insert_anchor = InsertAnchor(
                relation=wire_op.insert_anchor.relation,
                target=_visible_path_from_wire_key(wire_op.insert_anchor.target_key),
            )
        ops.append(
            CleanStep1Op(
                op_id=f"{unit_id}:op-{index}",
                action=wire_op.action,
                affected_targets=[
                    _visible_path_from_wire_key(key)
                    for key in wire_op.affected_target_keys
                ],
                result_targets=[
                    _visible_path_from_wire_key(key)
                    for key in wire_op.result_target_keys
                ],
                scope=wire_op.scope,
                insert_anchor=insert_anchor,
                source_quote=_hydrate_source_quote(
                    evidence_refs,
                    evidence_by_ref=evidence_by_ref,
                ),
                evidence_line_refs=evidence_refs,
                rationale=wire_op.rationale,
                source_order=index,
                document_id=document_id,
                unit_id=unit_id,
                source_op_indices=[index],
            )
        )
    return CleanStep1Plan(
        ops=ops,
        planning_issues=[
            PlanningIssue.model_validate(issue.model_dump(mode="python"))
            for issue in plan.planning_issues
        ],
    )


def _visible_path_from_wire_key(key: str) -> VisibleTargetPath:
    segments: list[VisibleTargetSegment] = []
    for raw_segment in key.split("/"):
        segment_type, separator, identifier = raw_segment.partition(":")
        identifier = identifier.strip()
        if not separator or not identifier:
            raise LLMStructuredResponseError(
                f"Invalid compact Step1 target key {key!r}."
            )
        try:
            visible_type = VisibleTargetSegmentType(segment_type.strip())
        except ValueError as exc:
            raise LLMStructuredResponseError(
                f"Unsupported compact Step1 target segment {segment_type!r}."
            ) from exc
        segments.append(
            VisibleTargetSegment(type=visible_type, identifier=identifier)
        )
    try:
        return VisibleTargetPath(segments=segments)
    except ValueError as exc:
        raise LLMStructuredResponseError(
            f"Invalid compact Step1 target key {key!r}."
        ) from exc


def _source_line_refs(source_text: str) -> set[int]:
    """Every line reference the request shows, with or without text."""

    refs: set[int] = set()
    for line in source_text.splitlines():
        match = _GRAPH_LINE_REF_RE.search(line)
        if match is not None:
            refs.add(int(match.group("ref")))
    return refs


def _source_evidence_by_line_ref(source_text: str) -> dict[int, str]:
    evidence: dict[int, str] = {}
    for line in source_text.splitlines():
        match = _GRAPH_LINE_REF_RE.search(line)
        if match is None:
            continue
        ref = int(match.group("ref"))
        text = _decode_graph_line_text(match.group("text"))
        if not text:
            continue
        previous = evidence.get(ref)
        if previous is not None and previous != text:
            raise LLMStructuredResponseError(
                f"Source graph contains conflicting evidence line L{ref}."
            )
        evidence[ref] = text
    return evidence


def _decode_graph_line_text(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] in {'"', "'"} and value[-1] == value[0]:
        try:
            decoded = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            decoded = value[1:-1]
        if isinstance(decoded, str):
            return " ".join(decoded.split())
    return " ".join(value.split())


def _hydrate_source_quote(
    refs: list[int],
    *,
    evidence_by_ref: dict[int, str],
) -> str | None:
    if not refs:
        return None
    parts = []
    for ref in refs:
        text = evidence_by_ref[ref]
        if len(text) > _MAX_EVIDENCE_LINE_CHARS:
            text = text[: _MAX_EVIDENCE_LINE_CHARS - 1].rstrip() + "…"
        parts.append(f"[L{ref}] {text}")
    quote = " ".join(parts)
    if len(quote) > _MAX_SOURCE_QUOTE_CHARS:
        quote = quote[: _MAX_SOURCE_QUOTE_CHARS - 1].rstrip() + "…"
    return quote


__all__ = [
    "ApplicationStep1Planner",
    "hydrate_step1_wire_plan",
]
