from __future__ import annotations

import asyncio
import json

import pytest

from mv_law.application.contracts import (
    NormalizationAction,
    OperationScope,
    Step1WireOp,
    Step1WirePlan,
)
from mv_law.application.contracts.planning.step1_runner import (
    ApplicationStep1Planner,
    hydrate_step1_wire_plan,
)
from mv_law.consolidated.structure import ConsolidatedLawStructure
from mv_law.llm import LLMStructuredResponseError


class _Step1WireRunner:
    def __init__(self, plan: Step1WirePlan) -> None:
        self.plan = plan
        self.calls: list[dict[str, object]] = []

    async def run_structured_messages(self, **kwargs):
        self.calls.append(kwargs)
        return self.plan


def test_hgb_giant_step1_plan_uses_compact_refs_and_local_hydration() -> None:
    repeated_source = "x" * 35_778
    source_text = f"span-1-node-53\n|  | L53 {repeated_source!r}"
    wire_plan = Step1WirePlan(
        ops=[
            Step1WireOp(
                action=NormalizationAction.ADD,
                scope=OperationScope.STRUCTURE,
                result_target_keys=[f"Paragraph:1/Absatz:{index}"],
                evidence_line_refs=[53],
                rationale=f"Kind {index} wird eingefügt.",
            )
            for index in range(1, 5)
        ]
    )

    wire_json = wire_plan.model_dump_json()
    wire_schema = json.dumps(Step1WirePlan.model_json_schema())
    hydrated = hydrate_step1_wire_plan(
        wire_plan,
        source_text=source_text,
        document_id="doc-hgb",
        unit_id="span-1-node-53",
    )

    assert len(wire_json) < 2_000
    assert repeated_source not in wire_json
    assert "source_quote" not in wire_schema
    assert "document_id" not in wire_schema
    assert "unit_id" not in wire_schema
    assert [op.op_id for op in hydrated.ops] == [
        f"span-1-node-53:op-{index}" for index in range(1, 5)
    ]
    assert all(op.evidence_line_refs == [53] for op in hydrated.ops)
    assert all(op.source_quote and len(op.source_quote) <= 1_200 for op in hydrated.ops)
    assert all(len(op.source_quote or "") < len(repeated_source) for op in hydrated.ops)


def test_step1_planner_requests_wire_v3_and_hydrates_provenance() -> None:
    wire_plan = Step1WirePlan(
        ops=[
            Step1WireOp(
                action=NormalizationAction.UPDATE,
                scope=OperationScope.CONTENT,
                affected_target_keys=["Paragraph:52/Absatz:11"],
                result_target_keys=["Paragraph:52/Absatz:11"],
                evidence_line_refs=[7],
                rationale="Der Wortlaut wird geändert.",
            )
        ]
    )
    runner = _Step1WireRunner(wire_plan)
    planner = ApplicationStep1Planner(runner=runner)

    plan = asyncio.run(
        planner.plan(
            "| L7 'Die Wörter werden ersetzt.'",
            ConsolidatedLawStructure(law="hgb", date="2020-01-01", elements=[]),
            document_id="doc-1",
            unit_id="unit-1",
            path_index=3,
        )
    )

    assert runner.calls[0]["output_type"] is Step1WirePlan
    assert runner.calls[0]["prompt_version"] == "v3"
    assert plan.ops[0].op_id == "unit-1:op-1"
    assert plan.ops[0].document_id == "doc-1"
    assert plan.ops[0].source_quote == "[L7] Die Wörter werden ersetzt."
    assert plan.ops[0].affected_targets[0].key == "Paragraph:52/Absatz:11"


def test_step1_hydration_rejects_invented_evidence_ref() -> None:
    wire_plan = Step1WirePlan(
        ops=[
            Step1WireOp(
                action=NormalizationAction.UPDATE,
                affected_target_keys=["Paragraph:1"],
                evidence_line_refs=[999],
            )
        ]
    )

    with pytest.raises(LLMStructuredResponseError, match="not present"):
        hydrate_step1_wire_plan(
            wire_plan,
            source_text="| L1 'Vorhandener Beleg.'",
            document_id=None,
            unit_id="unit-1",
        )


def test_step1_hydration_accepts_a_cited_empty_line_that_the_request_shows() -> None:
    # Found in the main run of 13 Nov 2026: the request shows empty lines with a
    # reference (``L28 ''``) and the model cites them with their neighbours.
    source_text = "\n".join(
        [
            "|  |  | L27 'bb) berechtigte Belange des Vertragspartners'",
            "|  |  | L28 ''",
            "|  |  | L29 'Buchstabe a gilt nicht für Ansprüche.'",
        ]
    )
    wire_plan = Step1WirePlan(
        ops=[
            Step1WireOp(
                action=NormalizationAction.ADD,
                affected_target_keys=["Paragraph:308/Nummer:9"],
                evidence_line_refs=[27, 28, 29],
            )
        ]
    )

    plan = hydrate_step1_wire_plan(
        wire_plan, source_text=source_text, document_id=None, unit_id="unit-1"
    )

    assert plan.ops[0].evidence_line_refs == [27, 29]
    assert plan.ops[0].source_quote == (
        "[L27] bb) berechtigte Belange des Vertragspartners "
        "[L29] Buchstabe a gilt nicht für Ansprüche."
    )
    # A line the request does not show at all is still refused.
    wire_plan_bad = Step1WirePlan(
        ops=[
            Step1WireOp(
                action=NormalizationAction.ADD,
                affected_target_keys=["Paragraph:308/Nummer:9"],
                evidence_line_refs=[28, 30],
            )
        ]
    )
    with pytest.raises(LLMStructuredResponseError, match=r"not present in the request: \[30\]"):
        hydrate_step1_wire_plan(
            wire_plan_bad, source_text=source_text, document_id=None, unit_id="unit-1"
        )
