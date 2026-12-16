from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from mv_law.application.contracts import (
    CleanStep1Op,
    CleanStep1Plan,
    InsertAnchor,
    NormalizationAction,
    OperationScope,
    VisibleTargetPath,
    VisibleTargetSegment,
    VisibleTargetSegmentType,
)
from mv_law.application.canonical.materializer import (
    CanonicalLLMMaterializer,
    CanonicalMaterializationOutcome,
    CanonicalMaterializationReflectReview,
)
from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode, child_part, text_part
from mv_law.application.canonical.mutator import CanonicalMutationResult
from mv_law.application.canonical.payload import (
    CanonicalMaterializationResponse,
    CanonicalPayloadAction,
)
from mv_law.application.canonical.renderer import CanonicalPromptRenderer
from mv_law.application.canonical.transactions import CanonicalTransaction, CanonicalTransactionKind, CanonicalWriteSet
from mv_law.consolidated.artifacts import PreparedConsolidatedDiff, PreparedDiffTargetEvidence
from mv_law.consolidated.elements import LawElement, LawElementDifference, LawStructureType
from mv_law.consolidated.structure import ConsolidatedLawStructure
from mv_law.llm import LLMStructuredResponseError
from mv_law.matcher_graph.application_provenance.canonical_tx_runner import (
    _CanonicalOpRecord,
    _apply_canonical_results_to_path_traces,
    _canonical_transaction_batches,
    _edit_children_task_hint,
    _execute_edit_children,
    _expanded_canonical_op_records,
    _filter_canonical_scope_op_records,
    _finalize_unresolved_path_traces,
    apply_application_window_canonical_tx,
)
from mv_law.matcher_graph.application_provenance.diffs import load_actual_canonical_prepared_diff
from mv_law.matcher_graph.application_provenance.models import ApplicationPathTrace, ApplicationSourceUnit, ApplicationWindow
from mv_law.matcher_graph.application_provenance.runtime import PlannedPath, PlannedWindow


class _FakeRunner:
    def __init__(self) -> None:
        self.request_ids: list[str] = []

    async def run_structured_messages(self, **kwargs):
        self.request_ids.append(kwargs["logical_request_id"])
        output_type = kwargs["output_type"]
        if output_type is CanonicalMaterializationReflectReview:
            return CanonicalMaterializationReflectReview(passed=True)
        return CanonicalMaterializationResponse(
            decision="apply",
            actions=[CanonicalPayloadAction(action="update", target_ref="r1", text="new")],
            reason="test",
        )


class _FakeXmlRunner:
    def __init__(self, xml_responses: list[str]) -> None:
        self.xml_responses = list(xml_responses)

    async def run_structured_messages(self, **kwargs):
        output_type = kwargs["output_type"]
        if output_type is CanonicalMaterializationReflectReview:
            return CanonicalMaterializationReflectReview(passed=True)
        return CanonicalMaterializationResponse(
            decision="apply",
            xml=self.xml_responses.pop(0),
            reason="test",
        )


class _RaisingMaterializer:
    def __init__(self, error: Exception) -> None:
        self.error = error

    async def materialize(self, **_kwargs):
        raise self.error


def _write_canonical_actual_window(
    tmp_path: Path,
    *,
    law: str = "bgb",
    from_date: str = "2020-01-01",
    to_date: str = "2020-01-02",
    before_paragraphs: list[str],
    after_paragraphs: list[str],
    changed_target_key: str = "Paragraph:1",
) -> Path:
    diff_dir = (
        tmp_path
        / "data"
        / "reviewer"
        / "scoring"
        / "actual_diffs"
        / law
    )
    diff_dir.mkdir(parents=True)
    diff_path = diff_dir / f"{from_date}__{to_date}.diff.json"
    diff_path.write_text(
        PreparedConsolidatedDiff(
            law=law,
            from_date=from_date,
            to_date=to_date,
            from_structure_path="",
            to_structure_path="",
            changed_target_keys=[changed_target_key],
            target_evidence={
                changed_target_key: PreparedDiffTargetEvidence(
                    change_kind=LawElementDifference.MODIFIED_DIRECTLY,
                    before_own_text="legacy before text is intentionally ignored",
                    after_own_text="legacy after text is intentionally ignored",
                )
            },
        ).model_dump_json(),
        encoding="utf-8",
    )
    _write_consolidated_law_xml(
        tmp_path,
        law=law,
        date=from_date,
        paragraphs=before_paragraphs,
    )
    _write_consolidated_law_xml(
        tmp_path,
        law=law,
        date=to_date,
        paragraphs=after_paragraphs,
    )
    return diff_path


def _write_consolidated_law_xml(
    tmp_path: Path,
    *,
    law: str,
    date: str,
    paragraphs: list[str],
) -> Path:
    law_dir = tmp_path / "data" / "reviewer" / "snapshots" / law
    law_dir.mkdir(parents=True, exist_ok=True)
    xml_path = law_dir / f"{date}.xml"
    p_xml = "\n".join(f"        <P>{paragraph}</P>" for paragraph in paragraphs)
    xml_path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<dokumente>
  <norm>
    <metadaten><enbez>§ 1</enbez><titel>Test</titel></metadaten>
    <textdaten><text><Content>
{p_xml}
    </Content></text></textdaten>
  </norm>
</dokumente>
""",
        encoding="utf-8",
    )
    return xml_path


class _CapturingMaterializer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def materialize(self, **kwargs):
        self.calls.append(kwargs)
        op = kwargs["op"]
        target_key = kwargs.get("rewrite_root_key_override")
        return CanonicalMaterializationOutcome(
            op_id=op.op_id,
            result=CanonicalMutationResult(
                op_id=op.op_id,
                status="applied_verified",
                transaction_type="canonical_capture",
                target_key=target_key,
                changed_keys=[target_key] if target_key else [],
            ),
            selected_keys=(target_key,) if target_key else (),
            decision="apply",
            reason="captured",
            changed_keys=[target_key] if target_key else [],
            debug={"captured_task_hint": kwargs.get("task_hint_override")},
        )


def _path(*segments: tuple[VisibleTargetSegmentType, str]) -> VisibleTargetPath:
    return VisibleTargetPath(
        segments=[
            VisibleTargetSegment(type=segment_type, identifier=identifier)
            for segment_type, identifier in segments
        ]
    )


def test_canonical_transaction_batches_keep_independent_sibling_edits_on_leaf_roots(monkeypatch) -> None:
    def reject_unused_prompt(*args, **kwargs):
        pytest.fail("transaction planning only needs the resolved rewrite root")

    monkeypatch.setattr(CanonicalPromptRenderer, "render_document", reject_unused_prompt)
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:8")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="8",
                        key="Paragraph:93/Absatz:8",
                        content=[
                            child_part("Paragraph:93/Absatz:8/Nummer:1"),
                            child_part("Paragraph:93/Absatz:8/Nummer:2"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1",
                                key="Paragraph:93/Absatz:8/Nummer:1",
                                content=[text_part("old 1")],
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="2",
                                key="Paragraph:93/Absatz:8/Nummer:2",
                                content=[text_part("old 2")],
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    ops = [
        CleanStep1Op(
            op_id="op-1",
            action=NormalizationAction.UPDATE,
            affected_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "93"),
                    (VisibleTargetSegmentType.ABSATZ, "8"),
                    (VisibleTargetSegmentType.NUMMER, "1"),
                )
            ],
        ),
        CleanStep1Op(
            op_id="op-2",
            action=NormalizationAction.UPDATE,
            affected_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "93"),
                    (VisibleTargetSegmentType.ABSATZ, "8"),
                    (VisibleTargetSegmentType.NUMMER, "2"),
                )
            ],
        ),
    ]

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in ops
        ],
    )

    assert len(batches) == 2
    assert [batch.ops[0].op_id for batch in batches] == ["op-1", "op-2"]
    assert [batch.transaction_kind for batch in batches] == ["replace_node", "replace_node"]
    assert [batch.rewrite_root_key for batch in batches] == [
        "Paragraph:93/Absatz:8/Nummer:1",
        "Paragraph:93/Absatz:8/Nummer:2",
    ]


def test_canonical_transaction_batches_group_same_exact_node_updates() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:8")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="8",
                        key="Paragraph:93/Absatz:8",
                        content=[text_part("old")],
                    )
                ],
            )
        ],
    )
    ops = [
        CleanStep1Op(
            op_id="op-1",
            action=NormalizationAction.UPDATE,
            affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "8"))],
        ),
        CleanStep1Op(
            op_id="op-2",
            action=NormalizationAction.UPDATE,
            affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "8"))],
        ),
    ]

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in ops
        ],
    )

    assert len(batches) == 1
    assert [op.op_id for op in batches[0].ops] == ["op-1", "op-2"]
    assert batches[0].transaction_kind == "replace_node"
    assert batches[0].dependency_reasons == ("same_write_set",)
    assert batches[0].rewrite_root_key == "Paragraph:93/Absatz:8"


def test_canonical_transaction_batches_mark_satz_context_lift() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:8")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="8",
                        key="Paragraph:93/Absatz:8",
                        content=[text_part("Satz eins. Satz zwei.")],
                    )
                ],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        scope=OperationScope.CONTENT,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "93"),
                (VisibleTargetSegmentType.ABSATZ, "8"),
                (VisibleTargetSegmentType.SATZ, "2"),
            )
        ],
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[_CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])],
    )

    assert batches[0].transaction_kind == "replace_node"
    assert batches[0].rewrite_root_key == "Paragraph:93/Absatz:8"
    assert batches[0].lift_reason == "satz_context_lift"
    assert batches[0].planner_debug()["lift_reason"] == "satz_context_lift"


def test_canonical_transaction_batches_lift_satz_add_to_real_node() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:8")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="8",
                        key="Paragraph:93/Absatz:8",
                        content=[text_part("Satz eins.")],
                    )
                ],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "93"),
                (VisibleTargetSegmentType.ABSATZ, "8"),
                (VisibleTargetSegmentType.SATZ, "2"),
            )
        ],
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[_CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])],
    )

    assert batches[0].transaction_kind == "replace_node"
    assert batches[0].rewrite_root_key == "Paragraph:93/Absatz:8"
    assert batches[0].planner_debug()["virtual_satz_lift"] is True


def test_canonical_transaction_batches_group_virtual_satz_delete_with_exact_child_delete() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="141",
                key="Paragraph:141",
                content=[child_part("Paragraph:141/Absatz:1")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:141/Absatz:1",
                        content=[child_part("Paragraph:141/Absatz:1/Nummer:3")],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="3",
                                key="Paragraph:141/Absatz:1/Nummer:3",
                                content=[text_part("old")],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    delete_satz_nummer = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.DELETE,
        scope=OperationScope.CONTENT,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "141"),
                (VisibleTargetSegmentType.ABSATZ, "1"),
                (VisibleTargetSegmentType.SATZ, "1"),
                (VisibleTargetSegmentType.NUMMER, "3"),
            )
        ],
    )
    delete_nummer = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.DELETE,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "141"),
                (VisibleTargetSegmentType.ABSATZ, "1"),
                (VisibleTargetSegmentType.NUMMER, "3"),
            )
        ],
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [delete_satz_nummer, delete_nummer]
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "replace_node"
    assert batches[0].rewrite_root_key == "Paragraph:141/Absatz:1/Nummer:3"
    assert batches[0].planner_debug()["virtual_satz_lift"] is True


def test_canonical_transaction_batches_send_delete_and_descendant_update_to_review() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:8")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="8",
                        key="Paragraph:93/Absatz:8",
                        content=[child_part("Paragraph:93/Absatz:8/Nummer:1")],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1",
                                key="Paragraph:93/Absatz:8/Nummer:1",
                                content=[text_part("old")],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    delete = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.DELETE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "8"))],
    )
    update = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.UPDATE,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "93"),
                (VisibleTargetSegmentType.ABSATZ, "8"),
                (VisibleTargetSegmentType.NUMMER, "1"),
            )
        ],
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [delete, update]
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "manual_review"
    assert batches[0].dependency_reasons == ("destructive_target_dependency",)


def test_canonical_transaction_batches_group_delete_and_add_sibling_as_edit_children() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:1")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:93/Absatz:1",
                        content=[text_part("old")],
                    )
                ],
            )
        ],
    )
    delete = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.DELETE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )
    add = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "2"))],
        insert_anchor=InsertAnchor(
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "1")),
            relation="after",
        ),
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [delete, add]
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "edit_children"
    assert batches[0].rewrite_root_key == "Paragraph:93"
    assert batches[0].minimal_write_set == {
        "kind": "edit_children",
        "root_key": "Paragraph:93",
        "child_type": "Absatz",
    }
    assert batches[0].dependency_reasons == ("destructive_target_dependency",)


def test_canonical_transaction_batches_keep_single_container_recast_as_replace_subtree() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="Buch-X",
                key="Chapter:Buch-X",
                content=[child_part("Chapter:Buch-X/Chapter:Abschnitt-Y")],
                children=[
                    CanonicalNode(
                        node_type="Chapter",
                        identifier="Abschnitt-Y",
                        key="Chapter:Buch-X/Chapter:Abschnitt-Y",
                        content=[child_part("Chapter:Buch-X/Chapter:Abschnitt-Y/Paragraph:99")],
                        children=[
                            CanonicalNode(
                                node_type="Paragraph",
                                identifier="99",
                                key="Chapter:Buch-X/Chapter:Abschnitt-Y/Paragraph:99",
                                content=[text_part("old")],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    recast = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.RECAST,
        scope=OperationScope.CONTAINER,
        affected_targets=[
            _path((VisibleTargetSegmentType.BUCH, "X"), (VisibleTargetSegmentType.ABSCHNITT, "Y"))
        ],
        result_targets=[
            _path((VisibleTargetSegmentType.BUCH, "X"), (VisibleTargetSegmentType.ABSCHNITT, "Y"))
        ],
        source_quote="Buch X Abschnitt Y wird wie folgt gefasst:",
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(
                op=recast,
                source_key=("doc", "unit"),
                preferred_target_keys=["Chapter:Buch-X/Chapter:Abschnitt-Y"],
            )
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "replace_subtree"
    assert batches[0].rewrite_root_key == "Chapter:Buch-X/Chapter:Abschnitt-Y"
    assert batches[0].minimal_write_set == {
        "kind": "replace_subtree",
        "root_key": "Chapter:Buch-X/Chapter:Abschnitt-Y",
        "child_type": None,
    }
    assert batches[0].ops == (recast,)


def test_canonical_transaction_batches_group_recast_and_add_following_paragraph_as_edit_children() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="040010020",
                key="Chapter:040010020",
                content=[child_part("Chapter:040010020/Paragraph:138d")],
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="138d",
                        key="Chapter:040010020/Paragraph:138d",
                        content=[text_part("old")],
                    )
                ],
            )
        ],
    )
    recast = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.RECAST,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "138d"))],
    )
    add = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "138e"))],
        insert_anchor=InsertAnchor(
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "138d")),
            relation="after",
        ),
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [recast, add]
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "edit_children"
    assert batches[0].rewrite_root_key == "Chapter:040010020"
    assert batches[0].minimal_write_set == {
        "kind": "edit_children",
        "root_key": "Chapter:040010020",
        "child_type": "Paragraph",
    }
    assert batches[0].dependency_reasons == ("destructive_target_dependency",)


def test_canonical_transaction_batches_group_root_preserving_recast_and_child_add_as_replace_subtree() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="230",
                key="Paragraph:230",
                content=[text_part("old")],
            )
        ],
    )
    recast = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.RECAST,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "230"))],
        result_targets=[
            _path((VisibleTargetSegmentType.PARAGRAPH, "230"), (VisibleTargetSegmentType.ABSATZ, "1"))
        ],
    )
    add = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[
            _path((VisibleTargetSegmentType.PARAGRAPH, "230"), (VisibleTargetSegmentType.ABSATZ, "2"))
        ],
        insert_anchor=InsertAnchor(
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "230"), (VisibleTargetSegmentType.ABSATZ, "1")),
            relation="after",
        ),
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [recast, add]
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "replace_subtree"
    assert batches[0].rewrite_root_key == "Paragraph:230"
    assert batches[0].minimal_write_set == {
        "kind": "replace_subtree",
        "root_key": "Paragraph:230",
        "child_type": None,
    }
    assert batches[0].dependency_reasons == ("add_anchor_dependency", "destructive_target_dependency")


def test_canonical_transaction_batches_do_not_group_child_delete_with_parent_sibling_add() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="020030",
                key="Chapter:020030",
                content=[child_part("Chapter:020030/Paragraph:58")],
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="58",
                        key="Chapter:020030/Paragraph:58",
                        content=[child_part("Chapter:020030/Paragraph:58/Nummer:2")],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="2",
                                key="Chapter:020030/Paragraph:58/Nummer:2",
                                content=[text_part("old")],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    delete_nummer = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.DELETE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "58"), (VisibleTargetSegmentType.NUMMER, "2"))],
    )
    add_paragraph = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "58a"))],
        insert_anchor=InsertAnchor(
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "58")),
            relation="after",
        ),
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [delete_nummer, add_paragraph]
        ],
    )

    assert len(batches) == 2
    assert [batch.transaction_kind for batch in batches] == ["remove_node", "create_child"]
    assert [batch.rewrite_root_key for batch in batches] == ["Chapter:020030/Paragraph:58/Nummer:2", None]


def test_canonical_transaction_batches_group_structural_renames_as_edit_children() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[child_part("Paragraph:1/Absatz:2")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Paragraph:1/Absatz:2",
                        content=[
                            child_part("Paragraph:1/Absatz:2/Nummer:6"),
                            child_part("Paragraph:1/Absatz:2/Nummer:7"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="6",
                                key="Paragraph:1/Absatz:2/Nummer:6",
                                content=[text_part("six")],
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="7",
                                key="Paragraph:1/Absatz:2/Nummer:7",
                                content=[text_part("seven")],
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    ops = [
        CleanStep1Op(
            op_id="op-1",
            action=NormalizationAction.RENAME,
            scope=OperationScope.STRUCTURE,
            affected_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "1"),
                    (VisibleTargetSegmentType.ABSATZ, "2"),
                    (VisibleTargetSegmentType.NUMMER, "6"),
                )
            ],
            result_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "1"),
                    (VisibleTargetSegmentType.ABSATZ, "2"),
                    (VisibleTargetSegmentType.NUMMER, "7"),
                )
            ],
        ),
        CleanStep1Op(
            op_id="op-2",
            action=NormalizationAction.RENAME,
            scope=OperationScope.STRUCTURE,
            affected_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "1"),
                    (VisibleTargetSegmentType.ABSATZ, "2"),
                    (VisibleTargetSegmentType.NUMMER, "7"),
                )
            ],
            result_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "1"),
                    (VisibleTargetSegmentType.ABSATZ, "2"),
                    (VisibleTargetSegmentType.NUMMER, "8"),
                )
            ],
        ),
    ]

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in ops
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "edit_children"
    assert batches[0].rewrite_root_key == "Paragraph:1/Absatz:2"
    assert batches[0].minimal_write_set == {
        "kind": "edit_children",
        "root_key": "Paragraph:1/Absatz:2",
        "child_type": "Nummer",
    }


def test_canonical_edit_children_applies_structural_rename_cascade_without_llm() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[child_part("Paragraph:1/Absatz:2")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Paragraph:1/Absatz:2",
                        content=[
                            child_part("Paragraph:1/Absatz:2/Nummer:6"),
                            child_part("Paragraph:1/Absatz:2/Nummer:7"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="6",
                                key="Paragraph:1/Absatz:2/Nummer:6",
                                content=[text_part("six")],
                                own_text="six",
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="7",
                                key="Paragraph:1/Absatz:2/Nummer:7",
                                content=[text_part("seven")],
                                own_text="seven",
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    ops = [
        CleanStep1Op(
            op_id="op-1",
            action=NormalizationAction.RENAME,
            scope=OperationScope.STRUCTURE,
            affected_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "1"),
                    (VisibleTargetSegmentType.ABSATZ, "2"),
                    (VisibleTargetSegmentType.NUMMER, "6"),
                )
            ],
            result_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "1"),
                    (VisibleTargetSegmentType.ABSATZ, "2"),
                    (VisibleTargetSegmentType.NUMMER, "7"),
                )
            ],
        ),
        CleanStep1Op(
            op_id="op-2",
            action=NormalizationAction.RENAME,
            scope=OperationScope.STRUCTURE,
            affected_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "1"),
                    (VisibleTargetSegmentType.ABSATZ, "2"),
                    (VisibleTargetSegmentType.NUMMER, "7"),
                )
            ],
            result_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "1"),
                    (VisibleTargetSegmentType.ABSATZ, "2"),
                    (VisibleTargetSegmentType.NUMMER, "8"),
                )
            ],
        ),
    ]
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in ops
        ],
    )[0]

    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=object(),
            batch=batch,
            batch_index=1,
            source_units=[],
        )
    )

    assert [outcome.result.status for outcome in outcomes] == ["applied_verified", "applied_verified"]
    assert document.find("Paragraph:1/Absatz:2/Nummer:6") is None
    assert document.find("Paragraph:1/Absatz:2/Nummer:7").own_text == "six"
    assert document.find("Paragraph:1/Absatz:2/Nummer:8").own_text == "seven"
    assert [child.key for child in document.find("Paragraph:1/Absatz:2").children] == [
        "Paragraph:1/Absatz:2/Nummer:7",
        "Paragraph:1/Absatz:2/Nummer:8",
    ]


def test_canonical_edit_children_deletes_target_slot_before_rename_cascade() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="2290",
                key="Paragraph:2290",
                content=[
                    child_part("Paragraph:2290/Absatz:3"),
                    child_part("Paragraph:2290/Absatz:4"),
                ],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="3",
                        key="Paragraph:2290/Absatz:3",
                        content=[text_part("delete me")],
                        own_text="delete me",
                    ),
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="4",
                        key="Paragraph:2290/Absatz:4",
                        content=[text_part("keep me")],
                        own_text="keep me",
                    ),
                ],
            )
        ],
    )
    delete_3 = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.DELETE,
        scope=OperationScope.STRUCTURE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "2290"), (VisibleTargetSegmentType.ABSATZ, "3"))],
    )
    rename_4_to_3 = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.RENAME,
        scope=OperationScope.STRUCTURE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "2290"), (VisibleTargetSegmentType.ABSATZ, "4"))],
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "2290"), (VisibleTargetSegmentType.ABSATZ, "3"))],
    )
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [delete_3, rename_4_to_3]
        ],
    )[0]

    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=object(),
            batch=batch,
            batch_index=1,
            source_units=[],
        )
    )

    parent = document.find("Paragraph:2290")
    assert parent is not None
    assert [child.key for child in parent.children] == ["Paragraph:2290/Absatz:3"]
    assert document.find("Paragraph:2290/Absatz:3").own_text == "keep me"
    assert [outcome.result.status for outcome in outcomes] == ["applied_verified", "applied_verified"]
    assert outcomes[1].debug["rename"]["new_key"] == "Paragraph:2290/Absatz:3"


def test_canonical_edit_children_deduplicates_identical_rename_edges() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="475",
                key="Paragraph:475",
                content=[child_part("Paragraph:475/Absatz:6")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="6",
                        key="Paragraph:475/Absatz:6",
                        content=[text_part("six")],
                        own_text="six",
                    )
                ],
            )
        ],
    )
    rename_a = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.RENAME,
        scope=OperationScope.STRUCTURE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "475"), (VisibleTargetSegmentType.ABSATZ, "6"))],
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "475"), (VisibleTargetSegmentType.ABSATZ, "4"))],
    )
    rename_b = rename_a.model_copy(update={"op_id": "op-2"})
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [rename_a, rename_b]
        ],
    )[0]

    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=object(),
            batch=batch,
            batch_index=1,
            source_units=[],
        )
    )

    parent = document.find("Paragraph:475")
    assert parent is not None
    assert [child.key for child in parent.children] == ["Paragraph:475/Absatz:4"]
    assert [outcome.result.status for outcome in outcomes] == ["applied_verified", "applied_verified"]
    assert all(outcome.debug["rename"]["deduplicated_edge"] is True for outcome in outcomes)


def test_canonical_edit_children_applies_delete_and_rename_identity_cascade() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[
                    child_part("Paragraph:1/Absatz:3"),
                    child_part("Paragraph:1/Absatz:4"),
                    child_part("Paragraph:1/Absatz:5"),
                    child_part("Paragraph:1/Absatz:6"),
                ],
                children=[
                    CanonicalNode(node_type="Absatz", identifier="3", key="Paragraph:1/Absatz:3", content=[text_part("three")], own_text="three"),
                    CanonicalNode(node_type="Absatz", identifier="4", key="Paragraph:1/Absatz:4", content=[text_part("four")], own_text="four"),
                    CanonicalNode(node_type="Absatz", identifier="5", key="Paragraph:1/Absatz:5", content=[text_part("five")], own_text="five"),
                    CanonicalNode(node_type="Absatz", identifier="6", key="Paragraph:1/Absatz:6", content=[text_part("six")], own_text="six"),
                ],
            )
        ],
    )
    ops = [
        CleanStep1Op(
            op_id="delete-3",
            action=NormalizationAction.DELETE,
            scope=OperationScope.STRUCTURE,
            affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "3"))],
        ),
        CleanStep1Op(
            op_id="rename-4",
            action=NormalizationAction.RENAME,
            scope=OperationScope.STRUCTURE,
            affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "4"))],
            result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "3"))],
        ),
        CleanStep1Op(
            op_id="delete-5",
            action=NormalizationAction.DELETE,
            scope=OperationScope.STRUCTURE,
            affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "5"))],
        ),
        CleanStep1Op(
            op_id="rename-6",
            action=NormalizationAction.RENAME,
            scope=OperationScope.STRUCTURE,
            affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "6"))],
            result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "4"))],
        ),
    ]
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[_CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[]) for op in ops],
    )[0]

    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=object(),
            batch=batch,
            batch_index=1,
            source_units=[],
        )
    )

    parent = document.find("Paragraph:1")
    assert parent is not None
    assert [child.key for child in parent.children] == ["Paragraph:1/Absatz:3", "Paragraph:1/Absatz:4"]
    assert document.find("Paragraph:1/Absatz:3").own_text == "four"
    assert document.find("Paragraph:1/Absatz:4").own_text == "six"
    assert [outcome.result.status for outcome in outcomes] == ["applied_verified"] * 4


def test_canonical_edit_children_deduplicates_identical_delete_targets() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[child_part("Paragraph:1/Absatz:3")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="3",
                        key="Paragraph:1/Absatz:3",
                        content=[text_part("three")],
                        own_text="three",
                    )
                ],
            )
        ],
    )
    delete_a = CleanStep1Op(
        op_id="delete-a",
        action=NormalizationAction.DELETE,
        scope=OperationScope.STRUCTURE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "3"))],
    )
    delete_b = delete_a.model_copy(update={"op_id": "delete-b"})
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [delete_a, delete_b]
        ],
    )[0]

    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=object(),
            batch=batch,
            batch_index=1,
            source_units=[],
        )
    )

    assert document.find("Paragraph:1/Absatz:3") is None
    assert [outcome.result.status for outcome in outcomes] == ["applied_verified", "applied_verified"]
    assert outcomes[1].debug["delete"]["deduplicated_target"] is True


def test_canonical_edit_children_rebases_content_update_after_rename_cascade() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[
                    child_part("Paragraph:1/Absatz:3"),
                    child_part("Paragraph:1/Absatz:4"),
                ],
                children=[
                    CanonicalNode(node_type="Absatz", identifier="3", key="Paragraph:1/Absatz:3", content=[text_part("three")], own_text="three"),
                    CanonicalNode(node_type="Absatz", identifier="4", key="Paragraph:1/Absatz:4", content=[text_part("old sentence 1. old sentence 2.")], own_text="old sentence 1. old sentence 2."),
                ],
            )
        ],
    )
    delete_3 = CleanStep1Op(
        op_id="delete-3",
        action=NormalizationAction.DELETE,
        scope=OperationScope.STRUCTURE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "3"))],
    )
    rename_4 = CleanStep1Op(
        op_id="rename-4",
        action=NormalizationAction.RENAME,
        scope=OperationScope.STRUCTURE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "4"))],
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "3"))],
    )
    update_sentence = CleanStep1Op(
        op_id="update-satz",
        action=NormalizationAction.UPDATE,
        scope=OperationScope.CONTENT,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "4"),
                (VisibleTargetSegmentType.SATZ, "2"),
            )
        ],
        source_quote="In Satz 2 werden die Wörter ersetzt.",
    )
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [delete_3, rename_4, update_sentence]
        ],
    )[0]
    materializer = _CapturingMaterializer()

    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=materializer,
            batch=batch,
            batch_index=1,
            source_units=[],
            request_scope="group-2:batch-1",
        )
    )

    assert batch.transaction_kind == "edit_children"
    assert "structural_cascade_content" in batch.dependency_reasons
    assert [outcome.result.status for outcome in outcomes] == ["applied_verified", "applied_verified", "applied_verified"]
    assert materializer.calls[0]["rewrite_root_key_override"] == "Paragraph:1/Absatz:3"
    assert materializer.calls[0]["request_scope"] == (
        "group-2:batch-1:materialization-1"
    )
    effective_op = materializer.calls[0]["op"]
    assert effective_op.affected_targets[0].key == "Paragraph:1/Absatz:3/Satz:2"
    task_hint = materializer.calls[0]["task_hint_override"]
    assert "bisher Absatz 4 -> jetzt Absatz 3" in task_hint
    assert "genannten Satz innerhalb dieses finalen Kind-Elements" in task_hint


def test_canonical_edit_children_groups_add_and_rename_cascade() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[child_part("Paragraph:1/Absatz:2")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Paragraph:1/Absatz:2",
                        content=[
                            child_part("Paragraph:1/Absatz:2/Nummer:5"),
                            child_part("Paragraph:1/Absatz:2/Nummer:6"),
                            child_part("Paragraph:1/Absatz:2/Nummer:7"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="5",
                                key="Paragraph:1/Absatz:2/Nummer:5",
                                content=[text_part("five")],
                                own_text="five",
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="6",
                                key="Paragraph:1/Absatz:2/Nummer:6",
                                content=[text_part("six")],
                                own_text="six",
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="7",
                                key="Paragraph:1/Absatz:2/Nummer:7",
                                content=[text_part("seven")],
                                own_text="seven",
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    add_6 = CleanStep1Op(
        op_id="op-add",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "2"),
                (VisibleTargetSegmentType.NUMMER, "6"),
            )
        ],
        insert_anchor=InsertAnchor(
            target=_path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "2"),
                (VisibleTargetSegmentType.NUMMER, "5"),
            ),
            relation="after",
        ),
    )
    rename_6 = CleanStep1Op(
        op_id="op-rename-6",
        action=NormalizationAction.RENAME,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "2"),
                (VisibleTargetSegmentType.NUMMER, "6"),
            )
        ],
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "2"),
                (VisibleTargetSegmentType.NUMMER, "7"),
            )
        ],
    )
    rename_7 = CleanStep1Op(
        op_id="op-rename-7",
        action=NormalizationAction.RENAME,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "2"),
                (VisibleTargetSegmentType.NUMMER, "7"),
            )
        ],
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "2"),
                (VisibleTargetSegmentType.NUMMER, "8"),
            )
        ],
    )
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [add_6, rename_6, rename_7]
        ],
    )[0]

    assert batch.transaction_kind == "edit_children"
    assert batch.dependency_reasons == ("same_write_set", "structural_cascade")
    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=CanonicalLLMMaterializer(runner=_FakeXmlRunner(['<num id="6"><text>new six</text></num>'])),
            batch=batch,
            batch_index=1,
            source_units=[],
        )
    )

    assert [outcome.result.status for outcome in outcomes] == [
        "applied_verified",
        "applied_verified",
        "applied_verified",
    ]
    assert [child.key for child in document.find("Paragraph:1/Absatz:2").children] == [
        "Paragraph:1/Absatz:2/Nummer:5",
        "Paragraph:1/Absatz:2/Nummer:6",
        "Paragraph:1/Absatz:2/Nummer:7",
        "Paragraph:1/Absatz:2/Nummer:8",
    ]
    assert document.find("Paragraph:1/Absatz:2/Nummer:6").own_text == "new six"
    assert document.find("Paragraph:1/Absatz:2/Nummer:7").own_text == "six"
    assert document.find("Paragraph:1/Absatz:2/Nummer:8").own_text == "seven"


def test_canonical_transaction_batches_order_add_anchor_dependency_without_batching() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:1")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:93/Absatz:1",
                        content=[text_part("old")],
                    )
                ],
            )
        ],
    )
    add_2 = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "2"))],
        insert_anchor=InsertAnchor(
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "1")),
            relation="after",
        ),
    )
    add_3 = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "3"))],
        insert_anchor=InsertAnchor(
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "2")),
            relation="after",
        ),
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [add_2, add_3]
        ],
    )

    assert len(batches) == 1
    assert [op.op_id for op in batches[0].ops] == ["op-1", "op-2"]
    assert batches[0].transaction_kind == "edit_children"
    assert batches[0].dependency_reasons == ("add_anchor_dependency", "same_write_set")


def test_canonical_runner_splits_multi_result_adds_into_ordered_child_creates() -> None:
    parent = _path((VisibleTargetSegmentType.PARAGRAPH, "379"), (VisibleTargetSegmentType.ABSATZ, "2"))
    targets = [
        _path((VisibleTargetSegmentType.PARAGRAPH, "379"), (VisibleTargetSegmentType.ABSATZ, "2"), (VisibleTargetSegmentType.NUMMER, item))
        for item in ["1e", "1f", "1g"]
    ]
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        affected_targets=[parent],
        result_targets=targets,
    )
    source_key_by_op_id = {"op-1": ("doc", "unit")}

    records = _expanded_canonical_op_records(
        ops=[op],
        source_key_by_op_id=source_key_by_op_id,
        preferred_keys_by_source={
            ("doc", "unit"): [
                "Paragraph:379/Absatz:2/Nummer:1e",
                "Paragraph:379/Absatz:2/Nummer:1f",
                "Paragraph:379/Absatz:2/Nummer:1g",
            ]
        },
    )

    assert [record.op.op_id for record in records] == [
        "op-1::result-1",
        "op-1::result-2",
        "op-1::result-3",
    ]
    assert [record.op.result_targets[0].leaf.identifier for record in records] == ["1e", "1f", "1g"]
    assert records[1].op.insert_anchor is not None
    assert records[1].op.insert_anchor.target.leaf.identifier == "1e"
    assert records[2].op.insert_anchor is not None
    assert records[2].op.insert_anchor.target.leaf.identifier == "1f"
    assert records[1].preferred_target_keys == ["Paragraph:379/Absatz:2/Nummer:1f"]
    assert source_key_by_op_id["op-1::result-3"] == ("doc", "unit")


def test_canonical_runner_splits_mixed_toc_and_body_targets() -> None:
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        scope=OperationScope.TOC,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-211"),
            ),
            _path((VisibleTargetSegmentType.PARAGRAPH, "211")),
        ],
        result_targets=[
            _path(
                (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-211"),
            ),
            _path((VisibleTargetSegmentType.PARAGRAPH, "211")),
        ],
    )
    records = _expanded_canonical_op_records(
        ops=[op],
        source_key_by_op_id={"op-1": ("doc", "unit")},
        preferred_keys_by_source={
            ("doc", "unit"): [
                "TOC:Inhaltsübersicht/TOCEntry:Paragraph-211",
                "Chapter:040/Paragraph:211",
            ]
        },
    )

    assert [record.op.op_id for record in records] == ["op-1::toc", "op-1::body"]
    assert records[0].op.scope == OperationScope.TOC
    assert records[1].op.scope == OperationScope.HEADING
    assert records[0].preferred_target_keys == ["TOC:Inhaltsübersicht/TOCEntry:Paragraph-211"]
    assert records[1].preferred_target_keys == ["Chapter:040/Paragraph:211"]


def test_canonical_runner_splits_body_target_from_mixed_preferred_keys() -> None:
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        scope=OperationScope.TOC,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-211"),
            )
        ],
        result_targets=[
            _path(
                (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-211"),
            )
        ],
    )

    records = _expanded_canonical_op_records(
        ops=[op],
        source_key_by_op_id={"op-1": ("doc", "unit")},
        preferred_keys_by_source={
            ("doc", "unit"): [
                "TOC:Inhaltsübersicht/TOCEntry:Paragraph-211",
                "Chapter:040/Paragraph:211",
            ]
        },
    )

    assert [record.op.op_id for record in records] == ["op-1::toc", "op-1::body"]
    assert records[1].op.affected_targets[0].render() == "§ 211"
    assert records[1].op.result_targets[0].render() == "§ 211"
    assert records[1].op.scope == OperationScope.HEADING


def test_canonical_transaction_batches_resolve_toc_entry_updates_to_entries() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="TOC",
                identifier="Inhaltsübersicht",
                key="TOC:Inhaltsübersicht",
                content=[child_part("TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten")],
                children=[
                    CanonicalNode(
                        node_type="TOCHeading",
                        identifier="Heading-Anzeigepflichten",
                        key="TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten",
                        content=[
                            text_part("Anzeigepflichten"),
                            child_part(
                                "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138d"
                            ),
                            child_part(
                                "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138e"
                            ),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="TOCEntry",
                                identifier="Paragraph-138d",
                                key="TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138d",
                                content=[text_part("§ 138d")],
                            ),
                            CanonicalNode(
                                node_type="TOCEntry",
                                identifier="Paragraph-138e",
                                key="TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138e",
                                content=[text_part("§ 138e")],
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    ops = [
        CleanStep1Op(
            op_id="op-1",
            action=NormalizationAction.UPDATE,
            affected_targets=[
                _path(
                    (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                    (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-138d"),
                )
            ],
        ),
        CleanStep1Op(
            op_id="op-2",
            action=NormalizationAction.UPDATE,
            affected_targets=[
                _path(
                    (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                    (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-138e"),
                )
            ],
        ),
    ]

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in ops
        ],
    )

    assert len(batches) == 2
    assert [batch.ops[0].op_id for batch in batches] == ["op-1", "op-2"]
    assert [batch.transaction_kind for batch in batches] == ["replace_node", "replace_node"]
    assert [batch.rewrite_root_key for batch in batches] == [
        "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138d",
        "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138e",
    ]


def test_canonical_transaction_batches_group_multiple_toc_child_insertions() -> None:
    heading_key = "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten"
    existing_key = f"{heading_key}/TOCEntry:Paragraph-138c"
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="TOC",
                identifier="Inhaltsübersicht",
                key="TOC:Inhaltsübersicht",
                content=[child_part(heading_key)],
                children=[
                    CanonicalNode(
                        node_type="TOCHeading",
                        identifier="Heading-Anzeigepflichten",
                        key=heading_key,
                        content=[child_part(existing_key)],
                        children=[
                            CanonicalNode(
                                node_type="TOCEntry",
                                identifier="Paragraph-138c",
                                key=existing_key,
                                content=[text_part("§ 138c")],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    ops = []
    previous = "Paragraph-138c"
    for identifier in ["Paragraph-138d", "Paragraph-138e", "Paragraph-138f"]:
        ops.append(
            CleanStep1Op(
                op_id=f"add-{identifier}",
                action=NormalizationAction.ADD,
                scope=OperationScope.STRUCTURE,
                result_targets=[
                    _path(
                        (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                        (VisibleTargetSegmentType.TOC_ENTRY, identifier),
                    )
                ],
                insert_anchor=InsertAnchor(
                    target=_path(
                        (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                        (VisibleTargetSegmentType.TOC_ENTRY, previous),
                    ),
                    relation="after",
                ),
            )
        )
        previous = identifier

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(
                op=op,
                source_key=("doc", op.op_id),
                preferred_target_keys=[f"{heading_key}/TOCEntry:{op.result_targets[0].leaf.identifier}"],
            )
            for op in ops
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "edit_children"
    assert batches[0].minimal_write_set == {
        "kind": "edit_children",
        "root_key": heading_key,
        "child_type": "TOCEntry",
    }
    assert [op.op_id for op in batches[0].ops] == [
        "add-Paragraph-138d",
        "add-Paragraph-138e",
        "add-Paragraph-138f",
    ]
    assert "add_anchor_dependency" in batches[0].dependency_reasons


def test_canonical_transaction_batches_use_preferred_toc_keys_for_edit_children_type() -> None:
    heading_key = "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten"
    existing_key = f"{heading_key}/TOCEntry:Paragraph-138c"
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="TOC",
                identifier="Inhaltsübersicht",
                key="TOC:Inhaltsübersicht",
                content=[child_part(heading_key)],
                children=[
                    CanonicalNode(
                        node_type="TOCHeading",
                        identifier="Heading-Anzeigepflichten",
                        key=heading_key,
                        content=[child_part(existing_key)],
                        children=[
                            CanonicalNode(
                                node_type="TOCEntry",
                                identifier="Paragraph-138c",
                                key=existing_key,
                                content=[text_part("§ 138c")],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    ops = []
    previous = "138c"
    for identifier in ["138d", "138e"]:
        ops.append(
            CleanStep1Op(
                op_id=f"add-{identifier}",
                action=NormalizationAction.ADD,
                scope=OperationScope.TOC,
                result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, identifier))],
                insert_anchor=InsertAnchor(
                    target=_path((VisibleTargetSegmentType.PARAGRAPH, previous)),
                    relation="after",
                ),
            )
        )
        previous = identifier

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(
                op=op,
                source_key=("doc", op.op_id),
                preferred_target_keys=[f"{heading_key}/TOCEntry:Paragraph-{op.result_targets[0].leaf.identifier}"],
            )
            for op in ops
        ],
    )

    assert len(batches) == 1
    assert batches[0].transaction_kind == "edit_children"
    assert batches[0].minimal_write_set == {
        "kind": "edit_children",
        "root_key": heading_key,
        "child_type": "TOCEntry",
    }


def test_canonical_transaction_batches_do_not_merge_whole_paragraph_adds_to_section() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="040010020",
                key="Chapter:040010020",
                content=[
                    child_part("Chapter:040010020/Paragraph:138d"),
                    child_part("Chapter:040010020/Paragraph:139"),
                ],
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="138d",
                        key="Chapter:040010020/Paragraph:138d",
                        content=[text_part("old 138d")],
                    ),
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="139",
                        key="Chapter:040010020/Paragraph:139",
                        content=[text_part("old 139")],
                    ),
                ],
            )
        ],
    )
    ops = [
        CleanStep1Op(
            op_id="op-1",
            action=NormalizationAction.ADD,
            result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "138e"))],
        ),
        CleanStep1Op(
            op_id="op-2",
            action=NormalizationAction.ADD,
            result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "138f"))],
        ),
    ]

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in ops
        ],
    )

    assert len(batches) == 2
    assert [batch.ops[0].op_id for batch in batches] == ["op-1", "op-2"]
    assert [batch.rewrite_root_key for batch in batches] == [None, None]


def test_canonical_transaction_batches_create_child_prefers_explicit_result_over_broad_preferred_key() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="60b",
                key="Paragraph:60b",
                content=[child_part("Paragraph:60b/Absatz:2")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Paragraph:60b/Absatz:2",
                        content=[child_part("Paragraph:60b/Absatz:2/Nummer:9")],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="9",
                                key="Paragraph:60b/Absatz:2/Nummer:9",
                                content=[text_part("old")],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "60b"),
                (VisibleTargetSegmentType.ABSATZ, "2"),
                (VisibleTargetSegmentType.NUMMER, "10"),
            )
        ],
        insert_anchor=InsertAnchor(
            target=_path(
                (VisibleTargetSegmentType.PARAGRAPH, "60b"),
                (VisibleTargetSegmentType.ABSATZ, "2"),
                (VisibleTargetSegmentType.NUMMER, "9"),
            ),
            relation="after",
        ),
    )

    batches = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(
                op=op,
                source_key=("doc", op.op_id),
                preferred_target_keys=["Paragraph:60b/Absatz:2"],
            )
        ],
    )

    assert batches[0].transaction_kind == "create_child"
    assert batches[0].minimal_write_set == {
        "kind": "create_child",
        "root_key": "Paragraph:60b/Absatz:2",
        "child_type": "Nummer",
    }
    assert batches[0].planner_debug()["target_key_source"] == "result_target"


def test_edit_children_create_child_hint_does_not_repeat_short_source_quote() -> None:
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        source_quote="(4) Nur der erste Satz aus der Planung.",
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "197"), (VisibleTargetSegmentType.ABSATZ, "4"))],
        rationale="Neuer Absatz 4 wird eingefügt.",
    )
    batch = CanonicalTransaction(
        transaction_id="tx-1",
        ops=(op,),
        source_keys=(("doc-1", "unit-1"),),
        preferred_target_keys=[],
        rewrite_root_key=None,
        kind=CanonicalTransactionKind.EDIT_CHILDREN,
        write_set=CanonicalWriteSet("edit_children", "Paragraph:197", "Absatz"),
    )

    hint = _edit_children_task_hint(batch=batch, op=op, before_order=[], current_order=[])

    assert "Neuer Absatz 4 wird eingefügt." in hint
    assert "Ergebnisziel: § 197 / Absatz 4" in hint
    assert "Nur der erste Satz aus der Planung" not in hint
    assert "Quelltext:" not in hint


def test_edit_children_inserts_children_without_rewriting_parent() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:1")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:93/Absatz:1",
                        content=[text_part("one")],
                    )
                ],
            )
        ],
    )
    add_2 = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "2"))],
        insert_anchor=InsertAnchor(
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "1")),
            relation="after",
        ),
    )
    add_3 = CleanStep1Op(
        op_id="op-2",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "3"))],
        insert_anchor=InsertAnchor(
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "2")),
            relation="after",
        ),
    )
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
            for op in [add_2, add_3]
        ],
    )[0]

    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=CanonicalLLMMaterializer(
                runner=_FakeXmlRunner(
                    [
                        '<absatz id="2"><text>two</text></absatz>',
                        '<absatz id="3"><text>three</text></absatz>',
                    ]
                )
            ),
            batch=batch,
            batch_index=1,
            source_units=[],
        )
    )

    parent = document.find("Paragraph:93")
    assert parent is not None
    assert [child.key for child in parent.children] == [
        "Paragraph:93/Absatz:1",
        "Paragraph:93/Absatz:2",
        "Paragraph:93/Absatz:3",
    ]
    assert [outcome.result.status for outcome in outcomes] == ["applied_verified", "applied_verified"]
    assert outcomes[0].debug["planner"]["transaction_kind"] == "create_child"
    assert outcomes[0].debug["edit_children"]["preserved_sibling_count"] == 1


def test_edit_children_discards_all_shadow_changes_when_later_subtask_fails() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part("Paragraph:93/Absatz:1")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:93/Absatz:1",
                        content=[text_part("one")],
                    )
                ],
            )
        ],
    )
    add_ops = [
        CleanStep1Op(
            op_id=f"op-{identifier}",
            action=NormalizationAction.ADD,
            scope=OperationScope.STRUCTURE,
            result_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "93"),
                    (VisibleTargetSegmentType.ABSATZ, identifier),
                )
            ],
        )
        for identifier in ("2", "3")
    ]
    batch = _canonical_transaction_batches(
        document=document,
        op_records=[
            _CanonicalOpRecord(
                op=op,
                source_key=("doc", op.op_id),
                preferred_target_keys=[],
            )
            for op in add_ops
        ],
    )[0]

    class _SecondSubtaskFails:
        def __init__(self) -> None:
            self.calls = 0

        async def materialize(self, *, document, op, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                key = "Paragraph:93/Absatz:2"
                assert document.insert_node(
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key=key,
                        content=[text_part("two")],
                    ),
                    parent_key="Paragraph:93",
                )
                return CanonicalMaterializationOutcome(
                    op_id=op.op_id,
                    result=CanonicalMutationResult(
                        op_id=op.op_id,
                        status="applied_verified",
                        transaction_type="add",
                        changed_keys=[key],
                        target_key=key,
                    ),
                    decision="apply",
                    changed_keys=[key],
                )
            return CanonicalMaterializationOutcome(
                op_id=op.op_id,
                result=CanonicalMutationResult(
                    op_id=op.op_id,
                    status="needs_review",
                    transaction_type="add",
                    errors=[{"code": "synthetic_failure", "message": "fail closed"}],
                ),
                decision="needs_review",
                reason="fail closed",
            )

    outcomes = asyncio.run(
        _execute_edit_children(
            document=document,
            materializer=_SecondSubtaskFails(),
            batch=batch,
            batch_index=1,
            source_units=[],
        )
    )

    parent = document.find("Paragraph:93")
    assert parent is not None
    assert [child.key for child in parent.children] == ["Paragraph:93/Absatz:1"]
    assert [outcome.result.status for outcome in outcomes] == [
        "needs_review",
        "needs_review",
    ]
    assert outcomes[0].result.changed_keys == []
    assert outcomes[0].debug["atomic_shadow"] == {
        "committed": False,
        "partial_apply_allowed": False,
        "original_status": "applied_verified",
        "discarded_changed_keys": ["Paragraph:93/Absatz:2"],
    }
    assert outcomes[1].result.errors[-1]["code"] == (
        "canonical_edit_children_atomic_rollback"
    )


def test_canonical_results_fill_path_trace_status_reason() -> None:
    path_traces = {
        ("doc", "unit"): ApplicationPathTrace(
            document_id="doc",
            unit_id="unit",
            status="planned",
        )
    }
    result = CanonicalMutationResult(
        op_id="op-1",
        status="needs_review",
        transaction_type="canonical_manual_review",
        errors=[{"code": "canonical_dependency_manual_review", "message": "Planner could not choose a safe transaction."}],
    )

    _apply_canonical_results_to_path_traces(
        [result],
        path_traces,
        {"op-1": ("doc", "unit")},
    )

    assert path_traces[("doc", "unit")].status == "needs_review"
    assert path_traces[("doc", "unit")].status_reason == "canonical_dependency_manual_review"


def test_canonical_results_do_not_overwrite_exception_with_later_success() -> None:
    path_traces = {
        ("doc", "unit"): ApplicationPathTrace(
            document_id="doc",
            unit_id="unit",
            status="planned",
        )
    }

    _apply_canonical_results_to_path_traces(
        [
            CanonicalMutationResult(
                op_id="op-1",
                status="exception_rolled_back",
                transaction_type="canonical_replace_subtree",
                errors=[{"code": "canonical_materialization_timeout", "message": "TimeoutError"}],
            ),
            CanonicalMutationResult(
                op_id="op-2",
                status="applied_verified",
                transaction_type="canonical_remove_node",
                changed_keys=["Paragraph:1"],
            ),
        ],
        path_traces,
        {
            "op-1": ("doc", "unit"),
            "op-2": ("doc", "unit"),
        },
    )

    trace = path_traces[("doc", "unit")]
    assert trace.status == "exception_rolled_back"
    assert trace.applied_op_count == 1
    assert trace.op_failure_count == 1
    assert trace.status_reason == "canonical_materialization_timeout"


def test_canonical_results_treat_reflect_warnings_as_accepted_not_failed() -> None:
    path_traces = {
        ("doc", "unit"): ApplicationPathTrace(
            document_id="doc",
            unit_id="unit",
            status="planned",
        )
    }

    _apply_canonical_results_to_path_traces(
        [
            CanonicalMutationResult(
                op_id="op-1",
                status="applied_with_reflect_warnings",
                transaction_type="update",
                changed_keys=["Paragraph:1"],
                errors=[{"code": "canonical_reflect_exhausted_warning", "message": "Accepted with warning."}],
            )
        ],
        path_traces,
        {"op-1": ("doc", "unit")},
    )

    trace = path_traces[("doc", "unit")]
    assert trace.status == "applied"
    assert trace.applied_op_count == 1
    assert trace.op_failure_count == 0
    assert trace.status_reason == "canonical_reflect_exhausted_warning"


def test_canonical_finalizer_resolves_planned_status_after_real_apply() -> None:
    path_traces = {
        ("doc", "covered"): ApplicationPathTrace(
            document_id="doc",
            unit_id="covered",
            status="planned",
            plan_op_count=1,
            expected_target_keys=["Chapter:1/Paragraph:1"],
        ),
        ("doc", "missing"): ApplicationPathTrace(
            document_id="doc",
            unit_id="missing",
            status="planned",
            plan_op_count=1,
            expected_target_keys=["Chapter:1/Paragraph:2"],
        ),
        ("doc", "noop"): ApplicationPathTrace(
            document_id="doc",
            unit_id="noop",
            status="planned",
            plan_op_count=0,
        ),
    }

    _finalize_unresolved_path_traces(path_traces, predicted_direct_keys={"Paragraph:1"})

    assert path_traces[("doc", "covered")].status == "covered_by_other_path"
    assert path_traces[("doc", "covered")].status_reason == "predicted_diff_covered_by_other_path"
    assert path_traces[("doc", "missing")].status == "skipped_no_diff_error"
    assert path_traces[("doc", "missing")].status_reason == "planned_ops_without_materialized_diff"
    assert path_traces[("doc", "noop")].status == "true_no_effect"


def test_canonical_scope_filter_removes_toc_ops_for_bgb_after_step1_split() -> None:
    mixed_op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[
            _path((VisibleTargetSegmentType.TOC, "TOC"), (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-1")),
            _path((VisibleTargetSegmentType.PARAGRAPH, "1")),
        ],
        result_targets=[
            _path((VisibleTargetSegmentType.TOC, "TOC"), (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-1")),
            _path((VisibleTargetSegmentType.PARAGRAPH, "1")),
        ],
        scope=OperationScope.TOC,
    )
    source_key_by_op_id = {"op-1": ("doc", "unit")}
    records = _expanded_canonical_op_records(
        ops=[mixed_op],
        source_key_by_op_id=source_key_by_op_id,
        preferred_keys_by_source={("doc", "unit"): ["TOC:Inhaltsübersicht/TOCEntry:Paragraph-1", "Paragraph:1"]},
    )

    filtered = _filter_canonical_scope_op_records(law="bgb", op_records=records)

    assert [record.op.scope for record in filtered] == [OperationScope.HEADING]
    assert filtered[0].op.affected_targets == [_path((VisibleTargetSegmentType.PARAGRAPH, "1"))]
    assert all(record.op.scope != OperationScope.TOC for record in filtered)


def test_actual_application_diff_is_rebuilt_from_canonical_xml(tmp_path: Path) -> None:
    diff_path = _write_canonical_actual_window(
        tmp_path,
        before_paragraphs=["(1) old", "(2) same"],
        after_paragraphs=["(1) new", "(2) same"],
        changed_target_key="Paragraph:1/Absatz:1",
    )

    actual = load_actual_canonical_prepared_diff(str(diff_path))

    evidence = actual.target_evidence["Paragraph:1/Absatz:1"]
    assert evidence.before_own_text == "old"
    assert evidence.after_own_text == "new"
    assert "(1)" not in (evidence.after_text or "")


def test_canonical_tx_runner_applies_planned_update_and_writes_prediction_artifacts(tmp_path: Path) -> None:
    diff_path = _write_canonical_actual_window(
        tmp_path,
        before_paragraphs=["old"],
        after_paragraphs=["new"],
    )
    source_unit = ApplicationSourceUnit(
        document_id="doc-1",
        unit_id="unit-1",
        rendered_graph_text="replace old with new",
        expected_target_keys=["Paragraph:1"],
    )
    window = ApplicationWindow(
        law="bgb",
        from_date="2020-01-01",
        to_date="2020-01-02",
        diff_path=str(diff_path),
        source_units=[source_unit],
    )
    base_doc = ConsolidatedLawStructure(
        law="bgb",
        date="2020-01-01",
        elements=[
            LawElement(
                type=LawStructureType.PARAGRAPH,
                identifier="1",
                xpath="/dokumente/norm[1]",
                text="old",
                own_text="old",
            )
        ],
    )
    clean_plan = CleanStep1Plan(
        ops=[
            CleanStep1Op(
                op_id="op-1",
                action=NormalizationAction.UPDATE,
                affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"))],
                source_quote="new",
            )
        ]
    )
    planned = PlannedWindow(
        index=0,
        window=window,
        base_doc=base_doc,
        planned_paths={
            ("doc-1", "unit-1"): PlannedPath(
                path_index=0,
                source_unit=source_unit,
                target_context={},
                clean_plan=clean_plan,
            )
        },
    )

    runner = _FakeRunner()
    outcome = asyncio.run(
        apply_application_window_canonical_tx(
            planned_window=planned,
            output_dir=tmp_path,
            trace_file_path=tmp_path / "trace.jsonl",
            show_progress=False,
            materializer=CanonicalLLMMaterializer(runner=runner),
        )
    )

    assert outcome.applied_path_count == 1
    assert outcome.failed_path_count == 0
    assert outcome.trace.predicted_diff == {"Paragraph:1": "modified_directly"}
    assert outcome.trace.actual_diff == {}
    assert outcome.trace.application_metrics == {}
    assert outcome.trace.overlapping_keys == []
    assert outcome.trace.predicted_diff_path is not None
    predicted_diff_path = Path(outcome.trace.predicted_diff_path)
    assert predicted_diff_path.exists()
    predicted_artifact = PreparedConsolidatedDiff.model_validate_json(
        predicted_diff_path.read_text(encoding="utf-8")
    )
    assert predicted_artifact.from_date == "2020-01-01"
    assert predicted_artifact.to_date == "2020-01-02"
    assert predicted_artifact.changed_target_keys == ["Paragraph:1"]
    path_trace = outcome.trace.path_traces[0]
    assert path_trace.predicted_diff_path is not None
    path_diff_path = Path(path_trace.predicted_diff_path)
    assert path_diff_path.exists()
    path_artifact = PreparedConsolidatedDiff.model_validate_json(path_diff_path.read_text(encoding="utf-8"))
    assert path_artifact.from_date == "2020-01-01"
    assert path_artifact.to_date == "2020-01-02"
    assert path_artifact.changed_target_keys == ["Paragraph:1"]
    assert path_trace.path_local_diff == {"Paragraph:1": "modified_directly"}
    assert path_trace.path_local_diff_counts == {"modified_directly": 1}
    trace_events = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    materialization = trace_events[-1]["materializations"][0]
    assert materialization["source_identity"] == {
        "op_id": "op-1",
        "document_id": "doc-1",
        "unit_id": "unit-1",
        "source_order": 1,
        "source_op_indices": [1],
    }
    assert materialization["debug"]["batch"]["component_source_identities"] == [
        {
            "op_id": "op-1",
            "document_id": "doc-1",
            "unit_id": "unit-1",
            "source_order": 1,
            "source_op_indices": [1],
        }
    ]
    assert materialization["debug"]["response"]["action_count"] == 1
    assert materialization["debug"]["prompt"]["context_xml"]
    assert runner.request_ids == [
        "canonical:group-1:batch-1:op-1:materialize:1",
        "canonical:group-1:batch-1:op-1:reflect:1",
    ]


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code"),
    [
        (
            LLMStructuredResponseError("invalid structured response"),
            "exception_rolled_back",
            "canonical_materialization_invalid_model_output",
        ),
        (
            LLMStructuredResponseError(
                "structured response reached its effective one-shot output-token cap"
            ),
            "needs_review",
            "canonical_materialization_output_cap",
        ),
        (TimeoutError("provider timeout"), None, None),
    ],
    ids=["structured-model-output", "output-cap", "operational-timeout"],
)
def test_canonical_tx_runner_catches_only_structured_model_failure(
    tmp_path: Path,
    error: Exception,
    expected_status: str | None,
    expected_code: str | None,
) -> None:
    diff_path = _write_canonical_actual_window(
        tmp_path,
        before_paragraphs=["old"],
        after_paragraphs=["new"],
    )
    source_unit = ApplicationSourceUnit(
        document_id="doc-1",
        unit_id="unit-1",
        rendered_graph_text="replace old with new",
        expected_target_keys=["Paragraph:1"],
    )
    planned = PlannedWindow(
        index=0,
        window=ApplicationWindow(
            law="bgb",
            from_date="2020-01-01",
            to_date="2020-01-02",
            diff_path=str(diff_path),
            source_units=[source_unit],
        ),
        base_doc=ConsolidatedLawStructure(
            law="bgb",
            date="2020-01-01",
            elements=[
                LawElement(
                    type=LawStructureType.PARAGRAPH,
                    identifier="1",
                    xpath="/dokumente/norm[1]",
                    text="old",
                    own_text="old",
                )
            ],
        ),
        planned_paths={
            ("doc-1", "unit-1"): PlannedPath(
                path_index=0,
                source_unit=source_unit,
                target_context={},
                clean_plan=CleanStep1Plan(
                    ops=[
                        CleanStep1Op(
                            op_id="op-1",
                            action=NormalizationAction.UPDATE,
                            affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"))],
                            source_quote="new",
                        )
                    ]
                ),
            )
        },
    )

    call = apply_application_window_canonical_tx(
        planned_window=planned,
        output_dir=tmp_path,
        trace_file_path=tmp_path / "trace.jsonl",
        show_progress=False,
        materializer=_RaisingMaterializer(error),
    )
    if expected_status is None:
        with pytest.raises(TimeoutError, match="provider timeout"):
            asyncio.run(call)
        return

    outcome = asyncio.run(call)

    assert outcome.applied_path_count == 0
    assert outcome.exception_path_count == int(expected_status == "exception_rolled_back")
    path_trace = outcome.trace.path_traces[0]
    assert path_trace.status == expected_status
    assert path_trace.status_reason == expected_code
    assert outcome.trace.predicted_diff == {}
    trace_event = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    materialization = trace_event["materializations"][0]
    assert materialization["result_status"] == expected_status
    assert materialization["errors"][0]["code"] == expected_code


def test_canonical_tx_runner_requires_materializer_for_real_apply(tmp_path: Path) -> None:
    planned = PlannedWindow(
        index=0,
        window=ApplicationWindow(
            law="bgb",
            from_date="2020-01-01",
            to_date="2020-01-02",
            diff_path=str(tmp_path / "missing.diff.json"),
            source_units=[],
        ),
        base_doc=ConsolidatedLawStructure(law="bgb", date="2020-01-01", elements=[]),
        planned_paths={},
    )

    with pytest.raises(ValueError, match="canonical_tx requires a canonical materializer"):
        asyncio.run(
            apply_application_window_canonical_tx(
                planned_window=planned,
                output_dir=tmp_path,
                trace_file_path=tmp_path / "trace.jsonl",
                show_progress=False,
                materializer=None,
            )
        )
