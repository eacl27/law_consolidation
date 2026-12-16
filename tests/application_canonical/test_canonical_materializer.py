from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from mv_law.application.canonical.materializer import (
    CanonicalLLMMaterializer,
    CanonicalMaterializationReflectReview,
    _canonical_reroute_decision,
)
from mv_law.application.canonical.materializer import _ordered_insert_target_keys
from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode, child_part, text_part
from mv_law.application.canonical.payload import (
    CanonicalMaterializationResponse,
    CanonicalPayloadAction,
    CanonicalPayloadNode,
)
from mv_law.application.canonical.tasks import CanonicalLLMTaskKind, derive_canonical_llm_task
from mv_law.application.contracts import (
    CleanStep1Op,
    InsertAnchor,
    NormalizationAction,
    OperationScope,
    VisibleTargetPath,
    VisibleTargetSegment,
    VisibleTargetSegmentType,
)


class _FakeRunner:
    def __init__(
        self,
        response: CanonicalMaterializationResponse | list[CanonicalMaterializationResponse],
        *,
        reflect_reviews: list[CanonicalMaterializationReflectReview] | None = None,
    ) -> None:
        self.responses = response if isinstance(response, list) else [response]
        self.reflect_reviews = reflect_reviews or [CanonicalMaterializationReflectReview(passed=True)]
        self.messages: list[dict[str, str]] | None = None
        self.all_messages: list[list[dict[str, str]]] = []
        self.roles: list[str] = []
        self.request_ids: list[str] = []

    async def run_structured_messages(
        self,
        *,
        role: str,
        extractor_name: str,
        step_name: str,
        prompt_name: str,
        prompt_version: str,
        messages: list[dict[str, str]],
        output_type: type[BaseModel],
        logical_request_id: str,
    ) -> BaseModel:
        _ = role, extractor_name, step_name, prompt_name, prompt_version
        self.roles.append(role)
        self.request_ids.append(logical_request_id)
        if step_name == "canonical_apply_rewrite":
            self.messages = messages
        self.all_messages.append(messages)
        if output_type is CanonicalMaterializationReflectReview:
            return self.reflect_reviews.pop(0)
        return self.responses.pop(0)


def _path(*segments: tuple[VisibleTargetSegmentType, str]) -> VisibleTargetPath:
    return VisibleTargetPath(
        segments=[
            VisibleTargetSegment(type=segment_type, identifier=identifier)
            for segment_type, identifier in segments
        ]
    )


def _document() -> CanonicalLawDocument:
    return CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:1/Absatz:1",
                        text="old",
                        own_text="old",
                        content=[text_part("old")],
                    )
                ],
                content=[child_part("Paragraph:1/Absatz:1")],
            )
        ],
    )


def test_materializer_rejects_ambiguous_flattened_target_before_wrong_root_call() -> None:
    def chapter(identifier: str, text: str) -> CanonicalNode:
        paragraph_key = f"Chapter:{identifier}/Paragraph:52"
        absatz_key = f"{paragraph_key}/Absatz:11"
        return CanonicalNode(
            node_type="Chapter",
            identifier=identifier,
            key=f"Chapter:{identifier}",
            children=[
                CanonicalNode(
                    node_type="Paragraph",
                    identifier="52",
                    key=paragraph_key,
                    children=[
                        CanonicalNode(
                            node_type="Absatz",
                            identifier="11",
                            key=absatz_key,
                            content=[text_part(text)],
                        )
                    ],
                    content=[child_part(absatz_key)],
                )
            ],
            content=[child_part(paragraph_key)],
        )

    document = CanonicalLawDocument(
        law="estg",
        nodes=[chapter("090", "first"), chapter("091", "second")],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<section id="090"/>',
            reason="unsafe broad root",
        )
    )
    op = CleanStep1Op(
        op_id="op-ambiguous",
        action=NormalizationAction.UPDATE,
        scope=OperationScope.CONTENT,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "52"),
                (VisibleTargetSegmentType.ABSATZ, "11"),
            )
        ],
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "52"),
                (VisibleTargetSegmentType.ABSATZ, "11"),
            )
        ],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 11 wird geändert.",
            preferred_target_keys=["Chapter:090/Paragraph:52"],
            rewrite_root_key_override="Chapter:090",
        )
    )

    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == "canonical_target_ambiguous"
    assert runner.request_ids == []
    assert document.find("Chapter:090/Paragraph:52/Absatz:11").direct_text() == "first"
    assert document.find("Chapter:091/Paragraph:52/Absatz:11").direct_text() == "second"


def test_materializer_applies_valid_payload_by_visible_ref() -> None:
    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            actions=[CanonicalPayloadAction(action="update", target_ref="r2", text="new")],
            reason="passt",
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert outcome.changed_keys == ["Paragraph:1/Absatz:1"]
    assert document.find("Paragraph:1/Absatz:1").own_text == "new"
    assert outcome.debug["atomic_shadow"] == {
        "committed": True,
        "partial_apply_allowed": False,
    }
    assert runner.messages is not None
    assert "Kanonische XML-Struktur" in runner.messages[0]["content"]
    assert "Aufgabe:" in runner.messages[1]["content"]
    assert "Vorhandenen Knoten ändern" in runner.messages[1]["content"]
    assert 'mit `<absatz id="1">` beginnt und mit `</absatz>` endet' in runner.messages[1]["content"]
    assert "Rewrite-Wurzel" not in runner.messages[1]["content"]
    assert 'ref="' not in runner.messages[1]["content"]
    assert runner.request_ids == [
        "canonical:op-1:materialize:1",
        "canonical:op-1:reflect:1",
    ]


def test_materializer_scopes_request_ids_for_canonical_batches() -> None:
    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            actions=[
                CanonicalPayloadAction(
                    action="update",
                    target_ref="r2",
                    text="new",
                )
            ],
            reason="passt",
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "1"),
            )
        ],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(
            runner=runner,
            request_namespace="contract:window",
        ).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
            request_scope="group-2:batch-1",
        )
    )

    assert outcome.result.status == "applied_verified"
    assert runner.request_ids == [
        "contract:window:group-2:batch-1:op-1:materialize:1",
        "contract:window:group-2:batch-1:op-1:reflect:1",
    ]


def test_materializer_prefers_xml_rewrite_payload() -> None:
    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<absatz id="1"><text>new from xml</text></absatz>',
            actions=[CanonicalPayloadAction(action="update", target_ref="r2", text="ignored")],
            reason="rewrite",
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert document.find("Paragraph:1/Absatz:1").own_text == "new from xml"
    assert outcome.debug["response"]["used_rewrite"] is True
    assert outcome.debug["response"]["rewrite_root_ref"] is None
    assert outcome.debug["response"]["rewrite_root_key"] == "Paragraph:1/Absatz:1"
    assert outcome.debug["response"]["xml_root"] == {"tag": "absatz", "id": "1", "occurrence": None}


def test_materializer_debugs_repaired_xml_rewrite_root() -> None:
    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<norm id="1"><absatz id="1"><text>new</text></absatz></norm>',
            reason="wrong root",
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert outcome.debug["response"]["rewrite_root_ref"] is None
    assert outcome.debug["response"]["rewrite_root_key"] == "Paragraph:1/Absatz:1"
    assert outcome.debug["response"]["xml_root"] == {"tag": "norm", "id": "1", "occurrence": None}
    assert outcome.debug["repairs"] == [
        {
            "code": "rewrite_root_unwrapped_by_identifier",
            "from_tag": "norm",
            "to_tag": "absatz",
            "ref": "__rewrite_root__",
        }
    ]


def test_materializer_needs_review_does_not_mutate_document() -> None:
    document = _document()
    op = CleanStep1Op(op_id="op-1", action=NormalizationAction.UPDATE)
    runner = _FakeRunner(CanonicalMaterializationResponse(decision="needs_review", reason="unklar"))

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="unklar",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "needs_review"
    assert document.find("Paragraph:1/Absatz:1").own_text == "old"


def test_materializer_rejects_invalid_payload_ref() -> None:
    document = _document()
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "2"))],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            actions=[
                CanonicalPayloadAction(
                    action="insert",
                    parent_ref="missing",
                    node=CanonicalPayloadNode(type="absatz", id="2", text="new"),
                )
            ],
        )
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 2 wird angefügt.",
        )
    )

    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == "unknown_ref"
    assert document.find("Paragraph:1/Absatz:2") is None


def test_materializer_inserts_missing_whole_norm_from_xml_rewrite() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="040010020",
                key="Chapter:040010020",
                content=[child_part("Chapter:040010020/Paragraph:139")],
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="139",
                        key="Chapter:040010020/Paragraph:139",
                        content=[text_part("old")],
                    )
                ],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<norm id="138e" title="Kennzeichen"><absatz id="1"><text>new</text></absatz></norm>',
            reason="insert norm",
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "138e"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="§ 138e wird eingefügt.",
            preferred_target_keys=["Chapter:040010020/Paragraph:138e/Absatz:1"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert document.find("Chapter:040010020/Paragraph:138e").title == "Kennzeichen"
    assert document.find("Chapter:040010020/Paragraph:138e/Absatz:1").own_text == "new"
    assert "Neues Kind-Element erstellen" in runner.messages[1]["content"]
    assert "neu einzufügende Kind-Element" in runner.messages[1]["content"]
    assert "Änderungseinheit (vollständiger maßgeblicher Quelltext):" in runner.messages[1]["content"]
    assert 'mit `<norm id="138e">` beginnt und mit `</norm>` endet' in runner.messages[1]["content"]


def _nested_chapter_document() -> CanonicalLawDocument:
    return CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="020",
                key="Chapter:020",
                content=[child_part("Chapter:020/Chapter:020080")],
                children=[
                    CanonicalNode(
                        node_type="Chapter",
                        identifier="020080",
                        key="Chapter:020/Chapter:020080",
                        content=[
                            child_part("Chapter:020/Chapter:020080/Paragraph:445b"),
                            child_part("Chapter:020/Chapter:020080/Paragraph:446"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Paragraph",
                                identifier="445b",
                                key="Chapter:020/Chapter:020080/Paragraph:445b",
                                content=[text_part("old 445b")],
                            ),
                            CanonicalNode(
                                node_type="Paragraph",
                                identifier="446",
                                key="Chapter:020/Chapter:020080/Paragraph:446",
                                content=[text_part("old 446")],
                            ),
                        ],
                    )
                ],
            )
        ],
    )


def test_materializer_places_a_new_norm_beside_its_anchor_when_no_preferred_key_names_it() -> None:
    # Defect found in the main run of 13 Nov 2026 ("Nach § 445b wird folgender § 445c eingefügt."): no preferred key
    # names the new §, so the insertion target stayed unqualified; the request then asked both for the new child only
    # and for the whole parent chapter, and the answer that followed the task (the new norm) was refused.
    document = _nested_chapter_document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<norm id="445c" title="Rückgriff"><text>new 445c</text></norm>',
            reason="insert norm",
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "445c"))],
        insert_anchor=InsertAnchor(relation="after", target=_path((VisibleTargetSegmentType.PARAGRAPH, "445b"))),
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Nach § 445b wird folgender § 445c eingefügt.",
            preferred_target_keys=["Chapter:020/Chapter:020080/Paragraph:445b"],
        )
    )

    content = runner.messages[1]["content"]
    assert "Neues Kind-Element erstellen" in content
    assert 'mit `<norm id="445c">` beginnt und mit `</norm>` endet' in content
    assert "<section" not in content.split("Aufgabe:", 1)[1]
    assert outcome.result.status == "applied_verified"
    chapter = document.find("Chapter:020/Chapter:020080")
    assert [child.identifier for child in chapter.children] == ["445b", "445c", "446"]
    assert document.find("Chapter:020/Chapter:020080/Paragraph:445c").title == "Rückgriff"


def test_materializer_places_a_new_last_norm_after_its_anchor_without_preferred_keys() -> None:
    document = _nested_chapter_document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<norm id="447" title="Neu"><text>new 447</text></norm>',
            reason="insert norm",
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "447"))],
        insert_anchor=InsertAnchor(relation="after", target=_path((VisibleTargetSegmentType.PARAGRAPH, "446"))),
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Nach § 446 wird folgender § 447 angefügt.",
            preferred_target_keys=[],
        )
    )

    assert 'mit `<norm id="447">` beginnt und mit `</norm>` endet' in runner.messages[1]["content"]
    assert outcome.result.status == "applied_verified"
    chapter = document.find("Chapter:020/Chapter:020080")
    assert [child.identifier for child in chapter.children] == ["445b", "446", "447"]


def test_materializer_create_child_keeps_explicit_result_when_preferred_key_points_to_sibling_descendant() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="020",
                key="Chapter:020",
                content=[child_part("Chapter:020/Paragraph:60b")],
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="60b",
                        key="Chapter:020/Paragraph:60b",
                        content=[
                            child_part("Chapter:020/Paragraph:60b/Absatz:2"),
                            child_part("Chapter:020/Paragraph:60b/Absatz:4"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Absatz",
                                identifier="2",
                                key="Chapter:020/Paragraph:60b/Absatz:2",
                                content=[child_part("Chapter:020/Paragraph:60b/Absatz:2/Nummer:9")],
                                children=[
                                    CanonicalNode(
                                        node_type="Nummer",
                                        identifier="9",
                                        key="Chapter:020/Paragraph:60b/Absatz:2/Nummer:9",
                                        content=[text_part("old")],
                                    )
                                ],
                            ),
                            CanonicalNode(
                                node_type="Absatz",
                                identifier="4",
                                key="Chapter:020/Paragraph:60b/Absatz:4",
                                content=[text_part("old")],
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<absatz id="5"><text>new</text></absatz>',
            reason="insert Absatz 5",
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        source_quote="Folgender Absatz 5 wird angefügt:",
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "60b"), (VisibleTargetSegmentType.ABSATZ, "5"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Folgender Absatz 5 wird angefügt:",
            preferred_target_keys=[
                "Chapter:020/Paragraph:60b",
                "Chapter:020/Paragraph:60b/Absatz:2/Nummer:10",
            ],
            transaction_kind=None,
        )
    )

    assert outcome.result.status == "applied_verified"
    assert document.find("Chapter:020/Paragraph:60b/Absatz:5").own_text == "new"
    assert document.find("Chapter:020/Paragraph:60b/Absatz:2/Nummer:10") is None
    assert 'mit `<absatz id="5">` beginnt und mit `</absatz>` endet' in runner.messages[1]["content"]
    assert "Folgender Absatz 5 wird angefügt:" in runner.messages[1]["content"]
    assert "Änderungswortlaut: Folgender Absatz 5 wird angefügt:" not in runner.messages[1]["content"]


def test_materializer_qualifies_unresolved_child_from_selected_rewrite_root() -> None:
    paragraph_key = "Chapter:020/Chapter:020020/Paragraph:3"
    document = CanonicalLawDocument(
        law="estg",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="020",
                key="Chapter:020",
                content=[child_part("Chapter:020/Chapter:020020")],
                children=[
                    CanonicalNode(
                        node_type="Chapter",
                        identifier="020020",
                        key="Chapter:020/Chapter:020020",
                        content=[child_part(paragraph_key)],
                        children=[
                            CanonicalNode(
                                node_type="Paragraph",
                                identifier="3",
                                key=paragraph_key,
                                content=[
                                    child_part(f"{paragraph_key}/Nummer:14"),
                                    child_part(f"{paragraph_key}/Nummer:15"),
                                ],
                                children=[
                                    CanonicalNode(
                                        node_type="Nummer",
                                        identifier="14",
                                        key=f"{paragraph_key}/Nummer:14",
                                        content=[text_part("fourteen")],
                                        own_text="fourteen",
                                    ),
                                    CanonicalNode(
                                        node_type="Nummer",
                                        identifier="15",
                                        key=f"{paragraph_key}/Nummer:15",
                                        content=[text_part("fifteen")],
                                        own_text="fifteen",
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<num id="14a"><text>fourteen a</text></num>',
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        source_quote="Nach Nummer 14 wird folgende Nummer 14a eingefügt:",
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "3"),
                (VisibleTargetSegmentType.NUMMER, "14a"),
            )
        ],
        insert_anchor=InsertAnchor(
            relation="after",
            target=_path(
                (VisibleTargetSegmentType.PARAGRAPH, "3"),
                (VisibleTargetSegmentType.NUMMER, "14"),
            ),
        ),
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text=op.source_quote or "",
            preferred_target_keys=[],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert document.find(f"{paragraph_key}/Nummer:14a").own_text == "fourteen a"
    paragraph = document.find(paragraph_key)
    assert paragraph is not None
    assert [child.identifier for child in paragraph.children] == ["14", "14a", "15"]
    assert outcome.changed_keys == [f"{paragraph_key}/Nummer:14a"]
    assert runner.messages is not None
    assert 'mit `<num id="14a">` beginnt und mit `</num>` endet' in runner.messages[1]["content"]


def test_materializer_retries_after_deterministic_validation_failure_without_mutating_first() -> None:
    document = _document()
    runner = _FakeRunner(
        [
            CanonicalMaterializationResponse(
                decision="apply",
                xml='<absatz id="1"><buchstabe id="a"><num id="aa"><text>wrong</text></num></buchstabe></absatz>',
            ),
            CanonicalMaterializationResponse(
                decision="apply",
                xml='<absatz id="1"><text>fixed</text></absatz>',
            ),
        ]
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert document.find("Paragraph:1/Absatz:1").own_text == "fixed"
    assert outcome.debug["attempts"][0]["validation_issues"][0]["code"] == "alphabetic_num_identifier"
    assert outcome.debug["accepted_attempt_index"] == 2
    assert "Korrekturfeedback" in runner.all_messages[1][-1]["content"]


def test_materializer_retries_after_reflect_failure() -> None:
    document = _document()
    runner = _FakeRunner(
        [
            CanonicalMaterializationResponse(
                decision="apply",
                xml='<absatz id="1"><text>technically valid but wrong</text></absatz>',
            ),
            CanonicalMaterializationResponse(
                decision="apply",
                xml='<absatz id="1"><text>corrected</text></absatz>',
            ),
        ],
        reflect_reviews=[
            CanonicalMaterializationReflectReview(
                passed=False,
                issues=[{"code": "wrong_text", "message": "Die Änderung wurde fachlich falsch umgesetzt."}],
            ),
            CanonicalMaterializationReflectReview(passed=True),
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert document.find("Paragraph:1/Absatz:1").own_text == "corrected"
    assert outcome.debug["attempts"][0]["reflect_review"]["issues"][0]["code"] == "wrong_text"
    assert outcome.debug["accepted_attempt_index"] == 2


def test_reflect_issue_defaults_to_candidate_wrong_and_rejects_reroute_field() -> None:
    review = CanonicalMaterializationReflectReview.model_validate(
        {
            "passed": False,
            "issues": [{"code": "wrong_text", "message": "Falscher Wortlaut."}],
            "explanation": "fail",
        }
    )

    assert review.issues[0].kind == "candidate_wrong"
    assert review.issues[0].evidence is None

    with pytest.raises(ValidationError):
        CanonicalMaterializationReflectReview.model_validate(
            {
                "passed": False,
                "issues": [
                    {
                        "code": "too_narrow",
                        "message": "Zu eng.",
                        "kind": "task_contract_too_narrow",
                        "reroute_task": "replace_node",
                    }
                ],
            }
        )


def test_reroute_policy_retries_candidate_wrong() -> None:
    task = _task_for_policy(CanonicalLLMTaskKind.UPDATE_TEXT)
    review = CanonicalMaterializationReflectReview(
        passed=False,
        issues=[{"code": "wrong_text", "message": "Falscher Satz.", "kind": "candidate_wrong"}],
    )

    decision = _canonical_reroute_decision(
        review=review,
        current_task=task,
        op=CleanStep1Op(op_id="op-1", action=NormalizationAction.UPDATE),
        reroute_used=False,
    )

    assert decision.action == "retry_same_task"
    assert decision.rerouted_task_kind is None


def test_reroute_policy_allows_title_body_update_to_replace_node_once() -> None:
    task = _task_for_policy(CanonicalLLMTaskKind.UPDATE_TEXT)
    review = CanonicalMaterializationReflectReview(
        passed=False,
        issues=[
            {
                "code": "title_and_text",
                "message": "Titel und Normtext müssen geändert werden.",
                "kind": "task_contract_too_narrow",
                "evidence": "title and body text are both affected",
            }
        ],
    )

    decision = _canonical_reroute_decision(
        review=review,
        current_task=task,
        op=CleanStep1Op(op_id="op-1", action=NormalizationAction.UPDATE),
        reroute_used=False,
    )
    second = _canonical_reroute_decision(
        review=review,
        current_task=task,
        op=CleanStep1Op(op_id="op-1", action=NormalizationAction.UPDATE),
        reroute_used=True,
    )

    assert decision.action == "reroute_task"
    assert decision.rerouted_task_kind == "replace_node"
    assert second.action == "retry_same_task"


def test_reroute_policy_rejects_omitted_children_and_unsafe_broader_action() -> None:
    task = _task_for_policy(CanonicalLLMTaskKind.UPDATE_TEXT)
    omitted = CanonicalMaterializationReflectReview(
        passed=False,
        issues=[
            {
                "code": "unintended_descendant_deletion",
                "message": "Buchstaben fehlen.",
                "kind": "candidate_wrong",
            }
        ],
    )
    unsafe = CanonicalMaterializationReflectReview(
        passed=False,
        issues=[
            {
                "code": "needs_replace_subtree",
                "message": "Breitere Aufgabe wäre nötig.",
                "kind": "unsafe_broader_action_requested",
            }
        ],
    )

    assert _canonical_reroute_decision(
        review=omitted,
        current_task=task,
        op=CleanStep1Op(op_id="op-1", action=NormalizationAction.UPDATE),
        reroute_used=False,
    ).action == "retry_same_task"
    unsafe_decision = _canonical_reroute_decision(
        review=unsafe,
        current_task=task,
        op=CleanStep1Op(op_id="op-1", action=NormalizationAction.UPDATE),
        reroute_used=False,
    )
    assert unsafe_decision.action == "retry_same_task"
    assert unsafe_decision.rerouted_task_kind != "replace_subtree"


def test_materializer_reroutes_task_too_narrow_once_and_records_debug() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="364",
                key="Paragraph:364",
                title="Mitteilung der Besteuerungsunterlagen",
                text="old",
                own_text="old",
                content=[text_part("old")],
            )
        ],
    )
    runner = _FakeRunner(
        [
            CanonicalMaterializationResponse(
                decision="apply",
                xml='<norm id="364" title="Mitteilung der Besteuerungsunterlagen"><text>new</text></norm>',
            ),
            CanonicalMaterializationResponse(
                decision="apply",
                xml='<norm id="364" title="Offenlegung der Besteuerungsunterlagen"><text>new</text></norm>',
            ),
        ],
        reflect_reviews=[
            CanonicalMaterializationReflectReview(
                passed=False,
                issues=[
                    {
                        "code": "title_and_text",
                        "message": "Titel und Normtext müssen geändert werden.",
                        "kind": "task_contract_too_narrow",
                        "evidence": "title and body text are both affected",
                    }
                ],
            ),
            CanonicalMaterializationReflectReview(passed=True),
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        scope=OperationScope.CONTENT,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "364"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=1).materialize(
            document=document,
            op=op,
            amendment_text="Überschrift und Text werden geändert.",
            preferred_target_keys=["Paragraph:364"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert document.find("Paragraph:364").title == "Offenlegung der Besteuerungsunterlagen"
    assert document.find("Paragraph:364").own_text == "new"
    assert outcome.debug["reroute_decisions"][0]["action"] == "reroute_task"
    assert outcome.debug["reroute_decisions"][0]["rerouted_task_kind"] == "replace_node"
    assert outcome.debug["attempts"][1]["llm_task"]["kind"] == "replace_node"


def test_materializer_exhausted_reflect_budget_applies_with_warning() -> None:
    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<absatz id="1"><text>new but reflector dislikes it</text></absatz>',
        ),
        reflect_reviews=[
            CanonicalMaterializationReflectReview(
                passed=False,
                issues=[{"code": "uncertain", "message": "Nicht sicher."}],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "applied_with_reflect_warnings"
    assert document.find("Paragraph:1/Absatz:1").own_text == "new but reflector dislikes it"
    assert outcome.debug["reflect_exhausted_warning"] is True
    assert outcome.debug["reflect_review"]["issues"][0]["code"] == "uncertain"


def test_satz_context_lift_allows_descendant_changes_when_reflect_passes() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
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
                                content=[text_part("old")],
                                own_text="old",
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="2",
                                key="Paragraph:93/Absatz:8/Nummer:2",
                                content=[text_part("remove with sentence")],
                                own_text="remove with sentence",
                            ),
                        ],
                    )
                ],
                content=[child_part("Paragraph:93/Absatz:8")],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<absatz id="8"><num id="1"><text>changed</text></num></absatz>',
        )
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

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="§ 93 Absatz 8 Satz 2 wird geändert.",
            preferred_target_keys=["Paragraph:93/Absatz:8"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert document.find("Paragraph:93/Absatz:8/Nummer:1").own_text == "changed"
    assert document.find("Paragraph:93/Absatz:8/Nummer:2").own_text == "remove with sentence"
    assert outcome.debug["rewrite_safety_policy"] == {
        "preserve_descendants": True,
        "allow_descendant_changes": True,
        "require_reflect_pass": True,
        "reason": "satz_context_lift",
    }
    assert outcome.debug["repairs"][0]["code"] == "preserved_existing_descendant"
    assert runner.all_messages[0][1]["role"] == "user"
    assert runner.roles == ["step", "reflect"]
    assert "Sicherheitshinweis:" in runner.all_messages[0][1]["content"]
    assert "Zusätzliche Sicherheitsprüfung:" in runner.all_messages[1][1]["content"]
    assert "Satzangabe" in runner.all_messages[1][1]["content"]
    assert outcome.debug["prompt"]["safety_instruction"] is not None


def test_satz_context_lift_policy_also_applies_when_rewrite_root_is_ancestor() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[child_part("Paragraph:1/Absatz:1")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:1/Absatz:1",
                        content=[
                            child_part("Paragraph:1/Absatz:1/Nummer:1"),
                            child_part("Paragraph:1/Absatz:1/Nummer:2"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1",
                                key="Paragraph:1/Absatz:1/Nummer:1",
                                content=[text_part("old one")],
                                own_text="old one",
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="2",
                                key="Paragraph:1/Absatz:1/Nummer:2",
                                content=[text_part("old two")],
                                own_text="old two",
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml=(
                '<norm id="1"><absatz id="1">'
                '<num id="1"><text>changed one</text></num>'
                '<num id="2"><text>old two</text></num>'
                '<num id="3"><text>new sentence fragment</text></num>'
                "</absatz></norm>"
            ),
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        scope=OperationScope.CONTENT,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "1"),
                (VisibleTargetSegmentType.ABSATZ, "1"),
                (VisibleTargetSegmentType.SATZ, "1"),
            )
        ],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=op,
            amendment_text="§ 1 Absatz 1 Satz 1 wird geändert.",
            preferred_target_keys=["Paragraph:1"],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert outcome.debug["rewrite_safety_policy"]["reason"] == "satz_context_lift"
    assert outcome.debug["rewrite_safety_policy"]["allow_descendant_changes"] is True
    assert document.find("Paragraph:1/Absatz:1/Nummer:1").own_text == "changed one"
    assert document.find("Paragraph:1/Absatz:1/Nummer:3").own_text == "new sentence fragment"


def test_satz_context_lift_exhausted_reflect_accepts_with_probably_wrong_warning() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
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
                                content=[text_part("old")],
                                own_text="old",
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="2",
                                key="Paragraph:93/Absatz:8/Nummer:2",
                                content=[text_part("keep")],
                                own_text="keep",
                            ),
                        ],
                    )
                ],
                content=[child_part("Paragraph:93/Absatz:8")],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<absatz id="8"><num id="1"><text>changed</text></num></absatz>',
        ),
        reflect_reviews=[
            CanonicalMaterializationReflectReview(
                passed=False,
                issues=[{"code": "wrong_sentence_region", "message": "Nicht betroffener Listenteil fehlt."}],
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

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=op,
            amendment_text="§ 93 Absatz 8 Satz 2 wird geändert.",
            preferred_target_keys=["Paragraph:93/Absatz:8"],
        )
    )

    assert outcome.result.status == "applied_with_reflect_warnings"
    assert outcome.result.errors[0]["code"] == "canonical_reflect_required_exhausted_probably_wrong"
    assert document.find("Paragraph:93/Absatz:8/Nummer:1").own_text == "changed"
    assert document.find("Paragraph:93/Absatz:8/Nummer:2").own_text == "keep"
    assert outcome.debug["reflect_required_exhausted"] is True
    assert outcome.debug["accepted_probably_wrong"] is True


def test_materializer_exhausted_deterministic_retry_budget_leaves_document_unchanged() -> None:
    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<absatz id="1"><buchstabe id="a"><num id="aa"><text>wrong</text></num></buchstabe></absatz>',
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=op,
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == "alphabetic_num_identifier"
    assert document.find("Paragraph:1/Absatz:1").own_text == "old"


def _update_of_absatz_1() -> CleanStep1Op:
    return CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )


def test_a_rewrite_outside_the_given_targets_is_fed_back_and_can_be_corrected() -> None:
    from mv_law.application.canonical.materializer import GIVEN_TARGETS_CODE

    document = _document()
    runner = _FakeRunner(
        [
            CanonicalMaterializationResponse(
                decision="apply",
                actions=[CanonicalPayloadAction(action="update", target_ref="r2", text="first")],
            ),
            CanonicalMaterializationResponse(
                decision="apply",
                actions=[CanonicalPayloadAction(action="update", target_ref="r2", text="second")],
            ),
        ]
    )
    seen: list[tuple[str, str]] = []

    def outside(before: CanonicalLawDocument, after: CanonicalLawDocument) -> list[str]:
        # The check sees the statute before the rewrite and the trial copy with it.
        seen.append((before.find("Paragraph:1/Absatz:1").own_text, after.find("Paragraph:1/Absatz:1").own_text))
        return ["Paragraph:2"] if len(seen) == 1 else []

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=_update_of_absatz_1(),
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
            outside_given_targets=outside,
        )
    )

    assert seen == [("old", "first"), ("old", "second")]
    assert outcome.result.status == "applied_verified"
    assert document.find("Paragraph:1/Absatz:1").own_text == "second"
    assert outcome.debug["attempts"][0]["validation_issues"][0]["code"] == GIVEN_TARGETS_CODE
    assert outcome.debug["accepted_attempt_index"] == 2
    feedback = runner.all_messages[1][-1]["content"]
    assert "Korrekturfeedback" in feedback and GIVEN_TARGETS_CODE in feedback and "Paragraph:2" in feedback


def test_a_rewrite_that_stays_outside_the_given_targets_is_not_applied() -> None:
    from mv_law.application.canonical.materializer import GIVEN_TARGETS_CODE

    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            actions=[CanonicalPayloadAction(action="update", target_ref="r2", text="new")],
        )
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=_update_of_absatz_1(),
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
            outside_given_targets=lambda before, after: ["Paragraph:2", "Paragraph:3"],
        )
    )

    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == GIVEN_TARGETS_CODE
    assert "Paragraph:2, Paragraph:3" in outcome.result.errors[0]["message"]
    assert document.find("Paragraph:1/Absatz:1").own_text == "old"


def test_a_rewrite_inside_the_given_targets_is_applied_as_before() -> None:
    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            actions=[CanonicalPayloadAction(action="update", target_ref="r2", text="new")],
        )
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner).materialize(
            document=document,
            op=_update_of_absatz_1(),
            amendment_text="Absatz 1 wird neu gefasst.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
            outside_given_targets=lambda before, after: [],
        )
    )

    assert outcome.result.status == "applied_verified"
    assert outcome.debug["accepted_attempt_index"] == 1
    assert document.find("Paragraph:1/Absatz:1").own_text == "new"
    assert runner.request_ids == ["canonical:op-1:materialize:1", "canonical:op-1:reflect:1"]


def test_update_text_rejects_title_change() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="364",
                key="Paragraph:364",
                title="Mitteilung der Besteuerungsunterlagen",
                text="old",
                own_text="old",
                content=[text_part("old")],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<norm id="364" title="Offenlegung der Besteuerungsunterlagen"><text>new</text></norm>',
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        scope=OperationScope.CONTENT,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "364"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=op,
            amendment_text="In § 364 wird im Text ein Wort ersetzt.",
            preferred_target_keys=["Paragraph:364"],
        )
    )

    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == "text_update_changed_title"
    assert document.find("Paragraph:364").title == "Mitteilung der Besteuerungsunterlagen"


def test_update_text_rejects_artificial_satz_child() -> None:
    document = _document()
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<absatz id="1"><text>old</text><satz id="1"><text>new sentence</text></satz></absatz>',
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.CONTENT,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "1"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=op,
            amendment_text="Dem Absatz 1 wird folgender Satz angefügt.",
            preferred_target_keys=["Paragraph:1/Absatz:1"],
        )
    )

    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == "invalid_canonical_xml"
    assert outcome.debug["attempts"][0]["llm_task"]["kind"] == "update_text"
    assert document.find("Paragraph:1/Absatz:1/Satz:1") is None


def test_create_child_rejects_invented_absatz_wrapper_without_expected_absatz_target() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="040",
                key="Chapter:040",
                content=[],
                children=[],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<norm id="138i"><absatz id="1"><text>Neuer Normtext.</text></absatz></norm>',
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "138i"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=op,
            amendment_text="§ 138i Mitteilungspflicht wird eingefügt.",
            preferred_target_keys=["Chapter:040/Paragraph:138i"],
        )
    )

    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == "invented_absatz_wrapper"
    assert document.find("Chapter:040/Paragraph:138i") is None


def test_update_title_rejects_text_change() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="364",
                key="Paragraph:364",
                title="Mitteilung der Besteuerungsunterlagen",
                text="old",
                own_text="old",
                content=[text_part("old")],
            )
        ],
    )
    runner = _FakeRunner(
        CanonicalMaterializationResponse(
            decision="apply",
            xml='<norm id="364" title="Offenlegung der Besteuerungsunterlagen"><text>changed</text></norm>',
        )
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.RENAME,
        scope=OperationScope.HEADING,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "364"))],
    )

    outcome = awaitable_result(
        CanonicalLLMMaterializer(runner=runner, max_reflect=0).materialize(
            document=document,
            op=op,
            amendment_text="Die Überschrift wird geändert.",
            preferred_target_keys=["Paragraph:364"],
        )
    )

    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == "title_update_changed_text"
    assert document.find("Paragraph:364").own_text == "old"


def test_ordered_insert_target_keys_prefers_matching_result_target() -> None:
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "138f"))],
    )

    assert _ordered_insert_target_keys(
        op=op,
        preferred_target_keys=[
            "Chapter:040/Paragraph:138e",
            "Chapter:040/Paragraph:138f",
            "Chapter:040/Paragraph:138g",
        ],
    )[:2] == ["Chapter:040/Paragraph:138f", "Paragraph:138f"]


def _task_for_policy(kind: CanonicalLLMTaskKind):
    return derive_canonical_llm_task(
        op=CleanStep1Op(op_id="op-policy", action=NormalizationAction.UPDATE),
        expected_root_opening='<absatz id="1">',
        expected_root_closing="</absatz>",
        task_kind_override=kind,
    )


def awaitable_result(awaitable):
    import asyncio

    return asyncio.run(awaitable)
