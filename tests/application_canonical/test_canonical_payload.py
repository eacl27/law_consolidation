from __future__ import annotations

from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode, child_part, text_part
from mv_law.application.canonical.payload import (
    CanonicalPayloadAction,
    CanonicalPayloadApplier,
    CanonicalPayloadNode,
    CanonicalPayloadValidator,
    CanonicalRewriteSafetyPolicy,
    CanonicalXmlInsertApplier,
    CanonicalXmlRewriteApplier,
)
from mv_law.application.canonical.renderer import CanonicalPromptRenderer


def test_payload_applier_updates_by_ref_without_internal_key_in_payload() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="558c",
                key="Paragraph:558c",
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="5",
                        key="Paragraph:558c/Absatz:5",
                        content=[text_part("old")],
                        text="old",
                        own_text="old",
                    )
                ],
                content=[child_part("Paragraph:558c/Absatz:5")],
            )
        ],
    )
    view = CanonicalPromptRenderer().render_document(document)
    target_ref = view.key_to_ref["Paragraph:558c/Absatz:5"]

    result = CanonicalPayloadApplier(document=document, ref_to_key=view.ref_to_key).apply(
        [CanonicalPayloadAction(action="update", target_ref=target_ref, text="new")]
    )

    assert result.status == "applied"
    assert document.find("Paragraph:558c/Absatz:5").own_text == "new"


def test_payload_validator_rejects_illegal_child_shape() -> None:
    document = CanonicalLawDocument(
        nodes=[CanonicalNode(node_type="Paragraph", identifier="1", key="Paragraph:1")]
    )
    view = CanonicalPromptRenderer().render_document(document)
    action = CanonicalPayloadAction(
        action="insert",
        parent_ref=view.key_to_ref["Paragraph:1"],
        node=CanonicalPayloadNode(type="heading", id="Heading-1", title="Wrong place"),
    )

    validation = CanonicalPayloadValidator(document=document, ref_to_key=view.ref_to_key).validate([action])

    assert not validation.ok
    assert validation.issues[0].code == "illegal_child_type"


def test_payload_applier_inserts_nested_node_under_ref_parent() -> None:
    document = CanonicalLawDocument(
        nodes=[CanonicalNode(node_type="Paragraph", identifier="1", key="Paragraph:1")]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalPayloadApplier(document=document, ref_to_key=view.ref_to_key).apply(
        [
            CanonicalPayloadAction(
                action="insert",
                parent_ref=view.key_to_ref["Paragraph:1"],
                node=CanonicalPayloadNode(type="absatz", id="1", text="new absatz"),
            )
        ]
    )

    assert result.status == "applied"
    assert document.find("Paragraph:1/Absatz:1").own_text == "new absatz"
    assert document.find("Paragraph:1").content[-1].child_key == "Paragraph:1/Absatz:1"


def test_xml_rewrite_applier_replaces_complete_subtree_by_ref() -> None:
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
                            text_part("old intro"),
                            child_part("Paragraph:93/Absatz:8/Nummer:1#2"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1#2",
                                key="Paragraph:93/Absatz:8/Nummer:1#2",
                                content=[text_part("old num")],
                                text="old num",
                                own_text="old num",
                            )
                        ],
                    )
                ],
                content=[child_part("Paragraph:93/Absatz:8")],
            )
        ],
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(document=document, ref_to_key=view.ref_to_key).apply(
        root_ref=view.key_to_ref["Paragraph:93/Absatz:8"],
        xml="""
        <absatz id="8">
          <text>new intro</text>
          <num id="1" occurrence="2">
            <text>new num</text>
            <buchstabe id="a"><text>new child</text></buchstabe>
          </num>
          <num id="2" occurrence="2"><text>second</text></num>
        </absatz>
        """,
    )

    assert result.status == "applied"
    assert document.find("Paragraph:93/Absatz:8").own_text == "new intro"
    assert document.find("Paragraph:93/Absatz:8/Nummer:1#2").own_text == "new num"
    assert document.find("Paragraph:93/Absatz:8/Nummer:1#2/Buchstabe:a").own_text == "new child"
    assert document.find("Paragraph:93/Absatz:8/Nummer:2#2").own_text == "second"


def test_xml_insert_applier_inserts_missing_norm_under_parent() -> None:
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

    result = CanonicalXmlInsertApplier(document=document).apply(
        target_key="Chapter:040010020/Paragraph:138e",
        parent_key="Chapter:040010020",
        xml="""
        <norm id="138e" title="Kennzeichen">
          <absatz id="1"><text>new</text></absatz>
        </norm>
        """,
    )

    assert result.status == "applied"
    assert document.find("Chapter:040010020/Paragraph:138e").title == "Kennzeichen"
    assert document.find("Chapter:040010020/Paragraph:138e/Absatz:1").own_text == "new"
    assert "Chapter:040010020/Paragraph:138e/Absatz:1" in result.changed_keys


def test_xml_insert_applier_rejects_create_child_wrong_root_identifier() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[CanonicalNode(node_type="Chapter", identifier="040010020", key="Chapter:040010020")],
    )

    result = CanonicalXmlInsertApplier(document=document).apply(
        target_key="Chapter:040010020/Paragraph:138e",
        parent_key="Chapter:040010020",
        xml='<norm id="138f"><absatz id="1"><text>wrong norm</text></absatz></norm>',
        llm_task_kind="create_child",
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "task_root_identifier_mismatch"
    assert document.find("Chapter:040010020/Paragraph:138e") is None


def test_xml_insert_applier_rejects_create_child_parent_wrapper() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[CanonicalNode(node_type="Chapter", identifier="040010020", key="Chapter:040010020")],
    )

    result = CanonicalXmlInsertApplier(document=document).apply(
        target_key="Chapter:040010020/Paragraph:138e",
        parent_key="Chapter:040010020",
        xml='<section id="040010020"><norm id="138e"><text>new</text></norm></section>',
        llm_task_kind="create_child",
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "task_root_type_mismatch"
    assert document.find("Chapter:040010020/Paragraph:138e") is None


def test_xml_insert_applier_rejects_mismatched_closing_tags() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[CanonicalNode(node_type="Chapter", identifier="040010020", key="Chapter:040010020")],
    )

    result = CanonicalXmlInsertApplier(document=document).apply(
        target_key="Chapter:040010020/Paragraph:138e",
        parent_key="Chapter:040010020",
        xml="""
        <norm id="138e">
          <absatz id="1"><text>new</text>
        </norm>
        """,
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "invalid_xml"
    assert result.repairs[0]["code"] == "invalid_xml_rejected"
    assert document.find("Chapter:040010020/Paragraph:138e") is None


def test_xml_rewrite_applier_rejects_wrong_root_type() -> None:
    document = CanonicalLawDocument(
        nodes=[CanonicalNode(node_type="Paragraph", identifier="1", key="Paragraph:1")]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(document=document, ref_to_key=view.ref_to_key).apply(
        root_ref=view.key_to_ref["Paragraph:1"],
        xml='<absatz id="1"><text>wrong</text></absatz>',
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "invalid_canonical_xml"


def test_xml_rewrite_applier_unwraps_matching_ref_descendant() -> None:
    document = CanonicalLawDocument(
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
                        text="old",
                        own_text="old",
                        content=[text_part("old")],
                    )
                ],
            )
        ]
    )
    view = CanonicalPromptRenderer().render_document(document)
    root_ref = view.key_to_ref["Paragraph:93/Absatz:8"]

    result = CanonicalXmlRewriteApplier(document=document, ref_to_key=view.ref_to_key).apply(
        root_ref=root_ref,
        xml=f"""
        <norm ref="{root_ref}" id="93">
          <absatz ref="{root_ref}" id="8"><text>new</text></absatz>
        </norm>
        """,
    )

    assert result.status == "applied"
    assert result.repairs == [
        {
            "code": "rewrite_root_unwrapped_by_ref",
            "from_tag": "norm",
            "to_tag": "absatz",
            "ref": root_ref,
        }
    ]
    assert document.find("Paragraph:93/Absatz:8").own_text == "new"


def test_xml_rewrite_applier_unwraps_unique_matching_identifier_descendant() -> None:
    document = CanonicalLawDocument(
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
                        text="old",
                        own_text="old",
                        content=[text_part("old")],
                    )
                ],
            )
        ]
    )
    view = CanonicalPromptRenderer().render_document(document)
    root_ref = view.key_to_ref["Paragraph:93/Absatz:8"]

    result = CanonicalXmlRewriteApplier(document=document, ref_to_key=view.ref_to_key).apply(
        root_ref=root_ref,
        xml="""
        <norm id="93">
          <absatz id="8"><text>new</text></absatz>
        </norm>
        """,
    )

    assert result.status == "applied"
    assert result.repairs == [
        {
            "code": "rewrite_root_unwrapped_by_identifier",
            "from_tag": "norm",
            "to_tag": "absatz",
            "ref": root_ref,
        }
    ]
    assert document.find("Paragraph:93/Absatz:8").own_text == "new"


def test_xml_rewrite_applier_accepts_doppelbuchstabe() -> None:
    document = CanonicalLawDocument(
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
                        content=[text_part("old")],
                    )
                ],
            )
        ]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(document=document, ref_to_key=view.ref_to_key).apply(
        root_ref=view.key_to_ref["Paragraph:1/Absatz:1"],
        xml="""
        <absatz id="1">
          <num id="1">
            <buchstabe id="a">
              <doppelbuchstabe id="aa"><text>double</text></doppelbuchstabe>
            </buchstabe>
          </num>
        </absatz>
        """,
    )

    assert result.status == "applied"
    assert document.find("Paragraph:1/Absatz:1/Nummer:1/Buchstabe:a/Doppelbuchstabe:aa").own_text == "double"


def test_xml_rewrite_applier_rejects_alphabetic_num_identifier() -> None:
    document = CanonicalLawDocument(
        nodes=[CanonicalNode(node_type="Absatz", identifier="1", key="Absatz:1")]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(document=document, ref_to_key=view.ref_to_key).apply(
        root_ref=view.key_to_ref["Absatz:1"],
        xml='<absatz id="1"><buchstabe id="a"><num id="aa"><text>wrong</text></num></buchstabe></absatz>',
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "alphabetic_num_identifier"


def test_xml_rewrite_applier_rejects_nested_absatz() -> None:
    document = CanonicalLawDocument(
        nodes=[CanonicalNode(node_type="Absatz", identifier="2", key="Absatz:2")]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(document=document, ref_to_key=view.ref_to_key).apply(
        root_ref=view.key_to_ref["Absatz:2"],
        xml='<absatz id="2"><absatz id="3"><text>wrong</text></absatz></absatz>',
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "illegal_child_type"


def test_xml_insert_applier_rejects_invented_absatz_wrapper_for_direct_num_target() -> None:
    document = CanonicalLawDocument(
        nodes=[CanonicalNode(node_type="Chapter", identifier="1", key="Chapter:1")]
    )

    result = CanonicalXmlInsertApplier(document=document).apply(
        target_key="Chapter:1/Paragraph:138k",
        parent_key="Chapter:1",
        expected_target_keys={
            "Chapter:1/Paragraph:138k/Nummer:1",
            "Chapter:1/Paragraph:138k/Nummer:2",
        },
        xml="""
        <norm id="138k">
          <absatz id="1">
            <num id="1"><text>one</text></num>
            <num id="2"><text>two</text></num>
          </absatz>
        </norm>
        """,
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "invented_absatz_wrapper"
    assert document.find("Chapter:1/Paragraph:138k") is None


def test_xml_rewrite_applier_rejects_unintended_descendant_deletion_for_update() -> None:
    document = CanonicalLawDocument(
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="147",
                key="Paragraph:147",
                content=[
                    child_part("Paragraph:147/Absatz:1"),
                    child_part("Paragraph:147/Absatz:2"),
                ],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:147/Absatz:1",
                        content=[text_part("keep")],
                    ),
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Paragraph:147/Absatz:2",
                        content=[text_part("change")],
                    ),
                ],
            )
        ]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(
        document=document,
        ref_to_key=view.ref_to_key,
        operation_action="update",
        operation_scope="content",
    ).apply(
        root_ref=view.key_to_ref["Paragraph:147"],
        xml='<norm id="147"><absatz id="2"><text>changed</text></absatz></norm>',
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "unintended_descendant_deletion"
    assert document.find("Paragraph:147/Absatz:1") is not None


def test_xml_rewrite_applier_can_preserve_unmentioned_descendants_for_materializer_update() -> None:
    document = CanonicalLawDocument(
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="147",
                key="Paragraph:147",
                content=[
                    child_part("Paragraph:147/Absatz:1"),
                    child_part("Paragraph:147/Absatz:2"),
                ],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:147/Absatz:1",
                        content=[text_part("keep")],
                    ),
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Paragraph:147/Absatz:2",
                        content=[text_part("change")],
                    ),
                ],
            )
        ]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(
        document=document,
        ref_to_key=view.ref_to_key,
        operation_action="update",
        operation_scope="content",
        preserve_existing_descendants=True,
    ).apply(
        root_ref=view.key_to_ref["Paragraph:147"],
        xml='<norm id="147"><absatz id="2"><text>changed</text></absatz></norm>',
    )

    assert result.status == "applied"
    assert {repair["code"] for repair in result.repairs} == {"preserved_existing_descendant"}
    assert document.find("Paragraph:147/Absatz:1") is not None
    assert document.find("Paragraph:147/Absatz:2").direct_text() == "changed"


def test_xml_rewrite_applier_allows_child_changes_for_satz_context_lift() -> None:
    document = CanonicalLawDocument(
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
        ]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(
        document=document,
        ref_to_key=view.ref_to_key,
        operation_action="update",
        operation_scope="content",
        preserve_existing_descendants=True,
        llm_task_kind="update_text",
        rewrite_safety_policy=CanonicalRewriteSafetyPolicy(
            preserve_descendants=True,
            allow_descendant_changes=True,
            require_reflect_pass=True,
            reason="satz_context_lift",
        ),
    ).apply(
        root_ref=view.key_to_ref["Paragraph:93/Absatz:8"],
        xml=(
            '<absatz id="8">'
            '<num id="1"><text>changed</text></num>'
            '<num id="2"><text>new sentence child</text></num>'
            "</absatz>"
        ),
    )

    assert result.status == "applied"
    assert document.find("Paragraph:93/Absatz:8/Nummer:1").direct_text() == "changed"
    assert document.find("Paragraph:93/Absatz:8/Nummer:2").direct_text() == "new sentence child"


def test_xml_rewrite_applier_preserves_preexisting_invalid_descendant_after_candidate_validation() -> None:
    document = CanonicalLawDocument(
        nodes=[
            CanonicalNode(
                node_type="Absatz",
                identifier="2",
                key="Absatz:2",
                content=[child_part("Absatz:2/Nummer:3")],
                children=[
                    CanonicalNode(
                        node_type="Nummer",
                        identifier="3",
                        key="Absatz:2/Nummer:3",
                        content=[
                            text_part("bei Vorliegen einer Einzugsermächtigung"),
                            child_part("Absatz:2/Nummer:3/Nummer:unknown"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="unknown",
                                key="Absatz:2/Nummer:3/Nummer:unknown",
                                content=[text_part("am Fälligkeitstag.")],
                            )
                        ],
                    )
                ],
            )
        ]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(
        document=document,
        ref_to_key=view.ref_to_key,
        operation_action="update",
        operation_scope="content",
        preserve_existing_descendants=True,
        llm_task_kind="update_text",
    ).apply(
        root_ref=view.key_to_ref["Absatz:2/Nummer:3"],
        xml='<num id="3"><text>bei Vorliegen eines SEPA-Lastschriftmandats am Fälligkeitstag.</text></num>',
    )

    assert result.status == "applied"
    assert {repair["code"] for repair in result.repairs} == {"preserved_existing_descendant"}
    assert document.find("Absatz:2/Nummer:3/Nummer:unknown") is not None


def test_xml_rewrite_applier_still_rejects_new_invalid_descendant_before_preservation() -> None:
    document = CanonicalLawDocument(
        nodes=[CanonicalNode(node_type="Nummer", identifier="3", key="Nummer:3")]
    )
    view = CanonicalPromptRenderer().render_document(document)

    result = CanonicalXmlRewriteApplier(
        document=document,
        ref_to_key=view.ref_to_key,
        operation_action="update",
        operation_scope="content",
        preserve_existing_descendants=True,
        llm_task_kind="update_text",
    ).apply(
        root_ref=view.key_to_ref["Nummer:3"],
        xml='<num id="3"><num id="unknown"><text>wrong</text></num></num>',
    )

    assert result.status == "validation_failed"
    assert result.issues[0].code == "alphabetic_num_identifier"
