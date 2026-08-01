from __future__ import annotations

from mv_law.application.canonical.context import CanonicalContextSelector
from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode, child_part, text_part
from mv_law.application.contracts import (
    CleanStep1Op,
    InsertAnchor,
    NormalizationAction,
    OperationScope,
    VisibleTargetPath,
    VisibleTargetSegment,
    VisibleTargetSegmentType,
)


def _path(*segments: tuple[VisibleTargetSegmentType, str]) -> VisibleTargetPath:
    return VisibleTargetPath(
        segments=[
            VisibleTargetSegment(type=segment_type, identifier=identifier)
            for segment_type, identifier in segments
        ]
    )


def test_context_selector_renders_duplicate_occurrence_without_internal_key() -> None:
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
                            child_part("Paragraph:93/Absatz:8/Nummer:1#2"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1",
                                key="Paragraph:93/Absatz:8/Nummer:1",
                                content=[text_part("first")],
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1#2",
                                key="Paragraph:93/Absatz:8/Nummer:1#2",
                                content=[text_part("second")],
                            ),
                        ],
                    )
                ],
                content=[child_part("Paragraph:93/Absatz:8")],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "93"), (VisibleTargetSegmentType.ABSATZ, "8"), (VisibleTargetSegmentType.NUMMER, "1#2"))],
    )

    selection = CanonicalContextSelector().select(
        document=document,
        op=op,
        preferred_target_keys=["Paragraph:93/Absatz:8/Nummer:1#2"],
    )

    assert 'occurrence="2"' in selection.view.xml
    assert "Paragraph:93" not in selection.view.xml
    assert 'ref="' not in selection.view.xml
    assert selection.view.ref_to_key
    assert selection.rewrite_root_key == "Paragraph:93/Absatz:8/Nummer:1#2"
    assert selection.missing_keys == ()


def test_context_selector_for_insert_keeps_anchor_and_parent() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                children=[
                    CanonicalNode(node_type="Absatz", identifier="1", key="Paragraph:1/Absatz:1"),
                    CanonicalNode(node_type="Absatz", identifier="2", key="Paragraph:1/Absatz:2"),
                ],
                content=[child_part("Paragraph:1/Absatz:1"), child_part("Paragraph:1/Absatz:2")],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        result_targets=[_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "3"))],
        insert_anchor=InsertAnchor(
            relation="after",
            target=_path((VisibleTargetSegmentType.PARAGRAPH, "1"), (VisibleTargetSegmentType.ABSATZ, "2")),
        ),
    )

    selection = CanonicalContextSelector().select(document=document, op=op)

    assert '<norm id="1">' in selection.view.xml
    assert 'ref="' not in selection.view.xml
    assert 'id="2"' in selection.view.xml
    assert selection.rewrite_root_key == "Paragraph:1"
    assert selection.missing_keys == ("Paragraph:1/Absatz:3",)


def test_context_selector_for_toc_add_uses_neighbor_parent_as_rewrite_root() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="TOC",
                identifier="Inhaltsübersicht",
                key="TOC:Inhaltsübersicht",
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
                        ],
                        children=[
                            CanonicalNode(
                                node_type="TOCEntry",
                                identifier="Paragraph-138d",
                                key="TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138d",
                                content=[text_part("§ 138d Pflicht zur Mitteilung")],
                            )
                        ],
                    ),
                    CanonicalNode(
                        node_type="TOCHeading",
                        identifier="Heading-Other",
                        key="TOC:Inhaltsübersicht/TOCHeading:Heading-Other",
                        content=[text_part("Other")],
                    ),
                ],
                content=[
                    child_part("TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten"),
                    child_part("TOC:Inhaltsübersicht/TOCHeading:Heading-Other"),
                ],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        result_targets=[
            _path(
                (VisibleTargetSegmentType.TOC, "Inhaltsübersicht"),
                (VisibleTargetSegmentType.TOC_ENTRY, "Paragraph-138e"),
            )
        ],
    )

    selection = CanonicalContextSelector().select(
        document=document,
        op=op,
        preferred_target_keys=[
            "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138d"
        ],
    )

    assert (
        selection.rewrite_root_key
        == "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten"
    )
    assert selection.selected_keys == (
        "TOC:Inhaltsübersicht/TOCHeading:Heading-Anzeigepflichten/TOCEntry:Paragraph-138d",
    )
    assert "<toc>" in selection.view.xml
    assert '<heading id="Heading-Anzeigepflichten">' in selection.view.xml
    assert '<heading id="Heading-Other">' not in selection.view.xml
    assert 'id="Paragraph-138d"' in selection.view.xml


def test_context_selector_uses_op_specific_preferred_rewrite_root() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="79",
                key="Chapter:030/Paragraph:79",
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Chapter:030/Paragraph:79/Absatz:2",
                        content=[text_part("old 79")],
                    )
                ],
                content=[child_part("Chapter:030/Paragraph:79/Absatz:2")],
            ),
            CanonicalNode(
                node_type="Paragraph",
                identifier="171",
                key="Chapter:040/Paragraph:171",
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="11",
                        key="Chapter:040/Paragraph:171/Absatz:11",
                        content=[text_part("old 171")],
                    )
                ],
                content=[child_part("Chapter:040/Paragraph:171/Absatz:11")],
            ),
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[
            _path((VisibleTargetSegmentType.PARAGRAPH, "79"), (VisibleTargetSegmentType.ABSATZ, "2"))
        ],
    )

    selection = CanonicalContextSelector().select(
        document=document,
        op=op,
        preferred_target_keys=[
            "Chapter:030/Paragraph:79/Absatz:2",
            "Chapter:040/Paragraph:171/Absatz:11",
        ],
    )

    assert selection.rewrite_root_key == "Chapter:030/Paragraph:79/Absatz:2"


def test_context_selector_lifts_ambiguous_source_path_to_unique_parent() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="030",
                key="Chapter:030",
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="93",
                        key="Chapter:030/Paragraph:93",
                        children=[
                            CanonicalNode(
                                node_type="Absatz",
                                identifier="8",
                                key="Chapter:030/Paragraph:93/Absatz:8",
                                children=[
                                    CanonicalNode(
                                        node_type="Nummer",
                                        identifier="1",
                                        key="Chapter:030/Paragraph:93/Absatz:8/Nummer:1",
                                        content=[text_part("first")],
                                    ),
                                    CanonicalNode(
                                        node_type="Nummer",
                                        identifier="1#2",
                                        key="Chapter:030/Paragraph:93/Absatz:8/Nummer:1#2",
                                        content=[text_part("second")],
                                    ),
                                ],
                                content=[
                                    child_part("Chapter:030/Paragraph:93/Absatz:8/Nummer:1"),
                                    child_part("Chapter:030/Paragraph:93/Absatz:8/Nummer:1#2"),
                                ],
                            )
                        ],
                        content=[child_part("Chapter:030/Paragraph:93/Absatz:8")],
                    )
                ],
                content=[child_part("Chapter:030/Paragraph:93")],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "93"),
                (VisibleTargetSegmentType.ABSATZ, "8"),
                (VisibleTargetSegmentType.NUMMER, "1"),
            )
        ],
    )

    selection = CanonicalContextSelector().select(document=document, op=op)

    assert selection.selected_keys == ("Chapter:030/Paragraph:93/Absatz:8",)
    assert selection.rewrite_root_key == "Chapter:030/Paragraph:93/Absatz:8"
    assert selection.ambiguous_target_keys == ("Paragraph:93/Absatz:8/Nummer:1",)
    assert selection.lifted_targets[0].lifted_to_key == "Chapter:030/Paragraph:93/Absatz:8"
    assert len(selection.lifted_targets[0].candidate_keys) == 2
    assert '<absatz id="8">' in selection.view.xml
    assert 'ref="' not in selection.view.xml
    assert 'occurrence="2"' in selection.view.xml


def test_context_selector_resolves_unambiguous_source_suffix_with_chapter_prefix() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="010",
                key="Chapter:010",
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="30",
                        key="Chapter:010/Paragraph:30",
                        children=[
                            CanonicalNode(
                                node_type="Absatz",
                                identifier="3",
                                key="Chapter:010/Paragraph:30/Absatz:3",
                                children=[
                                    CanonicalNode(
                                        node_type="Nummer",
                                        identifier="1a",
                                        key="Chapter:010/Paragraph:30/Absatz:3/Nummer:1a",
                                    )
                                ],
                                content=[child_part("Chapter:010/Paragraph:30/Absatz:3/Nummer:1a")],
                            )
                        ],
                        content=[child_part("Chapter:010/Paragraph:30/Absatz:3")],
                    )
                ],
                content=[child_part("Chapter:010/Paragraph:30")],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.UPDATE,
        affected_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "30"),
                (VisibleTargetSegmentType.ABSATZ, "3"),
                (VisibleTargetSegmentType.NUMMER, "1a"),
            )
        ],
    )

    selection = CanonicalContextSelector().select(document=document, op=op)

    assert selection.selected_keys == ("Chapter:010/Paragraph:30/Absatz:3/Nummer:1a",)
    assert selection.ambiguous_target_keys == ()
    assert selection.missing_keys == ()


def test_add_content_uses_exact_absatz_instead_of_broad_paragraph_52_root() -> None:
    paragraph_key = "Chapter:090/Paragraph:52"
    document = CanonicalLawDocument(
        law="estg",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="090",
                key="Chapter:090",
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="52",
                        key=paragraph_key,
                        children=[
                            CanonicalNode(
                                node_type="Absatz",
                                identifier="11",
                                key=f"{paragraph_key}/Absatz:11",
                                content=[text_part("Zieltext")],
                            ),
                            CanonicalNode(
                                node_type="Absatz",
                                identifier="12",
                                key=f"{paragraph_key}/Absatz:12",
                                content=[text_part("Nicht betroffener langer Text")],
                            ),
                        ],
                        content=[
                            child_part(f"{paragraph_key}/Absatz:11"),
                            child_part(f"{paragraph_key}/Absatz:12"),
                        ],
                    )
                ],
                content=[child_part(paragraph_key)],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.CONTENT,
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "52"),
                (VisibleTargetSegmentType.ABSATZ, "11"),
            )
        ],
    )

    selection = CanonicalContextSelector().select(
        document=document,
        op=op,
        preferred_target_keys=[paragraph_key],
        rewrite_root_key_override=paragraph_key,
    )

    assert selection.rewrite_root_key == f"{paragraph_key}/Absatz:11"
    assert selection.selected_keys == (f"{paragraph_key}/Absatz:11",)
    assert '<absatz id="11">' in selection.view.xml
    assert '<absatz id="12">' not in selection.view.xml


def test_add_structure_projects_missing_absatz_below_unique_paragraph_not_chapter() -> None:
    paragraph_key = "Chapter:090/Paragraph:52"
    document = CanonicalLawDocument(
        law="estg",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="090",
                key="Chapter:090",
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="52",
                        key=paragraph_key,
                    )
                ],
                content=[child_part(paragraph_key)],
            )
        ],
    )
    op = CleanStep1Op(
        op_id="op-1",
        action=NormalizationAction.ADD,
        scope=OperationScope.STRUCTURE,
        result_targets=[
            _path(
                (VisibleTargetSegmentType.PARAGRAPH, "52"),
                (VisibleTargetSegmentType.ABSATZ, "54"),
            )
        ],
    )

    selection = CanonicalContextSelector().select(
        document=document,
        op=op,
        preferred_target_keys=["Chapter:090"],
    )

    assert selection.rewrite_root_key == paragraph_key
    assert selection.selected_keys == (paragraph_key,)
    assert selection.missing_keys == ("Paragraph:52/Absatz:54",)
    assert '<section id="090">' in selection.view.xml
    assert '<norm id="52"/>' in selection.view.xml
