from __future__ import annotations

from pathlib import Path

import pytest

from mv_law.application.canonical import from_xml_path
from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode, child_part, text_part
from mv_law.application.canonical.renderer import CanonicalPromptRenderer


def test_prompt_renderer_uses_clean_xml_refs_and_hides_internal_keys() -> None:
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
                            text_part("Intro text."),
                            child_part("Paragraph:93/Absatz:8/Nummer:1"),
                            child_part("Paragraph:93/Absatz:8/Nummer:1#2"),
                            text_part("Closing text."),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1",
                                key="Paragraph:93/Absatz:8/Nummer:1",
                                content=[text_part("First item.")],
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1",
                                key="Paragraph:93/Absatz:8/Nummer:1#2",
                                content=[text_part("Second item.")],
                            ),
                        ],
                    )
                ],
            )
        ],
    )

    view = CanonicalPromptRenderer().render_document(document)

    assert '<law id="ao">' in view.xml
    assert '<body>' in view.xml
    assert '<norm ref="r1" id="93">' in view.xml
    assert '<num ref="r4" id="1" occurrence="2">' in view.xml
    assert "<text>Intro text.</text>" in view.xml
    assert "<text>Closing text.</text>" in view.xml
    assert "Paragraph:93" not in view.xml
    assert view.ref_to_key["r4"] == "Paragraph:93/Absatz:8/Nummer:1#2"


def test_prompt_renderer_can_hide_prompt_refs() -> None:
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[text_part("Text.")],
            )
        ],
    )

    view = CanonicalPromptRenderer(include_refs=False).render_document(document)

    assert '<norm id="1">' in view.xml
    assert 'ref="' not in view.xml
    assert view.key_to_ref["Paragraph:1"] == "r1"


def test_prompt_renderer_renders_doppelbuchstabe() -> None:
    document = CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                content=[child_part("Paragraph:1/Nummer:1")],
                children=[
                    CanonicalNode(
                        node_type="Nummer",
                        identifier="1",
                        key="Paragraph:1/Nummer:1",
                        content=[child_part("Paragraph:1/Nummer:1/Buchstabe:a")],
                        children=[
                            CanonicalNode(
                                node_type="Buchstabe",
                                identifier="a",
                                key="Paragraph:1/Nummer:1/Buchstabe:a",
                                content=[child_part("Paragraph:1/Nummer:1/Buchstabe:a/Doppelbuchstabe:aa")],
                                children=[
                                    CanonicalNode(
                                        node_type="Doppelbuchstabe",
                                        identifier="aa",
                                        key="Paragraph:1/Nummer:1/Buchstabe:a/Doppelbuchstabe:aa",
                                        content=[text_part("double")],
                                    )
                                ],
                            )
                        ],
                    )
                ],
            )
        ],
    )

    view = CanonicalPromptRenderer(include_refs=False).render_document(document)

    assert '<doppelbuchstabe id="aa">' in view.xml
    assert "Doppelbuchstabe" not in view.xml


def test_prompt_renderer_uses_estg_rec_markers_as_inline_text_not_satz_nodes() -> None:
    data_root = Path(__file__).resolve().parents[2] / "data" / "snapshots"
    files = sorted((data_root / "estg").glob("*.xml"))
    if not files:
        pytest.fail("committed EStG reviewer snapshot is missing")
    document = from_xml_path(files[-1], law="estg")
    assert not any(node.node_type == "Satz" for node in document.iter_nodes())

    node = next(
        (node for node in document.iter_nodes() if node.key.endswith("Paragraph:32a/Absatz:1/Nummer:4")),
        None,
    )
    assert node is not None
    view = CanonicalPromptRenderer().render_subtree(node, law="estg")

    assert "<satz " not in view.xml
    assert "<num " in view.xml
    assert 'ref="r1"' in view.xml
    assert node.key not in view.xml
