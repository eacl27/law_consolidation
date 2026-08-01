from __future__ import annotations

from collections import OrderedDict

from mv_law.application.canonical import build_canonical_prepared_diff
from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode, child_part, text_part
from mv_law.consolidated.elements import LawElementDifference


def test_canonical_prepared_diff_rebuilds_parent_full_text_from_children() -> None:
    before = CanonicalLawDocument(
        law="estg",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="3",
                key="Paragraph:3",
                text="Steuerfrei sind alte Nummer.",
                content=[text_part("Steuerfrei sind"), child_part("Paragraph:3/Nummer:1")],
                children=[
                    CanonicalNode(
                        node_type="Nummer",
                        identifier="1",
                        key="Paragraph:3/Nummer:1",
                        text="alte Nummer.",
                        content=[text_part("alte Nummer.")],
                    )
                ],
            )
        ],
    )
    current = CanonicalLawDocument(
        law="estg",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="3",
                key="Paragraph:3",
                # This mimics application mutations where the parent text cache
                # can be stale after a child changed.
                text="Steuerfrei sind",
                content=[text_part("Steuerfrei sind"), child_part("Paragraph:3/Nummer:1")],
                children=[
                    CanonicalNode(
                        node_type="Nummer",
                        identifier="1",
                        key="Paragraph:3/Nummer:1",
                        text="neue Nummer.",
                        content=[text_part("neue Nummer.")],
                    )
                ],
            )
        ],
    )

    diff = build_canonical_prepared_diff(
        law="estg",
        previous=before,
        current=current,
        diff_map=OrderedDict(
            [
                ("Paragraph:3/Nummer:1", LawElementDifference.MODIFIED_DIRECTLY),
                ("Paragraph:3", LawElementDifference.MODIFIED_INDIRECTLY),
            ]
        ),
    )

    paragraph = diff.target_evidence["Paragraph:3"]
    assert paragraph.before_text == "Steuerfrei sind alte Nummer."
    assert paragraph.after_text == "Steuerfrei sind neue Nummer."
    assert paragraph.after_own_text == "Steuerfrei sind"
