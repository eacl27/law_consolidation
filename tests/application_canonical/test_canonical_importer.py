from __future__ import annotations

from pathlib import Path

import pytest

from mv_law.application.canonical import scope_config as canonical_scope_config
from mv_law.application.canonical import from_xml_path
from mv_law.application.canonical.models import CanonicalContentKind
from mv_law.application.canonical.scope_config import (
    DEFAULT_APPLICATION_SCOPE_CONFIG_PATH,
    CanonicalApplicationScopeConfig,
    load_canonical_application_scope_config,
)


DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "snapshots"


def _latest_xml(law: str) -> Path:
    candidates = sorted((DATA_ROOT / law).glob("*.xml"))
    if not candidates:
        pytest.fail(f"committed reviewer snapshot missing for {law}")
    return candidates[-1]


@pytest.mark.parametrize("law", ["bgb", "stgb", "estg", "hgb"])
def test_canonical_importer_reads_reviewer_laws(law: str) -> None:
    document = from_xml_path(_latest_xml(law), law=law)
    index = document.key_index()

    assert index
    assert any(_has_segment(key, "Paragraph:") for key in index)
    if law in {"bgb", "hgb"}:
        assert not any(_has_segment(key, "TOC:") for key in index)
    else:
        assert any(_has_segment(key, "TOC:") for key in index)


def test_canonical_importer_normalizes_away_rec_satz_nodes() -> None:
    estg = from_xml_path(_latest_xml("estg"), law="estg")

    assert not any("/Satz:" in key or key.startswith("Satz:") for key in estg.key_index())


def test_canonical_importer_excludes_annexes_from_application_structure() -> None:
    estg = from_xml_path(_latest_xml("estg"), law="estg")

    assert not any("Paragraph:Anlage" in key for key in estg.key_index())
    assert not any("TOCEntry:Anlage" in key for key in estg.key_index())
    assert not any(
        node.node_type in {"Chapter", "TOCHeading"} and node.title in {"Anlage", "Anlagen"}
        for node in estg.iter_nodes()
    )


def test_canonical_importer_excludes_bgb_toc_from_application_structure() -> None:
    bgb = from_xml_path(_latest_xml("bgb"), law="bgb")
    stgb = from_xml_path(_latest_xml("stgb"), law="stgb")

    assert not any(_has_segment(key, "TOC:") for key in bgb.key_index())
    assert any(_has_segment(key, "TOC:") for key in stgb.key_index())


def test_canonical_application_scope_config_declares_thesis_exclusions() -> None:
    config = load_canonical_application_scope_config()

    assert config.exclude_annexes is True
    assert config.include_toc_for_law("bgb") is False
    assert config.include_toc_for_law("hgb") is False
    assert config.include_toc_for_law("estg") is True
    assert config.include_toc_for_law("stgb") is True


def test_default_canonical_scope_config_is_package_local() -> None:
    assert DEFAULT_APPLICATION_SCOPE_CONFIG_PATH.parent == Path(
        canonical_scope_config.__file__
    ).resolve().parent
    assert DEFAULT_APPLICATION_SCOPE_CONFIG_PATH.name == (
        "canonical_application_scope.yaml"
    )
    assert DEFAULT_APPLICATION_SCOPE_CONFIG_PATH.is_file()


def test_canonical_importer_toc_scope_is_configurable() -> None:
    default_bgb = from_xml_path(_latest_xml("bgb"), law="bgb")
    include_toc = CanonicalApplicationScopeConfig(
        exclude_toc_for_laws=[],
        exclude_annexes=True,
    )
    configured_bgb = from_xml_path(_latest_xml("bgb"), law="bgb", scope_config=include_toc)

    assert not any(_has_segment(key, "TOC:") for key in default_bgb.key_index())
    assert any(_has_segment(key, "TOC:") for key in configured_bgb.key_index())


def test_canonical_importer_annex_scope_is_configurable(tmp_path: Path) -> None:
    xml_path = tmp_path / "law.xml"
    xml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<dokumente>
  <norm>
    <metadaten><enbez>Anlage 1</enbez><titel>Anlage</titel></metadaten>
    <textdaten><text><Content><P>Annex text</P></Content></text></textdaten>
  </norm>
</dokumente>
""",
        encoding="utf-8",
    )
    include_annexes = CanonicalApplicationScopeConfig(
        exclude_toc_for_laws=[],
        exclude_annexes=False,
    )

    default_document = from_xml_path(xml_path, law="test")
    configured_document = from_xml_path(xml_path, law="test", scope_config=include_annexes)

    assert not default_document.nodes
    assert any(node.identifier.startswith("Anlage") for node in configured_document.iter_nodes())


def test_canonical_importer_preserves_occurrence_suffixes() -> None:
    document = from_xml_path(_latest_xml("estg"), law="estg")

    suffixed = [key for key in document.key_index() if "#2" in key]

    assert suffixed


def test_direct_gii_importer_preserves_ordered_text_and_duplicate_lists(tmp_path: Path) -> None:
    xml_path = tmp_path / "law.xml"
    xml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<dokumente>
  <norm>
    <metadaten><enbez>§ 1</enbez><titel>Mixed content</titel></metadaten>
    <textdaten><text><Content>
      <P>Intro <DL><DT>1.</DT><DD>First item</DD></DL> Middle <DL><DT>1.</DT><DD>Second item</DD></DL> After</P>
    </Content></text></textdaten>
  </norm>
</dokumente>
""",
        encoding="utf-8",
    )

    document = from_xml_path(xml_path, law="test")
    paragraph = document.find("Paragraph:1")

    assert paragraph is not None
    assert [(part.kind, part.text, part.child_key) for part in paragraph.content] == [
        (CanonicalContentKind.TEXT, "Intro", None),
        (CanonicalContentKind.CHILD, None, "Paragraph:1/Nummer:1"),
        (CanonicalContentKind.TEXT, "Middle", None),
        (CanonicalContentKind.CHILD, None, "Paragraph:1/Nummer:1#2"),
        (CanonicalContentKind.TEXT, "After", None),
    ]
    assert document.find("Paragraph:1/Nummer:1#2").own_text == "Second item"


def test_direct_gii_importer_maps_nested_letter_markers(tmp_path: Path) -> None:
    xml_path = tmp_path / "law.xml"
    xml_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<dokumente>
  <norm>
    <metadaten><enbez>§ 1</enbez><titel>Nested markers</titel></metadaten>
    <textdaten><text><Content>
      <P><DL><DT>1.</DT><DD>
        <DL><DT>a)</DT><DD>
          <DL><DT>aa)</DT><DD>double</DD><DT>bb)</DT><DD>double b</DD></DL>
        </DD></DL>
      </DD></DL></P>
    </Content></text></textdaten>
  </norm>
</dokumente>
""",
        encoding="utf-8",
    )

    document = from_xml_path(xml_path, law="test")

    assert document.find("Paragraph:1/Nummer:1/Buchstabe:a/Doppelbuchstabe:aa").own_text == "double"
    assert document.find("Paragraph:1/Nummer:1/Buchstabe:a/Doppelbuchstabe:bb").own_text == "double b"


def test_canonical_document_does_not_expose_gii_provenance_fields() -> None:
    document = from_xml_path(_latest_xml("bgb"), law="bgb")
    payload = document.model_dump(mode="json")

    assert "source_xml_path" not in payload
    assert all("xml_kind" not in node for node in payload["nodes"])


def _has_segment(key: str, prefix: str) -> bool:
    return any(part.startswith(prefix) for part in key.split("/"))


def _leaf_starts(key: str, prefix: str) -> bool:
    return key.rsplit("/", 1)[-1].startswith(prefix)
