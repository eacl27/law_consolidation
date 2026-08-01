from __future__ import annotations

from pathlib import Path

from mv_law.application.canonical.materializer import (
    CanonicalMaterializationReflectReview,
)
from mv_law.application.canonical.payload import CanonicalMaterializationResponse
from mv_law.application.canonical.prompts import CanonicalApplyRewritePromptRenderer
from mv_law.application.canonical.tasks import CanonicalLLMTaskKind, canonical_llm_task_for_kind


def test_step1_prompt_examples_are_artificial_and_recast_fassung() -> None:
    prompt = Path("mv_law/application/contracts/prompts/Step1_Plan.j2").read_text(encoding="utf-8")

    assert 'Wenn eine einzelne Zielstelle "wie folgt gefasst" wird, nutze `update`' not in prompt
    assert 'Wenn eine kanonische Einheit selbst "wie folgt gefasst" wird, nutze `recast`' in prompt
    assert "Künstliche Beispiele:" in prompt
    assert "`§ 101 wird wie folgt gefasst: ...`" in prompt
    assert "`Absatz 2 wird wie folgt gefasst: ...`" in prompt
    assert "`Nummer 3 wird wie folgt gefasst: ...`" in prompt
    assert "`Satz 2 wird wie folgt gefasst: ...`" in prompt
    assert "Paragraph:101" in prompt
    assert "Paragraph:<P>/Absatz:<A>/Satz:2" in prompt
    assert "Zerlege sie nicht in Operationen für die darin enthaltenen Paragraphen" in prompt
    assert "genau eine Operation: `recast` auf `Buch:X/Abschnitt:Y`" in prompt
    assert "keine zusätzlichen Operationen für die enthaltenen Paragraphen" in prompt
    assert "Step1WirePlan" in prompt
    assert "evidence_line_refs" in prompt
    assert "Kopiere deren Text niemals" in prompt
    assert "affected_target_keys" in prompt
    assert "Es gibt kein Feld `source_quote`" in prompt
    assert "§ 835" not in prompt
    assert "§ 130a" not in prompt
    assert "§ 348" not in prompt
    assert "Buch 8 Abschnitt 4" not in prompt


def test_canonical_apply_rewrite_prompt_uses_german_system_contract() -> None:
    messages = CanonicalApplyRewritePromptRenderer().render(
        amendment_text="In Absatz 5 werden die Wörter ... ersetzt.",
        canonical_xml='<context law="bgb"><norm id="558c"/></context>',
        task_hint="Ändere nur Absatz 5.",
        task_title="Vorhandenen Knoten ändern",
        task_instruction='Gib bei `decision: apply` im Feld `xml` genau das Element zurück, das mit `<norm id="558c">` beginnt und mit `</norm>` endet.',
    )

    assert "Kanonische XML-Struktur:" in messages.system
    assert "Antwortformat:" in messages.system
    assert "decision" in messages.system
    assert '"decision": "apply"' in messages.system
    assert "actions" in messages.system
    assert "rewrite_root_ref" in messages.system
    assert "vollständiges kanonisches XML-Element" in messages.system
    assert "not_applicable" not in messages.system
    assert "needs_review" in messages.system
    assert "niemals eine rohe Fortsetzung" in messages.system
    assert "niemals partielles XML" in messages.system
    assert "Bedeutung der `decision`-Werte" not in messages.system
    assert "Kleines Beispielgesetz für die XML-Struktur:" in messages.system
    assert '<buchstabe id="a">' in messages.system
    assert '<doppelbuchstabe id="aa">' in messages.system
    assert 'occurrence="2"' in messages.system
    assert "Buchstabierte Zeilen" in messages.system
    assert "`a)`, `b)`, `c)` sind `<buchstabe>`" in messages.system
    assert "`aa)`, `bb)`, `cc)` sind `<doppelbuchstabe>`" in messages.system
    assert "Sonderlisten" in messages.system
    assert '<num id="I">' in messages.system
    assert "keine technischen XML-Attribute" in messages.system
    assert "keine Aufgabe, keine Beispielantwort" in messages.system
    assert "entscheidung" not in messages.system
    assert "ziel_ref" not in messages.system
    assert "Änderungseinheit (vollständiger maßgeblicher Quelltext):" in messages.user
    assert "Kanonischer Zielausschnitt:" in messages.user
    assert "Aufgabe:" in messages.user
    assert "Vorhandenen Knoten ändern" in messages.user
    assert "Ändere nur Absatz 5." in messages.user
    assert "Sicherheitshinweis:" not in messages.user
    assert "Rewrite-Wurzel" not in messages.user
    assert 'das mit `<norm id="558c">` beginnt' in messages.user
    for old_name in ["node_rewrite", "insert_node", "child_list_rewrite", "root_rewrite"]:
        assert old_name not in messages.system
        assert old_name not in messages.user


def test_apply_rewrite_response_uses_english_technical_schema() -> None:
    response = CanonicalMaterializationResponse.model_validate(
        {
            "decision": "apply",
            "actions": [
                {
                    "action": "insert",
                    "parent_ref": "r1",
                    "relation": "inside_end",
                    "node": {
                        "type": "absatz",
                        "id": "5",
                        "text": "Neuer Absatz.",
                        "children": [],
                    },
                    "reason": "Der Absatz wird neu eingefügt.",
                }
            ],
            "reason": "Anwendbar.",
        }
    )

    actions = response.payload_actions()

    assert len(actions) == 1
    assert actions[0].action == "insert"
    assert actions[0].parent_ref == "r1"
    assert actions[0].relation == "inside_end"
    assert actions[0].node is not None
    assert actions[0].node.type == "absatz"
    assert actions[0].node.text == "Neuer Absatz."


def test_apply_and_reflect_output_schemas_are_bounded_below_raw_continuation() -> None:
    apply_schema = CanonicalMaterializationResponse.model_json_schema()
    reflect_schema = CanonicalMaterializationReflectReview.model_json_schema()

    assert apply_schema["properties"]["xml"]["anyOf"][0]["maxLength"] == 24_000
    assert apply_schema["properties"]["actions"]["maxItems"] == 16
    assert reflect_schema["properties"]["issues"]["maxItems"] == 12
    assert reflect_schema["properties"]["explanation"]["maxLength"] == 1_000


def test_create_child_task_mentions_list_surrounding_text_levels() -> None:
    task = canonical_llm_task_for_kind(
        kind=CanonicalLLMTaskKind.CREATE_CHILD,
        expected_root_opening='<norm id="138f">',
        expected_root_closing="</norm>",
    )

    assert "Text vor Listen" in task.instruction
    assert "zwischen Listenblöcken" in task.instruction
    assert "nach Listen" in task.instruction
    assert "richtigen Ebene" in task.instruction
    assert "vollständige maßgebliche Textquelle" in task.instruction


def test_canonical_reflect_prompt_uses_same_structure_contract() -> None:
    messages = CanonicalApplyRewritePromptRenderer().render_reflect(
        amendment_text="Buchstabe a wird um Doppelbuchstabe aa ergänzt.",
        canonical_xml='<absatz id="1"><buchstabe id="a"/></absatz>',
        response_json='{"decision":"apply","xml":"<absatz id=\\"1\\"/>"}',
        task_hint="Prüfe die Struktur.",
        task_title="Vorhandenen Knoten ändern",
        task_instruction='Gib bei `decision: apply` im Feld `xml` genau das Element zurück, das mit `<absatz id="1">` beginnt und mit `</absatz>` endet.',
        reflect_instruction="Prüfe nur diesen vorhandenen Knoten.",
    )

    assert "Du prüfst" in messages.system
    assert "doppelbuchstabe" in messages.system
    assert "passed" in messages.system
    assert "keine zweite technische XML-Validierung" in messages.system
    assert "Lehne den Kandidaten nicht wegen dieses äußeren" in messages.system
    assert "Prüfe nur die konkrete Aufgabe" in messages.system
    assert "konkret belegbaren harten Fehlern" in messages.system
    assert "künstlichen" in messages.system
    assert "`<satz>`-Knoten" in messages.system
    assert "Beurteile den finalen XML-Zustand" in messages.system
    assert "bereits deterministisch validiert" in messages.system
    assert "Bei bloßer Unsicherheit" in messages.system
    assert "Vorgeschlagene JSON-Antwort" in messages.user
    assert "ist nicht deine Antwort" in messages.user
    assert "Lehne den Kandidaten nicht wegen dieses" in messages.user
    assert "bereits deterministisch vorgeprüft" in messages.user
    assert "Prüfe nur die konkrete Operation" in messages.user
    assert "Prüfauftrag:" in messages.user
    assert "Prüfe nur diesen vorhandenen Knoten." in messages.user
    assert "Zusätzliche Sicherheitsprüfung:" not in messages.user
    assert "Erfüllt der XML-Wert den Prüfauftrag?" in messages.user
    assert "Prüfe die Struktur." in messages.user
    assert "Vorhandenen Knoten ändern" in messages.user
    assert "Rewrite-Wurzel" not in messages.system
    assert "Rewrite-Wurzel" not in messages.user


def test_canonical_reflect_prompt_can_be_task_specific_for_toc_creation() -> None:
    messages = CanonicalApplyRewritePromptRenderer().render_reflect(
        amendment_text="In der Inhaltsübersicht wird die Angabe zu § 138h eingefügt.",
        canonical_xml='<heading id="Heading-Anzeigepflichten"></heading>',
        response_json=(
            '{"decision":"apply","xml":"<entry id=\\"Paragraph-138h\\">'
            '<text>§ 138h | Mitteilungen</text></entry>"}'
        ),
        task_title="Eintrag der Inhaltsübersicht erstellen",
        task_instruction='Gib genau das Element zurück, das mit `<entry id="Paragraph-138h">` beginnt.',
        reflect_instruction=(
            "Prüfe nur den neu erstellten isolierten <entry>-Eintrag. "
            "Verlange keinen TOC-Elternknoten und keinen Nachweis der Einfügeposition im XML-Wert."
        ),
    )

    assert "Eintrag der Inhaltsübersicht erstellen" in messages.user
    assert "Prüfe nur den neu erstellten isolierten <entry>-Eintrag" in messages.user
    assert "keinen Nachweis der Einfügeposition" in messages.user
    assert "Prüfe nur den vorhandenen Eintrag" not in messages.user


def test_canonical_reflect_prompt_can_include_dedicated_safety_instruction() -> None:
    messages = CanonicalApplyRewritePromptRenderer().render_reflect(
        amendment_text="In § 93 Absatz 8 Satz 2 werden Wörter ersetzt.",
        canonical_xml='<absatz id="8"><num id="1"/></absatz>',
        response_json='{"decision":"apply","xml":"<absatz id=\\"8\\"/>"}',
        task_title="Vorhandenen Wortlaut ändern",
        task_instruction="Gib genau <absatz id=\"8\"> zurück.",
        reflect_instruction="Prüfe nur die Wortlautänderung.",
        reflect_safety_instruction=(
            "Diese Antwort wurde als virtueller Satz-Lift erzeugt. "
            "Prüfe Änderungen an <num> besonders streng."
        ),
    )

    assert "Zusätzliche Sicherheitsprüfung:" in messages.user
    assert "virtueller Satz-Lift" in messages.user
    assert "Prüfe Änderungen an <num> besonders streng" in messages.user
