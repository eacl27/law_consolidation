"""The rule-based baseline: parsing, rewriting, and a run through the pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lxml import etree

import mv_law.repro.cli as cli
from mv_law.baselines.rule_applier import (
    RuleAbstention,
    RuleEdit,
    _apply_edit,
    instruction_text,
    parse_instruction,
    target_key_from_signals,
)
from mv_law.repro.checkpoint import verify_application_seal
from mv_law.repro.io import load_model
from mv_law.repro.models import BlindApplicationManifest
from mv_law.repro.routing import canonical_window_key

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPOSITORY_ROOT / "configs" / "rules.toml"


def _element(xml: str) -> etree._Element:
    return etree.fromstring(xml)


def _signal(*segments: tuple[str, str], roles: tuple[str, ...] = ()) -> dict:
    return {
        "role_hints": list(roles),
        "selector": {
            "shape": "single",
            "path": {
                "segments": [
                    {"type": kind, "identifier": identifier}
                    for kind, identifier in segments
                ]
            },
        },
    }


def test_instruction_text_is_the_wording_under_the_last_header() -> None:
    graph = "\n".join(
        [
            "root()",
            "|- nummer(1) span-1-node-1",
            "|  | L10 '- 1. § 5 wird wie folgt geändert:'",
            "|  |- buchstabe(a) span-1-node-2",
            "|  |  | L11 '  - a) In Absatz 1 wird das Wort \"alt\"",
            "|  |  | L12 '    durch das Wort \"neu\" ersetzt.'",
        ]
    )
    assert instruction_text(graph) == (
        '- a) In Absatz 1 wird das Wort "alt" durch das Wort "neu" ersetzt.'
    )


def test_replacement_keeps_the_typography_of_the_new_words() -> None:
    edit = parse_instruction(
        "In Satz 1 werden die Wörter „des alten Rechts“ durch die Wörter "
        "„des ‚neuen‘ Rechts“ ersetzt."
    )
    assert edit is not None and edit.rule == "R1_replace"
    assert edit.replacements == (("des alten Rechts", "des ‚neuen‘ Rechts"),)
    assert edit.every_occurrence is False


def test_several_pairs_and_jeweils_are_recognised() -> None:
    edit = parse_instruction(
        'In Absatz 2 werden jeweils die Angabe "§ 1" durch die Angabe "§ 2" und '
        'das Wort "kann" durch das Wort "muss" ersetzt.'
    )
    assert edit is not None
    assert edit.replacements == (("§ 1", "§ 2"), ("kann", "muss"))
    assert edit.every_occurrence is True


@pytest.mark.parametrize(
    ("wording", "rule"),
    [
        ("Absatz 3 wird aufgehoben.", "R2_repeal_node"),
        ("In Absatz 1 wird Satz 2 aufgehoben.", None),
        ("Absatz 1 Satz 2 wird aufgehoben.", "R2_repeal_sentence"),
        ('In Nummer 1 wird das Wort "und" gestrichen.', "R3_delete"),
        ('Dem Absatz 2 wird folgender Satz angefügt: "Das gilt nicht."', "R4_append"),
        ("Absatz 4 wird wie folgt gefasst: „(4) Neu.“", None),
        ('Nach Absatz 1 wird folgender Absatz eingefügt: "(1a) Neu."', None),
        ('Das Wort "a" wird gestrichen und Absatz 2 wird aufgehoben.', None),
    ],
)
def test_instruction_families(wording: str, rule: str | None) -> None:
    edit = parse_instruction(wording)
    assert (None if edit is None else edit.rule) == rule


def test_sentence_range_of_a_repeal() -> None:
    edit = parse_instruction("Die Sätze 2 bis 4 werden aufgehoben.")
    assert edit is not None and edit.sentence_range == (2, 4)


def test_target_is_the_deepest_named_provision_without_sentences() -> None:
    signals = [
        _signal(("Paragraph", "55a")),
        _signal(
            ("Paragraph", "55a"),
            ("Absatz", "1"),
            ("Satz", "2"),
            ("Nummer", "3"),
            ("Buchstabe", "aa"),
            roles=("affected",),
        ),
        _signal(("Absatz", "9"), ("Nummer", "1"), ("Buchstabe", "b")),
    ]
    assert target_key_from_signals(signals) == (
        "Paragraph:55a/Absatz:1/Nummer:3/Doppelbuchstabe:aa"
    )
    assert target_key_from_signals([_signal(("Absatz", "1"))]) is None
    suppressed = {**_signal(("Paragraph", "1")), "suppressed": True}
    assert target_key_from_signals([suppressed]) is None


def test_replace_splices_into_the_original_text() -> None:
    target = _element(
        '<absatz id="1"><text>Er „kann“ dies tun,</text>'
        '<num id="1"><text>wenn er will.</text></num></absatz>'
    )
    _apply_edit(
        target,
        RuleEdit(rule="R1_replace", replacements=(('"kann"', "„muss“"),)),
    )
    assert target[0].text == "Er „muss“ dies tun,"
    assert target[1][0].text == "wenn er will."


def test_replace_abstains_on_missing_or_repeated_words() -> None:
    target = _element('<absatz id="1"><text>a und a</text></absatz>')
    with pytest.raises(RuleAbstention, match="do not occur"):
        _apply_edit(target, RuleEdit(rule="R1_replace", replacements=(("b", "c"),)))
    with pytest.raises(RuleAbstention, match="more than once"):
        _apply_edit(target, RuleEdit(rule="R1_replace", replacements=(("a", "c"),)))
    _apply_edit(
        target,
        RuleEdit(
            rule="R1_replace",
            replacements=(("a", "c"),),
            every_occurrence=True,
        ),
    )
    assert target[0].text == "c und c"


def test_end_punctuation_is_replaced_in_the_last_text() -> None:
    target = _element(
        '<num id="2"><text>erstens,</text>'
        '<buchstabe id="a"><text>zweitens.</text></buchstabe></num>'
    )
    _apply_edit(target, RuleEdit(rule="R1_replace", punctuation=((".", ";"),)))
    assert target[1][0].text == "zweitens;"
    with pytest.raises(RuleAbstention, match="end punctuation"):
        _apply_edit(target, RuleEdit(rule="R1_replace", punctuation=((".", ","),)))


def test_delete_removes_the_words_and_the_double_space() -> None:
    target = _element('<absatz id="1"><text>Dies gilt nicht mehr hier.</text></absatz>')
    _apply_edit(target, RuleEdit(rule="R3_delete", deletions=("nicht mehr",)))
    assert target[0].text == "Dies gilt hier."


def test_append_goes_to_the_last_text_or_after_a_list() -> None:
    plain = _element('<absatz id="1"><text>Erster Satz.</text></absatz>')
    _apply_edit(plain, RuleEdit(rule="R4_append", appended="Zweiter Satz."))
    assert plain[0].text == "Erster Satz. Zweiter Satz."
    listed = _element(
        '<absatz id="1"><text>Es gilt:</text><num id="1"><text>eins.</text></num>'
        "</absatz>"
    )
    _apply_edit(listed, RuleEdit(rule="R4_append", appended="Schlusssatz."))
    assert [child.tag for child in listed] == ["text", "num", "text"]
    assert listed[2].text == "Schlusssatz."


def test_sentence_repeal_needs_a_countable_plain_node() -> None:
    target = _element(
        '<absatz id="1"><text>Eins gilt. Zwei gilt. Drei gilt.</text></absatz>'
    )
    _apply_edit(target, RuleEdit(rule="R2_repeal_sentence", sentence_range=(2, 2)))
    assert target[0].text == "Eins gilt. Drei gilt."
    with pytest.raises(RuleAbstention, match="cannot be counted"):
        _apply_edit(target, RuleEdit(rule="R2_repeal_sentence", sentence_range=(3, 3)))
    listed = _element(
        '<absatz id="1"><text>Eins. Zwei.</text><num id="1"><text>x</text></num>'
        "</absatz>"
    )
    with pytest.raises(RuleAbstention, match="without sub-items"):
        _apply_edit(listed, RuleEdit(rule="R2_repeal_sentence", sentence_range=(1, 1)))


def _windows_with_a_handled_unit(count: int) -> list[str]:
    """Smallest windows in which at least one unit is covered by a rule."""

    manifest_path = REPOSITORY_ROOT / "data" / "application.json"
    manifest = load_model(manifest_path, BlindApplicationManifest)
    chosen: list[str] = []
    ordered = sorted(
        manifest.windows,
        key=lambda item: (len(item.source_units), item.law, item.from_date),
    )
    for window in ordered:
        for unit in window.source_units:
            wording = instruction_text(
                (manifest_path.parent / unit.amendment_tree).read_text(encoding="utf-8")
            )
            signals = [signal.model_dump(mode="python") for signal in unit.path_signals]
            if parse_instruction(wording) and target_key_from_signals(signals):
                chosen.append(canonical_window_key(window))
                break
        if len(chosen) == count:
            break
    return chosen


@pytest.mark.slow
def test_rule_baseline_runs_through_the_pipeline_without_any_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("the rule baseline must not ask for a credential")

    monkeypatch.setattr(cli, "acquire_deepinfra_credential", refuse)
    monkeypatch.setattr(cli, "acquire_local_credential", refuse)
    keys = _windows_with_a_handled_unit(2)
    assert len(keys) == 2
    subset = tmp_path / "subset.json"
    subset.write_text(
        json.dumps(
            {
                "schema_version": "mv_law_window_subset_v1",
                "name": "rules-test",
                "window_keys": keys,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "run"

    exit_code = cli.main(
        [
            "apply",
            "--config",
            str(CONFIG),
            "--output",
            str(output),
            "--windows-file",
            str(subset),
        ]
    )
    capsys.readouterr()

    assert exit_code == 0
    application = output / "application"
    verify_application_seal(application)
    contract = json.loads((application / "run_contract.json").read_text("utf-8"))
    assert contract["provider_locks"] == {
        "rules": {"executor": "rule_applier_v1", "request_model": "none"}
    }
    assert not (application / "provider_locks").exists()
    assert not (application / "telemetry").exists()
    decisions = [
        unit
        for path in application.glob("*/windows/*/rule_baseline_decisions.json")
        for unit in json.loads(path.read_text("utf-8"))["units"]
    ]
    assert any(unit["rule"] for unit in decisions)
    statuses = [
        trace["status"]
        for path in application.glob("*/windows/*/application_provenance_report.json")
        for window in json.loads(path.read_text("utf-8"))["windows"]
        for trace in window["path_traces"]
    ]
    assert len(statuses) == len(decisions)

    # The sealed baseline run is scored by the ordinary command.
    assert cli.main(["score", "--config", str(CONFIG), "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["window_count"] == 2
