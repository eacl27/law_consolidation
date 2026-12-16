"""The memory control: direct editing without the amendment text; nothing of an instruction reaches the model."""

from __future__ import annotations

import asyncio
import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
from lxml import etree

from mv_law.application.canonical.models import (
    CanonicalLawDocument,
    CanonicalNode,
    text_part,
)
from mv_law.application.canonical.payload import CanonicalMaterializationResponse
from mv_law.application.canonical.transactions import CanonicalTransactionKind
from mv_law.application.contracts import (
    CleanStep1Op,
    NormalizationAction,
    OperationScope,
    VisibleTargetPath,
    VisibleTargetSegment,
    VisibleTargetSegmentType,
)
from mv_law.baselines.closed_book import (
    CLOSED_BOOK_TASK_INSTRUCTION,
    ClosedBookMaterializer,
    act_citation,
)
from mv_law.baselines.direct_edit import DIRECT_TASK_INSTRUCTION
from mv_law.repro.checkpoint import (
    run_checkpointed_application,
    verify_application_seal,
)
from mv_law.repro.config import ReviewerRunConfig
from mv_law.repro.contract import build_run_contract, initialize_or_verify_run_contract
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.models import BlindApplicationManifest
from mv_law.repro.routing import (
    ModelRouteSpec,
    assign_windows,
    write_assignment_manifest,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY_ROOT / "data"
CONFIG = REPOSITORY_ROOT / "configs" / "closed_book.toml"
LONG_CONFIG = REPOSITORY_ROOT / "configs" / "direct_editing_long_sections.toml"
PROFILES = REPOSITORY_ROOT / "configs" / "limits_max_endpoint.yaml"
AMENDMENT = 'In § 1 Absatz 1 wird das Wort "alt" durch das Wort "neu" ersetzt.'


def test_act_citation_names_the_gazette_number_only() -> None:
    assert act_citation("2021/37/8") == "Bundesgesetzblatt Teil I 2021 Nr. 37"
    assert act_citation("2023/354/1") == "Bundesgesetzblatt Teil I 2023 Nr. 354"
    assert act_citation(None) == "Bundesgesetzblatt Teil I (Nummer nicht angegeben)"


def test_configuration_runs_without_the_dependency_planner() -> None:
    config = ReviewerRunConfig.model_validate(
        {"schema_version": "mv_law_reviewer_config_v1", "executor": "closed_book", "dependency_planner": False,
         "models": [{"alias": "m", "profile": "p"}]}
    )
    assert config.executor == "closed_book"
    with pytest.raises(ValueError):
        ReviewerRunConfig.model_validate(
            {"schema_version": "mv_law_reviewer_config_v1", "executor": "closed_book",
             "models": [{"alias": "m", "profile": "p"}]}
        )
    # Whole sections above the default bound, as in direct editing with long sections.
    long = ReviewerRunConfig.model_validate(
        {"schema_version": "mv_law_reviewer_config_v1", "executor": "closed_book", "dependency_planner": False,
         "direct_edit_max_characters": 120_000, "models": [{"alias": "m", "profile": "p"}]}
    )
    assert long.direct_edit_max_characters == 120_000


def _settings(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def test_the_shipped_configuration_is_direct_editing_with_long_sections_except_executor_and_cap() -> None:
    swap = {
        'executor = "direct_edit"': 'executor = "closed_book"',
        'provider_profiles = "limits_endpoint.yaml"': 'provider_profiles = "limits_max_endpoint.yaml"',
        'profile = "limits_131072"': 'profile = "limits_max"',
    }
    assert _settings(CONFIG) == [swap.get(line, line) for line in _settings(LONG_CONFIG)]
    shipped = ReviewerRunConfig.model_validate(tomllib.loads(CONFIG.read_text(encoding="utf-8")))
    assert (shipped.executor, shipped.dependency_planner, shipped.direct_edit_max_characters) == ("closed_book", False, 120_000)
    assert shipped.information_condition == "blind" and [model.profile for model in shipped.models] == ["limits_max"]


class _OneShotModel:
    def __init__(self, xml: str) -> None:
        self.xml = xml
        self.calls: list[dict[str, Any]] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        # The reply model of the request: the shared one, or the wider one of whole sections.
        return kwargs["output_type"](decision="apply", xml=self.xml, actions=[], reason="r")


def _norm() -> CanonicalLawDocument:
    return CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="1",
                key="Paragraph:1",
                title="Titel",
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:1/Absatz:1",
                        text="Das alte Wort bleibt.",
                        own_text="Das alte Wort bleibt.",
                        content=[text_part("Das alte Wort bleibt.")],
                    )
                ],
            )
        ],
    )


def test_the_request_names_the_act_and_shows_no_amendment_text() -> None:
    model = _OneShotModel('<norm id="1" title="Titel"><absatz id="1"><text>Das neue Wort bleibt.</text></absatz></norm>')
    op = CleanStep1Op(
        op_id="u1:op-1",
        action=NormalizationAction.RECAST,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            VisibleTargetPath(segments=[VisibleTargetSegment(type=VisibleTargetSegmentType.PARAGRAPH, identifier="1")])
        ],
        source_quote=AMENDMENT,
        rationale="Das Wort alt wird durch neu ersetzt.",
        document_id="2021/37/8",
        unit_id="u1",
    )
    outcome = asyncio.run(
        ClosedBookMaterializer(runner=model).materialize(
            document=_norm(),
            op=op,
            amendment_text=AMENDMENT,
            preferred_target_keys=[],
            transaction_kind=CanonicalTransactionKind.REPLACE_SUBTREE,
        )
    )

    assert [call["step_name"] for call in model.calls] == ["canonical_apply_rewrite"]  # no reflection request
    text = "\n".join(message["content"] for message in model.calls[0]["messages"])
    assert "durch das Wort" not in text and '"neu"' not in text and "durch neu ersetzt" not in text
    assert "Bundesgesetzblatt Teil I 2021 Nr. 37" in text
    assert CLOSED_BOOK_TASK_INSTRUCTION in text
    assert DIRECT_TASK_INSTRUCTION not in text
    assert "vollständiger maßgeblicher Quelltext" not in text
    assert "Das alte Wort bleibt." in text  # the target element of the earlier snapshot is shown
    assert outcome.result.status == "applied_verified"


def test_a_section_above_the_default_bound_is_shown_whole_without_the_amendment_text() -> None:
    long_text = "Das alte Wort bleibt. " * 1500  # about 33,000 characters, above the shared bound of 24,000
    document = _norm()
    paragraph = document.nodes[0].children[0]
    document = CanonicalLawDocument(
        law="bgb",
        nodes=[
            document.nodes[0].model_copy(
                update={"children": [paragraph.model_copy(update={"text": long_text, "own_text": long_text, "content": [text_part(long_text)]})]}
            )
        ],
    )
    reply = '<norm id="1" title="Titel"><absatz id="1"><text>' + long_text.strip() + "</text></absatz></norm>"
    model = _OneShotModel(reply)
    op = CleanStep1Op(
        op_id="u1:op-1",
        action=NormalizationAction.RECAST,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            VisibleTargetPath(segments=[VisibleTargetSegment(type=VisibleTargetSegmentType.PARAGRAPH, identifier="1")])
        ],
        source_quote=AMENDMENT,
        rationale="Das Wort alt wird durch neu ersetzt.",
        document_id="2023/354/1",
        unit_id="u1",
    )
    asyncio.run(
        ClosedBookMaterializer(runner=model, max_characters=120_000).materialize(
            document=document,
            op=op,
            amendment_text=AMENDMENT,
            preferred_target_keys=[],
            transaction_kind=CanonicalTransactionKind.REPLACE_SUBTREE,
        )
    )
    assert [call["step_name"] for call in model.calls] == ["canonical_apply_rewrite"]
    text = "\n".join(message["content"] for message in model.calls[0]["messages"])
    assert text.count("Das alte Wort bleibt.") >= 1500 and "durch das Wort" not in text and "durch neu ersetzt" not in text
    assert "Bundesgesetzblatt Teil I 2023 Nr. 354" in text and CLOSED_BOOK_TASK_INSTRUCTION in text
    # The reply model is the one of direct editing with long sections: it takes the whole section back.
    wide = model.calls[0]["output_type"]
    assert wide is not CanonicalMaterializationResponse and len(reply) > 24_000
    assert wide(decision="apply", xml=reply, actions=[], reason="r").has_rewrite()
    with pytest.raises(ValueError):
        CanonicalMaterializationResponse(decision="apply", xml=reply, actions=[], reason="r")


_OPENING = re.compile(r'das mit `<(?P<tag>[a-z]+) id="(?P<id>[^"]+)"(?: occurrence="(?P<occ>\d+)")?>` beginnt')
_VIEW = re.compile(r"```xml\n(?P<xml>.*?)\n```", re.S)
_LINE = re.compile(r"\bL\d+ '(.*)'\s*$")


class _EchoModel:
    """Answers every rewrite request with the target element unchanged and keeps every message."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.texts: list[str] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        assert kwargs["step_name"] == "canonical_apply_rewrite", kwargs["step_name"]
        self.calls.append(kwargs["logical_request_id"])
        # Kept without the XML view of the target element: an instruction may quote wording the statute already has.
        self.texts.append(_VIEW.sub("", "\n".join(message["content"] for message in kwargs["messages"])))
        user = kwargs["messages"][1]["content"]
        opening = _OPENING.search(user)
        root = etree.fromstring(_VIEW.search(user).group("xml").encode("utf-8"))
        for element in root.iter(opening.group("tag")):
            if element.get("id") == opening.group("id") and element.get("occurrence") == opening.group("occ"):
                element.tail = None
                return kwargs["output_type"](
                    decision="apply", xml=etree.tostring(element, encoding="unicode"), actions=[], reason="echo"
                )
        raise AssertionError("target element not in the prompt")


@pytest.mark.slow
def test_no_instruction_line_of_a_unit_reaches_the_model_in_a_pipeline_run(tmp_path: Path) -> None:
    manifest_path = DATA_DIR / "application.json"
    manifest = load_model(manifest_path, BlindApplicationManifest)
    windows = sorted(manifest.windows, key=lambda item: (len(item.source_units), item.law, item.from_date))[:4]
    models = (ModelRouteSpec(alias="mock", profile="mock-profile"),)
    assignments = assign_windows(
        windows=windows,
        manifest_path=manifest_path,
        blind_manifest_sha256=sha256_file(manifest_path),
        models=models,
    )
    application = tmp_path / "run" / "application"
    application.mkdir(parents=True)
    write_assignment_manifest(assignments, application / "window_assignments.json")
    contract = build_run_contract(
        reviewer_config_path=CONFIG,
        provider_profiles_path=PROFILES,
        application_manifest_path=manifest_path,
        blind_input_closure_sha256="b" * 64,
        assignments=assignments,
        provider_locks={"mock": {"profile": "mock-profile"}},
        response_protocol="bounded_structured_16k_v1",
        scoring_protocol="legacy_v6_batch_attribution",
        jobs=1,
        plan_path_concurrency=1,
        information_condition="blind",
    )
    initialize_or_verify_run_contract(application_dir=application, contract=contract)
    model = _EchoModel()
    asyncio.run(
        run_checkpointed_application(
            manifest_path=manifest_path,
            output_dir=application,
            assignments=assignments,
            runners={"mock": model},
            contract_sha256=contract.contract_sha256,
            input_closure_sha256="b" * 64,
            jobs=1,
            plan_path_concurrency=1,
            executor="closed_book",
            dependency_planner=False,
            direct_edit_max_characters=120_000,
        )
    )
    verify_application_seal(application)

    assert model.calls and all(call.endswith(":materialize:1") for call in model.calls)
    sent = "\n".join(model.texts)
    # Every quoted instruction line of every unit in these windows with at least 25 characters: none was sent.
    lines = {
        match.group(1).strip()
        for window in windows
        for unit in window.source_units
        for raw in (DATA_DIR / unit.amendment_tree).read_text("utf-8").splitlines()
        if (match := _LINE.search(raw)) and len(match.group(1).strip()) >= 25
    }
    assert lines
    leaked = sorted(line for line in lines if line in sent)
    assert not leaked, leaked[:3]
    decisions = [
        unit
        for path in application.glob("*/windows/*/direct_edit_decisions.json")
        for unit in json.loads(path.read_text("utf-8"))["units"]
    ]
    assert len(model.calls) == sum(len(unit["targets"]) for unit in decisions if "abstained" not in unit)
