"""The direct-editing baseline: targets, one request per target, no reflection, a run through the pipeline."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from lxml import etree

from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode, child_part, text_part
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
from mv_law.baselines.direct_edit import (
    DIRECT_TASK_INSTRUCTION,
    DirectBook,
    DirectMaterializer,
    DirectStep1Planner,
    NamedSection,
    named_sections,
    plan_op_bound,
    response_model,
    response_xml_bound,
)
from mv_law.llm.provider import response_format_without_string_bounds
from mv_law.repro.checkpoint import run_checkpointed_application, verify_application_seal
from mv_law.repro.config import ReviewerRunConfig
from mv_law.repro.contract import build_run_contract, initialize_or_verify_run_contract
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.models import BlindApplicationManifest
from mv_law.repro.routing import ModelRouteSpec, assign_windows, write_assignment_manifest
from mv_law.repro.scoring import score_legacy_sealed_run

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY_ROOT / "data"
CONFIG = REPOSITORY_ROOT / "configs" / "direct_editing.toml"
LONG_CONFIG = REPOSITORY_ROOT / "configs" / "direct_editing_long_sections.toml"


def _signal(*segments: tuple[str, str], roles: tuple[str, ...] = (), suppressed: bool = False) -> dict:
    return {
        "role_hints": list(roles),
        "suppressed": suppressed,
        "selector": {
            "shape": "single",
            "path": {"segments": [{"type": kind, "identifier": ident} for kind, ident in segments]},
        },
    }


def test_affected_sections_come_alone_and_sentences_are_dropped() -> None:
    sections = named_sections(
        [
            _signal(("Paragraph", "5"), ("Absatz", "1"), ("Satz", "2"), roles=("affected",)),
            _signal(("Paragraph", "6"), roles=("context",)),
            _signal(("Paragraph", "7"), roles=("anchor",)),
            _signal(("Paragraph", "9"), roles=("affected",), suppressed=True),
            _signal(("Paragraph", "8"), ("Absatz", "3"), roles=("affected", "inserted")),
        ]
    )
    assert [(item.key, item.inner_keys) for item in sections] == [
        ("Paragraph:5", ["Paragraph:5/Absatz:1"]),
        ("Paragraph:8", ["Paragraph:8/Absatz:3"]),
    ]


def test_without_an_affected_section_context_counts_and_neighbours_do_not() -> None:
    sections = named_sections(
        [
            _signal(("Paragraph", "6"), roles=("context",)),
            _signal(("Paragraph", "7"), roles=("anchor",)),
            _signal(("Paragraph", "7a"), roles=("inserted",)),
            _signal(("Absatz", "2"), roles=("context",)),
        ]
    )
    assert [item.key for item in sections] == ["Paragraph:6"]
    assert named_sections([_signal(("Paragraph", "7"), roles=("anchor", "inserted"))]) == []


def test_configuration_needs_the_dependency_planner_off() -> None:
    base = {
        "schema_version": "mv_law_reviewer_config_v1",
        "executor": "direct_edit",
        "models": [{"alias": "m", "profile": "p"}],
    }
    with pytest.raises(ValueError, match="dependency_planner = false"):
        ReviewerRunConfig.model_validate(base)
    config = ReviewerRunConfig.model_validate({**base, "dependency_planner": False})
    assert config.executor == "direct_edit"
    for extra in ({"plan_donor_seal_sha256": "a" * 64}, {"information_condition": "oracle_targets"}):
        with pytest.raises(ValueError):
            ReviewerRunConfig.model_validate({**base, "dependency_planner": False, **extra})
    shipped = ReviewerRunConfig.model_validate(
        __import__("tomllib").loads(CONFIG.read_text(encoding="utf-8"))
    )
    assert shipped.executor == "direct_edit" and shipped.dependency_planner is False


def _section(second_text: str = "second") -> CanonicalLawDocument:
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
                        text="old",
                        own_text="old",
                        content=[text_part("old")],
                    ),
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Paragraph:1/Absatz:2",
                        text=second_text,
                        own_text=second_text,
                        content=[text_part(second_text), child_part("Paragraph:1/Absatz:2/Nummer:1")],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1",
                                key="Paragraph:1/Absatz:2/Nummer:1",
                                text="deep text",
                                own_text="deep text",
                                content=[text_part("deep text")],
                            )
                        ],
                    ),
                ],
                content=[child_part("Paragraph:1/Absatz:1"), child_part("Paragraph:1/Absatz:2")],
            )
        ],
    )


def _planner(document: CanonicalLawDocument) -> tuple[DirectStep1Planner, DirectBook]:
    book = DirectBook()
    planner = DirectStep1Planner(book=book)
    # The planner builds its canonical tree from the window's snapshot once;
    # here the tree is given directly.
    planner._document = document
    planner._index = CanonicalIndex(document)
    return planner, book


def test_planner_plans_one_recast_per_section_and_asks_no_model() -> None:
    planner, book = _planner(_section())
    plan = asyncio.run(
        planner.plan(
            "",
            None,
            target_context={"path_signals": [_signal(("Paragraph", "1"), ("Absatz", "2"), roles=("affected",))]},
            document_id="d",
            unit_id="u1",
            path_index=1,
        )
    )
    assert [(op.action, op.scope, [p.key for p in op.affected_targets]) for op in plan.ops] == [
        (NormalizationAction.RECAST, OperationScope.STRUCTURE, ["Paragraph:1"])
    ]
    assert book.decisions[0]["targets"][0]["level"] == "section"

    empty = asyncio.run(
        planner.plan("", None, target_context={"path_signals": []}, document_id="d", unit_id="u2", path_index=2)
    )
    assert empty.ops == []
    assert [issue.code for issue in empty.planning_issues] == ["direct_edit_no_section_named"]
    assert book.decisions[1]["abstained"] == "no_section_named"


def test_a_section_above_the_response_bound_falls_back_to_a_named_element_inside() -> None:
    document = _section(second_text="x" * (response_xml_bound() + 10))
    planner, _book = _planner(document)
    index = CanonicalIndex(document)

    def targets(*inner: str, key: str = "Paragraph:1"):
        return planner._targets(
            NamedSection(key=key, roles={"affected"}, inner_keys=list(inner)),
            document=document,
            index=index,
        )

    found, reason = targets("Paragraph:1/Absatz:1")
    assert reason is None
    assert [(item["target"], item["level"]) for item in found] == [("Paragraph:1/Absatz:1", "inside_section")]
    # Absatz 2 itself is too long; its Nummer 1 fits.
    found, _ = targets("Paragraph:1/Absatz:2/Nummer:1", "Paragraph:1/Absatz:1")
    assert [item["target"] for item in found] == ["Paragraph:1/Absatz:2/Nummer:1", "Paragraph:1/Absatz:1"]
    assert targets()[1] == "section_exceeds_bound_without_fitting_element"
    assert targets(key="Paragraph:9")[1] == "section_missing"
    assert plan_op_bound() == 24


def test_a_larger_bound_takes_a_long_section_as_a_whole() -> None:
    document = _section(second_text="x" * (response_xml_bound() + 10))
    index = CanonicalIndex(document)
    section = NamedSection(key="Paragraph:1", roles={"affected"}, inner_keys=["Paragraph:1/Absatz:1"])

    planner = DirectStep1Planner(book=DirectBook(), max_characters=5 * response_xml_bound())
    found, reason = planner._targets(section, document=document, index=index)
    assert reason is None
    assert [(item["target"], item["level"]) for item in found] == [("Paragraph:1", "section")]
    assert found[0]["characters"] > response_xml_bound()

    # Above the larger bound the fallback is the same as before.
    tight = DirectStep1Planner(book=DirectBook(), max_characters=response_xml_bound() + 5)
    found, reason = tight._targets(section, document=document, index=index)
    assert [(item["target"], item["level"]) for item in found] == [("Paragraph:1/Absatz:1", "inside_section")]
    assert tight._targets(NamedSection(key="Paragraph:1", roles={"affected"}), document=document, index=index)[1] == (
        "section_exceeds_bound_without_fitting_element"
    )

    # Without the setting the planner keeps the shared bound.
    assert DirectStep1Planner(book=DirectBook())._bound == response_xml_bound()


def test_the_reply_model_of_a_larger_bound_differs_in_the_length_of_the_element_only() -> None:
    shared = CanonicalMaterializationResponse
    assert response_model() is shared
    assert response_model(response_xml_bound()) is shared
    wide = response_model(120_000)
    assert wide is not shared and issubclass(wide, shared)
    assert (wide.__name__, wide.__module__) == (shared.__name__, shared.__module__)
    # What the server gets (schema without string lengths) is the same.
    assert response_format_without_string_bounds(wide) == response_format_without_string_bounds(shared)
    # In the full schema only the bound of ``xml`` differs.
    wide_schema, shared_schema = wide.model_json_schema(), shared.model_json_schema()
    wide_bounds = [item.get("maxLength") for item in wide_schema["properties"]["xml"]["anyOf"]]
    shared_bounds = [item.get("maxLength") for item in shared_schema["properties"]["xml"]["anyOf"]]
    assert (wide_bounds, shared_bounds) == ([120_000, None], [response_xml_bound(), None])
    wide_schema["properties"]["xml"] = shared_schema["properties"]["xml"]
    assert wide_schema == shared_schema

    long_xml = "x" * (response_xml_bound() + 1)
    with pytest.raises(ValueError):
        shared(decision="apply", xml=long_xml, actions=[], reason="r")
    assert wide(decision="apply", xml=long_xml, actions=[], reason="r").has_rewrite()
    with pytest.raises(ValueError):
        wide(decision="apply", xml="x" * 120_001, actions=[], reason="r")
    with pytest.raises(ValueError):
        wide(decision="apply", xml="x", actions=[], reason="r", unknown_field=1)


def test_the_setting_belongs_to_direct_editing_and_the_shipped_configuration_uses_it() -> None:
    base = {"schema_version": "mv_law_reviewer_config_v1", "models": [{"alias": "m", "profile": "p"}]}
    with pytest.raises(ValueError, match="direct-editing"):
        ReviewerRunConfig.model_validate({**base, "direct_edit_max_characters": 120_000})
    with pytest.raises(ValueError):
        ReviewerRunConfig.model_validate(
            {**base, "executor": "direct_edit", "dependency_planner": False, "direct_edit_max_characters": 0}
        )
    assert ReviewerRunConfig.model_validate(base).direct_edit_max_characters is None
    shipped = ReviewerRunConfig.model_validate(__import__("tomllib").loads(LONG_CONFIG.read_text(encoding="utf-8")))
    assert (shipped.executor, shipped.dependency_planner, shipped.direct_edit_max_characters) == ("direct_edit", False, 120_000)
    assert shipped.paths.provider_profiles == "limits_endpoint.yaml"
    assert [model.profile for model in shipped.models] == ["limits_131072"]
    # The reported configuration does not set it.
    reported = ReviewerRunConfig.model_validate(__import__("tomllib").loads(CONFIG.read_text(encoding="utf-8")))
    assert reported.direct_edit_max_characters is None
    with pytest.raises(ValueError, match="direct-editing"):
        asyncio.run(
            run_checkpointed_application(
                manifest_path=DATA_DIR / "application.json",
                output_dir=Path("/nonexistent"),
                assignments=None,  # type: ignore[arg-type]
                runners={},
                contract_sha256="a" * 64,
                input_closure_sha256="b" * 64,
                jobs=1,
                plan_path_concurrency=1,
                lock_already_held=True,
                direct_edit_max_characters=120_000,
            )
        )


class _RecordingModel:
    """Answers a rewrite request with the section in which one text is replaced; keeps the request."""

    def __init__(self, old: str, new: str) -> None:
        self.old, self.new = old, new
        self.calls: list[dict[str, Any]] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        user = kwargs["messages"][1]["content"]
        opening = _OPENING.search(user)
        root = etree.fromstring(_VIEW.search(user).group("xml").encode("utf-8"))
        for element in root.iter(opening.group("tag")):
            if element.get("id") == opening.group("id") and element.get("occurrence") == opening.group("occ"):
                element.tail = None
                xml = etree.tostring(element, encoding="unicode").replace(self.old, self.new)
                return kwargs["output_type"](decision="apply", xml=xml, actions=[], reason="r")
        raise AssertionError("target element not in the prompt")


def _recast_of_section_one() -> CleanStep1Op:
    return CleanStep1Op(
        op_id="u1:op-1",
        action=NormalizationAction.RECAST,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            VisibleTargetPath(segments=[VisibleTargetSegment(type=VisibleTargetSegmentType.PARAGRAPH, identifier="1")])
        ],
    )


def test_a_long_section_is_sent_once_returned_whole_and_applied() -> None:
    long_text = "y" * (response_xml_bound() + 10)
    document = _section(second_text=long_text)
    model = _RecordingModel(">old<", ">new<")
    outcome = asyncio.run(
        DirectMaterializer(runner=model, max_characters=120_000).materialize(
            document=document,
            op=_recast_of_section_one(),
            amendment_text="In § 1 Absatz 1 wird das Wort „old“ durch das Wort „new“ ersetzt.",
            preferred_target_keys=[],
            transaction_kind=CanonicalTransactionKind.REPLACE_SUBTREE,
        )
    )
    assert len(model.calls) == 1
    assert long_text in model.calls[0]["messages"][1]["content"]
    assert outcome.result.status == "applied_verified"
    assert document.find("Paragraph:1/Absatz:1").own_text == "new"
    assert document.find("Paragraph:1/Absatz:2").own_text == long_text
    assert document.find("Paragraph:1/Absatz:2/Nummer:1").own_text == "deep text"

    # The request is the one of the shared path; only the reply model differs.
    wide_model, shared_model = _RecordingModel(">old<", ">new<"), _RecordingModel(">old<", ">new<")
    for runner, bound in ((wide_model, 120_000), (shared_model, None)):
        asyncio.run(
            DirectMaterializer(runner=runner, max_characters=bound).materialize(
                document=_section(),
                op=_recast_of_section_one(),
                amendment_text="In § 1 Absatz 1 wird das Wort „old“ durch das Wort „new“ ersetzt.",
                preferred_target_keys=[],
                transaction_kind=CanonicalTransactionKind.REPLACE_SUBTREE,
            )
        )
    wide_call, shared_call = dict(wide_model.calls[0]), dict(shared_model.calls[0])
    wide_type = wide_call.pop("output_type")
    assert wide_type is not CanonicalMaterializationResponse and issubclass(wide_type, CanonicalMaterializationResponse)
    assert shared_call.pop("output_type") is CanonicalMaterializationResponse
    assert wide_call == shared_call


class _OneShotModel:
    def __init__(self, xml: str) -> None:
        self.xml = xml
        self.calls: list[dict[str, Any]] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return CanonicalMaterializationResponse(decision="apply", xml=self.xml, actions=[], reason="r")


def test_one_request_shows_the_whole_section_and_may_remove_sub_items() -> None:
    document = _section()
    model = _OneShotModel('<norm id="1" title="Titel"><absatz id="1"><text>new</text></absatz></norm>')
    op = CleanStep1Op(
        op_id="u1:op-1",
        action=NormalizationAction.RECAST,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            VisibleTargetPath(segments=[VisibleTargetSegment(type=VisibleTargetSegmentType.PARAGRAPH, identifier="1")])
        ],
    )
    outcome = asyncio.run(
        DirectMaterializer(runner=model).materialize(
            document=document,
            op=op,
            amendment_text="In § 1 wird Absatz 1 neu gefasst und Absatz 2 aufgehoben.",
            preferred_target_keys=[],
            transaction_kind=CanonicalTransactionKind.REPLACE_SUBTREE,
        )
    )

    assert [call["step_name"] for call in model.calls] == ["canonical_apply_rewrite"]
    user = model.calls[0]["messages"][1]["content"]
    assert "deep text" in user  # the grandchild is visible
    assert DIRECT_TASK_INSTRUCTION in user
    assert "vollständige maßgebliche Textquelle" not in user
    assert outcome.result.status == "applied_verified"
    assert document.find("Paragraph:1/Absatz:1").own_text == "new"
    assert document.find("Paragraph:1/Absatz:2") is None  # not restored


_OPENING = re.compile(r'das mit `<(?P<tag>[a-z]+) id="(?P<id>[^"]+)"(?: occurrence="(?P<occ>\d+)")?>` beginnt')
_VIEW = re.compile(r"```xml\n(?P<xml>.*?)\n```", re.S)


class _EchoModel:
    """Answers every rewrite request with the target element unchanged."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        assert kwargs["step_name"] == "canonical_apply_rewrite", kwargs["step_name"]
        self.calls.append(kwargs["logical_request_id"])
        user = kwargs["messages"][1]["content"]
        opening = _OPENING.search(user)
        root = etree.fromstring(_VIEW.search(user).group("xml").encode("utf-8"))
        for element in root.iter(opening.group("tag")):
            if element.get("id") == opening.group("id") and element.get("occurrence") == opening.group("occ"):
                element.tail = None
                return CanonicalMaterializationResponse(
                    decision="apply", xml=etree.tostring(element, encoding="unicode"), actions=[], reason="echo"
                )
        raise AssertionError("target element not in the prompt")


@pytest.mark.slow
def test_direct_editing_runs_through_the_pipeline_with_one_request_per_target(tmp_path: Path) -> None:
    manifest_path = DATA_DIR / "application.json"
    manifest = load_model(manifest_path, BlindApplicationManifest)
    windows = sorted(manifest.windows, key=lambda item: (len(item.source_units), item.law, item.from_date))[:2]
    models = (ModelRouteSpec(alias="mock", profile="mock-profile"),)
    assignments = assign_windows(
        windows=windows,
        manifest_path=manifest_path,
        blind_manifest_sha256=sha256_file(manifest_path),
        models=models,
    )
    application = tmp_path / "run" / "application"
    application.mkdir(parents=True)
    assignment_path = application / "window_assignments.json"
    write_assignment_manifest(assignments, assignment_path)
    contract = build_run_contract(
        reviewer_config_path=CONFIG,
        provider_profiles_path=REPOSITORY_ROOT / "configs" / "local_endpoint.yaml",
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
            executor="direct_edit",
            dependency_planner=False,
        )
    )
    verify_application_seal(application)

    decisions = [
        unit
        for path in application.glob("*/windows/*/direct_edit_decisions.json")
        for unit in json.loads(path.read_text("utf-8"))["units"]
    ]
    assert len(decisions) == sum(len(window.source_units) for window in windows)
    targets = sum(len(unit["targets"]) for unit in decisions if "abstained" not in unit)
    assert targets > 0
    # One rewrite request per target, first attempt only; no planning and no reflection request.
    assert len(model.calls) == targets
    assert all(call.endswith(":materialize:1") for call in model.calls)
    traces = [
        trace
        for path in application.glob("*/windows/*/application_provenance_report.json")
        for window in json.loads(path.read_text("utf-8"))["windows"]
        for trace in window["path_traces"]
    ]
    assert len(traces) == len(decisions)
    # An unchanged copy of each target passes validation and changes nothing.
    assert all(trace["status"] == "applied" for trace in traces)
    assert all(not trace["path_local_diff_counts"] for trace in traces)

    summary = score_legacy_sealed_run(
        application_run_dir=application,
        application_manifest_path=manifest_path,
        evaluation_manifest_path=DATA_DIR / "evaluation.json",
        assignment_manifest_path=assignment_path,
        output_dir=tmp_path / "run" / "score",
    )
    assert summary["unit_count"] == len(decisions)
