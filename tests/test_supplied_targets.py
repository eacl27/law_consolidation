"""The supplied-targets condition: labelled, and without effect on blind runs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from mv_law.application.contracts import Step1WirePlan, VisibleTargetSegmentType
from mv_law.application.contracts.planning.step1_runner import ApplicationStep1Planner
from mv_law.repro.checkpoint import run_checkpointed_application, verify_application_seal
from mv_law.repro.config import ReviewerRunConfig
from mv_law.repro.contract import (
    build_run_contract,
    initialize_or_verify_run_contract,
    load_run_contract,
)
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.models import BlindApplicationManifest, EvaluationManifest
from mv_law.repro.routing import (
    ModelRouteSpec,
    assign_windows,
    write_assignment_manifest,
)
from mv_law.repro.scoring import score_legacy_sealed_run

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY_ROOT / "data"
ADDITION = "Zusatz für diesen Lauf"


def _render(oracle_targets: bool) -> str:
    planner = ApplicationStep1Planner(runner=None, oracle_targets=oracle_targets)  # type: ignore[arg-type]
    return planner.prompts.render(
        "Step1_Plan.j2",
        allowed_types=[item.value for item in VisibleTargetSegmentType],
        oracle_targets=oracle_targets,
    )


def test_blind_planning_prompt_is_the_prompt_without_the_addition() -> None:
    blind, supplied = _render(False), _render(True)

    assert ADDITION not in blind and "reviewed_target_keys" not in blind
    start = supplied.index(ADDITION)
    end = supplied.index("Gib ausschließlich das strukturierte Output-Schema")
    assert supplied[:start] + supplied[end:] == blind
    assert "reviewed_target_keys" in supplied[start:end]


def test_configuration_allows_supplied_targets_only_for_the_model_executor() -> None:
    base = {
        "schema_version": "mv_law_reviewer_config_v1",
        "models": [{"alias": "m", "profile": "p"}],
    }
    assert ReviewerRunConfig.model_validate(base).information_condition == "blind"
    supplied = ReviewerRunConfig.model_validate(
        {**base, "information_condition": "oracle_targets"}
    )
    assert supplied.information_condition == "oracle_targets"
    for extra in (
        {"executor": "rule_applier"},
        {"plan_donor_seal_sha256": "a" * 64},
    ):
        with pytest.raises(ValueError, match="supplied targets"):
            ReviewerRunConfig.model_validate(
                {**base, "information_condition": "oracle_targets", **extra}
            )


class _RecordingModel:
    """Plans nothing and keeps every planning request."""

    def __init__(self) -> None:
        self.requests: dict[str, list[dict[str, str]]] = {}

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        assert kwargs["step_name"] == "step1_plan"
        self.requests[kwargs["logical_request_id"]] = kwargs["messages"]
        return Step1WirePlan(ops=[])


def _run(application_dir: Path, *, supplied: bool):
    manifest_path = DATA_DIR / "application.json"
    manifest = load_model(manifest_path, BlindApplicationManifest)
    window = min(
        (item for item in manifest.windows if len(item.source_units) >= 2),
        key=lambda item: (len(item.source_units), item.law, item.from_date),
    )
    targets = None
    if supplied:
        evaluation = load_model(DATA_DIR / "evaluation.json", EvaluationManifest)
        targets = {
            (w.law.lower(), w.from_date, w.to_date, unit.document_id, unit.unit_id): list(
                unit.expected_target_keys
            )
            for w in evaluation.windows
            for unit in w.source_units
        }
    models = (ModelRouteSpec(alias="mock", profile="mock-profile"),)
    assignments = assign_windows(
        windows=[window],
        manifest_path=manifest_path,
        blind_manifest_sha256=sha256_file(manifest_path),
        models=models,
    )
    application_dir.mkdir(parents=True)
    assignment_path = application_dir / "window_assignments.json"
    write_assignment_manifest(assignments, assignment_path)
    contract = build_run_contract(
        reviewer_config_path=REPOSITORY_ROOT / "configs" / "reviewer.toml",
        provider_profiles_path=REPOSITORY_ROOT / "configs" / "deepinfra.yaml",
        application_manifest_path=manifest_path,
        blind_input_closure_sha256="b" * 64,
        assignments=assignments,
        provider_locks={"mock": {"profile": "mock-profile"}},
        response_protocol="bounded_structured_16k_v1",
        scoring_protocol="legacy_v6_batch_attribution",
        jobs=1,
        plan_path_concurrency=1,
        information_condition="oracle_targets" if supplied else "blind",
    )
    initialize_or_verify_run_contract(application_dir=application_dir, contract=contract)
    model = _RecordingModel()
    asyncio.run(
        run_checkpointed_application(
            manifest_path=manifest_path,
            output_dir=application_dir,
            assignments=assignments,
            runners={"mock": model},
            contract_sha256=contract.contract_sha256,
            input_closure_sha256="b" * 64,
            jobs=1,
            plan_path_concurrency=1,
            oracle_targets=targets,
        )
    )
    return window, model, targets, assignment_path


@pytest.mark.slow
def test_supplied_targets_reach_the_planner_and_label_contract_seal_and_score(
    tmp_path: Path,
) -> None:
    blind_dir = tmp_path / "blind" / "application"
    _window, blind_model, _none, _path = _run(blind_dir, supplied=False)
    supplied_dir = tmp_path / "supplied" / "application"
    window, model, targets, assignment_path = _run(supplied_dir, supplied=True)

    # Blind: neither the instruction nor the planning context names a reviewed key.
    assert len(blind_model.requests) == len(window.source_units)
    for messages in blind_model.requests.values():
        assert all("reviewed_target_keys" not in m["content"] for m in messages)
        assert ADDITION not in messages[0]["content"]
    assert verify_application_seal(blind_dir).information_condition == "blind"

    # Supplied: every unit's planning request carries exactly its reviewed keys.
    assert set(model.requests) == set(blind_model.requests)
    for unit in window.source_units:
        (request_id,) = [
            key for key in model.requests if f":{unit.unit_id}:" in key
        ]
        system, user = model.requests[request_id]
        assert ADDITION in system["content"]
        payload = json.loads(user["content"])
        expected = targets[
            (window.law.lower(), window.from_date, window.to_date, unit.document_id, unit.unit_id)
        ]
        if expected:
            assert payload["target_context"]["reviewed_target_keys"] == expected
        else:
            assert "reviewed_target_keys" not in payload["target_context"]

    assert verify_application_seal(supplied_dir).information_condition == "oracle_targets"
    contract = load_run_contract(supplied_dir / "run_contract.json")
    assert contract.information_condition == "oracle_targets"
    assert (
        load_run_contract(blind_dir / "run_contract.json").contract_sha256
        != contract.contract_sha256
    )

    summary = score_legacy_sealed_run(
        application_run_dir=supplied_dir,
        application_manifest_path=DATA_DIR / "application.json",
        evaluation_manifest_path=DATA_DIR / "evaluation.json",
        assignment_manifest_path=assignment_path,
        output_dir=tmp_path / "supplied" / "score",
    )
    assert summary["information_condition"] == "oracle_targets"
    assert summary["unit_count"] == len(window.source_units)


def test_given_targets_check_needs_the_supplied_targets_condition() -> None:
    base = {
        "schema_version": "mv_law_reviewer_config_v1",
        "models": [{"alias": "m", "profile": "p"}],
    }
    assert ReviewerRunConfig.model_validate(base).given_targets_check == "off"
    supplied = {**base, "information_condition": "oracle_targets"}
    assert ReviewerRunConfig.model_validate(supplied).given_targets_check == "off"
    for value in ("record", "enforce"):
        config = ReviewerRunConfig.model_validate(
            {**supplied, "given_targets_check": value}
        )
        assert config.given_targets_check == value
        with pytest.raises(ValueError, match="given_targets_check"):
            ReviewerRunConfig.model_validate({**base, "given_targets_check": value})
    with pytest.raises(ValueError):
        ReviewerRunConfig.model_validate({**supplied, "given_targets_check": "always"})


class _Tree:
    """Stands in for a statute tree: the check only asks what changed."""

    def __init__(self, changes: dict[str, Any]) -> None:
        self._changes = changes

    def difference(self, _other: Any) -> dict[str, Any]:
        return dict(self._changes)

    def find(self, _key: str) -> None:
        return None


class _Unit:
    def __init__(self, *keys: str) -> None:
        self.expected_target_keys = list(keys)


def _outside(changes: dict[str, Any], *units: _Unit) -> list[str]:
    from mv_law.matcher_graph.application_provenance.canonical_tx_runner import (
        _nodes_changed_outside_given_targets,
    )

    return _nodes_changed_outside_given_targets(
        before=_Tree(changes),
        after=_Tree({}),
        source_units=list(units),  # type: ignore[arg-type]
    )


def test_only_direct_changes_outside_the_given_targets_are_reported() -> None:
    from mv_law.consolidated.elements import LawElementDifference as Change

    given = _Unit("Paragraph:77/Absatz:1", "Paragraph:77/Absatz:2")
    # The given nodes changed; their parent changed only through them.
    assert (
        _outside(
            {
                "Paragraph:77": Change.MODIFIED_INDIRECTLY,
                "Paragraph:77/Absatz:1": Change.MODIFIED_DIRECTLY,
                "Paragraph:77/Absatz:2": Change.ADDED,
            },
            given,
        )
        == []
    )
    # A changed, an added and a removed node outside the given ones.
    assert _outside(
        {
            "Paragraph:77/Absatz:1": Change.MODIFIED_DIRECTLY,
            "Paragraph:78": Change.MODIFIED_DIRECTLY,
            "Paragraph:79/Absatz:3": Change.ADDED,
            "Paragraph:80": Change.REMOVED,
            "Paragraph:81": Change.NO_CHANGE,
        },
        given,
    ) == ["Paragraph:78", "Paragraph:79/Absatz:3", "Paragraph:80"]
    # A given node that stays unchanged is not the business of this check.
    assert _outside({}, given) == []


def test_the_given_targets_of_all_units_of_a_transaction_count() -> None:
    from mv_law.consolidated.elements import LawElementDifference as Change

    changes = {
        "Paragraph:77/Absatz:1": Change.MODIFIED_DIRECTLY,
        "Paragraph:77/Absatz:2": Change.ADDED,
    }
    first, second = _Unit("Paragraph:77/Absatz:1"), _Unit("Paragraph:77/Absatz:2")
    assert _outside(changes, first) == ["Paragraph:77/Absatz:2"]
    assert _outside(changes, first, second) == []
    assert _outside(changes, _Unit()) == sorted(changes)


def test_keys_are_compared_like_in_the_scorer() -> None:
    from mv_law.consolidated.elements import LawElementDifference as Change

    # The statute tree names "aa)" a double letter, the reviewed diff a letter.
    changes = {"Paragraph:3/Nummer:1/Buchstabe:a/Doppelbuchstabe:aa": Change.MODIFIED_DIRECTLY}
    given = _Unit("Paragraph:3/Nummer:1/Buchstabe:a/Buchstabe:aa")
    assert _outside(changes, given) == []


def test_a_change_of_whitespace_alone_is_no_change() -> None:
    from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode, text_part
    from mv_law.matcher_graph.application_provenance.canonical_tx_runner import (
        _directly_changed_nodes,
        _nodes_changed_outside_given_targets,
    )

    def tree(title: str, first: str, second: str) -> CanonicalLawDocument:
        return CanonicalLawDocument(
            law="bgb",
            nodes=[
                CanonicalNode(
                    node_type="Paragraph",
                    identifier="1",
                    key="Paragraph:1",
                    title=title,
                    children=[
                        CanonicalNode(
                            node_type="Absatz",
                            identifier=number,
                            key=f"Paragraph:1/Absatz:{number}",
                            text=text,
                            own_text=text,
                            content=[text_part(text)],
                        )
                        for number, text in (("1", first), ("2", second))
                    ],
                )
            ],
        )

    before = tree("Straftaten gegen die\nsexuelle Selbstbestimmung", "one  two", "kept")
    # Only whitespace differs in the title and in the first paragraph.
    same = tree("Straftaten gegen die sexuelle Selbstbestimmung", "one two", "kept")
    assert _directly_changed_nodes(before, same) == set()
    # A word differs in the second paragraph.
    other = tree("Straftaten gegen die sexuelle Selbstbestimmung", "one two", "changed")
    assert _directly_changed_nodes(before, other) == {"Paragraph:1/Absatz:2"}
    assert _nodes_changed_outside_given_targets(
        before=before, after=other, source_units=[_Unit("Paragraph:1/Absatz:1")]  # type: ignore[list-item]
    ) == ["Paragraph:1/Absatz:2"]
    assert _nodes_changed_outside_given_targets(
        before=before, after=other, source_units=[_Unit("Paragraph:1/Absatz:2")]  # type: ignore[list-item]
    ) == []
    # A removed paragraph counts, whatever its text.
    shorter = tree("Straftaten gegen die sexuelle Selbstbestimmung", "one two", "kept")
    shorter.nodes[0].children.pop()
    assert _directly_changed_nodes(before, shorter) == {"Paragraph:1/Absatz:2"}


def test_recording_the_changes_of_transactions_is_off_by_default_and_allowed_in_a_blind_run() -> None:
    base = {
        "schema_version": "mv_law_reviewer_config_v1",
        "models": [{"alias": "m", "profile": "p"}],
    }
    assert ReviewerRunConfig.model_validate(base).record_transaction_changes is False
    assert ReviewerRunConfig.model_validate(
        {**base, "record_transaction_changes": True}
    ).record_transaction_changes is True
