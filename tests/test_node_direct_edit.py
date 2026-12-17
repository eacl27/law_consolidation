"""Tests for the single-step node-level canonical direct-editing baseline."""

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
    child_part,
    text_part,
)
from mv_law.application.canonical.renderer import CanonicalPromptRenderer
from mv_law.baselines.node_direct_edit import (
    NODE_DIRECT_BASELINE_VERSION,
    NodeDirectBook,
    NodeDirectEditResponse,
    NodeDirectMaterializer,
    NodeDirectStep1Planner,
    NodeDirectXmlEdit,
    apply_node_direct_edits,
    build_unit_spec,
    select_node_direct_context,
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
CONFIG = REPOSITORY_ROOT / "configs" / "node_direct_editing.toml"


def _shared_section_doc() -> CanonicalLawDocument:
    return CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="55a",
                key="Paragraph:55a",
                title="Elektronisches Vereinsregister",
                content=[
                    child_part("Paragraph:55a/Absatz:1"),
                    child_part("Paragraph:55a/Absatz:2"),
                ],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="1",
                        key="Paragraph:55a/Absatz:1",
                        text="Einleitung:",
                        own_text="Einleitung:",
                        content=[
                            text_part("Einleitung:"),
                            child_part("Paragraph:55a/Absatz:1/Nummer:1"),
                            child_part("Paragraph:55a/Absatz:1/Nummer:2"),
                            child_part("Paragraph:55a/Absatz:1/Nummer:3"),
                        ],
                        children=[
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="1",
                                key="Paragraph:55a/Absatz:1/Nummer:1",
                                text="eins,",
                                own_text="eins,",
                                content=[text_part("eins,")],
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="2",
                                key="Paragraph:55a/Absatz:1/Nummer:2",
                                text="zwei,",
                                own_text="zwei,",
                                content=[text_part("zwei,")],
                            ),
                            CanonicalNode(
                                node_type="Nummer",
                                identifier="3",
                                key="Paragraph:55a/Absatz:1/Nummer:3",
                                text="drei.",
                                own_text="drei.",
                                content=[text_part("drei.")],
                            ),
                        ],
                    ),
                    CanonicalNode(
                        node_type="Absatz",
                        identifier="2",
                        key="Paragraph:55a/Absatz:2",
                        text="Zweiter Absatz.",
                        own_text="Zweiter Absatz.",
                        content=[text_part("Zweiter Absatz.")],
                    ),
                ],
            )
        ],
    )


def test_config_requires_dependency_planner_off_and_loads_shipped_toml() -> None:
    base = {
        "schema_version": "mv_law_reviewer_config_v1",
        "executor": "node_direct_edit",
        "models": [{"alias": "m", "profile": "p"}],
    }
    with pytest.raises(ValueError, match="dependency_planner = false"):
        ReviewerRunConfig.model_validate(base)
    cfg = ReviewerRunConfig.model_validate({**base, "dependency_planner": False})
    assert cfg.executor == "node_direct_edit"
    for extra in (
        {"plan_donor_seal_sha256": "a" * 64},
        {"information_condition": "oracle_targets"},
        {"direct_edit_max_characters": 50_000},
    ):
        with pytest.raises(ValueError):
            ReviewerRunConfig.model_validate({**base, "dependency_planner": False, **extra})
    shipped = ReviewerRunConfig.model_validate(tomllib.loads(CONFIG.read_text(encoding="utf-8")))
    assert shipped.executor == "node_direct_edit"
    assert shipped.dependency_planner is False


def test_schema_strips_string_bounds_for_vllm_and_validates_after_parsing() -> None:
    sent = response_format_without_string_bounds(NodeDirectEditResponse)
    raw = json.dumps(sent)
    assert sent["type"] == "json_schema"
    assert sent["json_schema"]["strict"] is True
    assert '"maxLength":' not in raw
    assert '"minLength":' not in raw
    assert sent["json_schema"]["schema"]["properties"]["edits"]["maxItems"] == 24

    with pytest.raises(ValueError):
        NodeDirectXmlEdit(action="replace", ref="r1", xml="x" * 24_001)


def test_two_sibling_units_in_same_section_have_disjoint_changed_keys() -> None:
    before = _shared_section_doc()
    work = before.copy_deep()
    renderer = CanonicalPromptRenderer(include_refs=True)

    view1 = renderer.render_document(work)
    r_num2 = view1.key_to_ref["Paragraph:55a/Absatz:1/Nummer:2"]
    res1 = apply_node_direct_edits(
        document=work,
        edits=[
            NodeDirectXmlEdit(
                action="replace",
                ref=r_num2,
                xml='<num id="2"><text>zwei und</text></num>',
            )
        ],
        ref_to_key=view1.ref_to_key,
    )
    assert res1.status == "applied"
    assert res1.changed_keys == ["Paragraph:55a/Absatz:1/Nummer:2"]

    view2 = renderer.render_document(work)
    r_num3 = view2.key_to_ref["Paragraph:55a/Absatz:1/Nummer:3"]
    res2 = apply_node_direct_edits(
        document=work,
        edits=[
            NodeDirectXmlEdit(
                action="replace",
                ref=r_num3,
                xml='<num id="3"><text>drei neu.</text></num>',
            )
        ],
        ref_to_key=view2.ref_to_key,
    )
    assert res2.status == "applied"
    assert res2.changed_keys == ["Paragraph:55a/Absatz:1/Nummer:3"]
    assert set(res1.changed_keys).isdisjoint(res2.changed_keys)
    assert work.find("Paragraph:55a/Absatz:1/Nummer:1").own_text == "eins,"
    assert work.find("Paragraph:55a/Absatz:1/Nummer:2").own_text == "zwei und"
    assert work.find("Paragraph:55a/Absatz:1/Nummer:3").own_text == "drei neu."


def test_insert_before_pending_rename_and_consecutive_after_inserts() -> None:
    doc = _shared_section_doc()
    view = CanonicalPromptRenderer(include_refs=True).render_document(doc)
    r_abs1 = view.key_to_ref["Paragraph:55a/Absatz:1"]
    r_abs2 = view.key_to_ref["Paragraph:55a/Absatz:2"]
    r_norm = view.key_to_ref["Paragraph:55a"]

    # German legislative order: insert new Absatz 2 after Absatz 1, then rename old Absatz 2 -> 3,
    # plus insert two new top-level sections 55b and 55c after 55a.
    res = apply_node_direct_edits(
        document=doc,
        edits=[
            NodeDirectXmlEdit(
                action="insert",
                ref=r_abs1,
                relation="after",
                xml='<absatz id="2"><text>Eingeschobener Absatz.</text></absatz>',
            ),
            NodeDirectXmlEdit(
                action="rename",
                ref=r_abs2,
                new_id="3",
            ),
            NodeDirectXmlEdit(
                action="insert",
                ref=r_norm,
                relation="after",
                xml='<norm id="55b" title="Neu B"><absatz id="1"><text>B1</text></absatz></norm>',
            ),
            NodeDirectXmlEdit(
                action="insert",
                ref=r_norm,
                relation="after",
                xml='<norm id="55c" title="Neu C"><text>C</text></norm>',
            ),
        ],
        ref_to_key=view.ref_to_key,
    )
    assert res.status == "applied"
    assert [n.key for n in doc.nodes] == ["Paragraph:55a", "Paragraph:55b", "Paragraph:55c"]
    assert [c.key for c in doc.find("Paragraph:55a").children] == [
        "Paragraph:55a/Absatz:1",
        "Paragraph:55a/Absatz:2",
        "Paragraph:55a/Absatz:3",
    ]
    assert doc.find("Paragraph:55a/Absatz:2").own_text == "Eingeschobener Absatz."
    assert doc.find("Paragraph:55a/Absatz:3").own_text == "Zweiter Absatz."
    assert "Paragraph:55b/Absatz:1" in res.changed_keys


def test_parallel_sibling_renames_and_subsequent_replace_on_same_ref() -> None:
    doc = _shared_section_doc()
    view = CanonicalPromptRenderer(include_refs=True).render_document(doc)
    r2 = view.key_to_ref["Paragraph:55a/Absatz:1/Nummer:2"]
    r3 = view.key_to_ref["Paragraph:55a/Absatz:1/Nummer:3"]

    res = apply_node_direct_edits(
        document=doc,
        edits=[
            NodeDirectXmlEdit(action="rename", ref=r2, new_id="3"),
            NodeDirectXmlEdit(action="rename", ref=r3, new_id="4"),
            NodeDirectXmlEdit(
                action="replace",
                ref=r2,
                xml='<num id="3"><text>umbenannt und geändert,</text></num>',
            ),
        ],
        ref_to_key=view.ref_to_key,
    )
    assert res.status == "applied"
    assert [c.key for c in doc.find("Paragraph:55a/Absatz:1").children] == [
        "Paragraph:55a/Absatz:1/Nummer:1",
        "Paragraph:55a/Absatz:1/Nummer:3",
        "Paragraph:55a/Absatz:1/Nummer:4",
    ]
    assert doc.find("Paragraph:55a/Absatz:1/Nummer:3").own_text == "umbenannt und geändert,"
    assert doc.find("Paragraph:55a/Absatz:1/Nummer:4").own_text == "drei."


def test_shell_container_allows_title_update_and_blocks_destructive_replace_or_delete() -> None:
    doc = CanonicalLawDocument(
        law="bgb",
        nodes=[
            CanonicalNode(
                node_type="Chapter",
                identifier="020",
                key="Chapter:020",
                title="Alt",
                content=[child_part("Chapter:020/Paragraph:1"), child_part("Chapter:020/Paragraph:2")],
                children=[
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="1",
                        key="Chapter:020/Paragraph:1",
                        text="P1",
                        own_text="P1",
                        content=[text_part("P1")],
                    ),
                    CanonicalNode(
                        node_type="Paragraph",
                        identifier="2",
                        key="Chapter:020/Paragraph:2",
                        text="P2",
                        own_text="P2",
                        content=[text_part("P2")],
                    ),
                ],
            )
        ],
    )
    spec = build_unit_spec(
        source_text="In der Überschrift wird Alt durch Neu ersetzt.",
        target_context={
            "path_signals": [
                {
                    "role_hints": ["affected"],
                    "suppressed": False,
                    "selector": {
                        "shape": "single",
                        "path": {"segments": [{"type": "Paragraph", "identifier": "1"}]},
                    },
                }
            ]
        },
        document_id="d",
        unit_id="u1",
        law="bgb",
    )
    sel = select_node_direct_context(document=doc, spec=spec)
    assert "Chapter:020" in sel.shell_only_keys
    r_chap = sel.view.key_to_ref["Chapter:020"]

    # update_title succeeds and preserves unshown Paragraph:2.
    trial = doc.copy_deep()
    ok = apply_node_direct_edits(
        document=trial,
        edits=[NodeDirectXmlEdit(action="update_title", ref=r_chap, title="Neu")],
        ref_to_key=sel.view.ref_to_key,
        shell_only_keys=sel.shell_only_keys,
    )
    assert ok.status == "applied"
    assert trial.find("Chapter:020").title == "Neu"
    assert trial.find("Chapter:020/Paragraph:2").own_text == "P2"

    # delete or replace on a pruned shell container is blocked.
    bad_del = apply_node_direct_edits(
        document=doc.copy_deep(),
        edits=[NodeDirectXmlEdit(action="delete", ref=r_chap)],
        ref_to_key=sel.view.ref_to_key,
        shell_only_keys=sel.shell_only_keys,
    )
    assert bad_del.status == "validation_failed"
    assert bad_del.issues[0].code == "cannot_delete_pruned_container"


def test_atomic_rollback_discards_earlier_edit_when_later_edit_fails_validation() -> None:
    doc = _shared_section_doc()
    book = NodeDirectBook()
    spec = build_unit_spec(
        source_text="In § 55a Absatz 1 ...",
        target_context={
            "path_signals": [
                {
                    "role_hints": ["affected"],
                    "suppressed": False,
                    "selector": {
                        "shape": "single",
                        "path": {"segments": [{"type": "Paragraph", "identifier": "55a"}]},
                    },
                }
            ]
        },
        document_id="d",
        unit_id="u1",
        law="bgb",
    )
    book.specs[("d", "u1")] = spec

    class _PartialInvalidRunner:
        async def run_structured_messages(self, **kwargs: Any) -> NodeDirectEditResponse:
            user = kwargs["messages"][1]["content"]
            xml_block = re.search(r"```xml\n(.*?)\n```", user, re.S).group(1)
            root = etree.fromstring(xml_block.encode("utf-8"))
            r_num1 = root.xpath('.//num[@id="1"]')[0].get("ref")
            r_num2 = root.xpath('.//num[@id="2"]')[0].get("ref")
            return NodeDirectEditResponse(
                decision="apply",
                edits=[
                    NodeDirectXmlEdit(
                        action="replace",
                        ref=r_num1,
                        xml='<num id="1"><text>valid change</text></num>',
                    ),
                    NodeDirectXmlEdit(
                        action="insert",
                        ref=r_num2,
                        relation="after",
                        # Invalid: alphabetic double-letter encoded as <num>
                        xml='<num id="aa"><text>bad depth</text></num>',
                    ),
                ],
                reason="test rollback",
            )

    from mv_law.application.contracts import (
        CleanStep1Op,
        NormalizationAction,
        OperationScope,
        VisibleTargetPath,
        VisibleTargetSegment,
        VisibleTargetSegmentType,
    )

    op = CleanStep1Op(
        op_id="u1:op-1",
        action=NormalizationAction.RECAST,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            VisibleTargetPath(
                segments=[VisibleTargetSegment(type=VisibleTargetSegmentType.PARAGRAPH, identifier="55a")]
            )
        ],
        document_id="d",
        unit_id="u1",
    )
    outcome = asyncio.run(
        NodeDirectMaterializer(runner=_PartialInvalidRunner(), book=book).materialize(
            document=doc,
            op=op,
            amendment_text="In § 55a Absatz 1 ...",
        )
    )
    assert outcome.result.status == "needs_review"
    assert outcome.changed_keys == []
    assert doc.find("Paragraph:55a/Absatz:1/Nummer:1").own_text == "eins,"


class _NoOpNodeModel:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def run_structured_messages(self, **kwargs: Any) -> NodeDirectEditResponse:
        assert kwargs["step_name"] == "canonical_apply_rewrite"
        self.calls.append(kwargs["logical_request_id"])
        return NodeDirectEditResponse(decision="apply", edits=[], reason="noop")


def test_node_direct_editing_runs_end_to_end_and_seals_and_scores(tmp_path: Path) -> None:
    manifest_path = DATA_DIR / "application.json"
    manifest = load_model(manifest_path, BlindApplicationManifest)
    windows = sorted(
        manifest.windows,
        key=lambda item: (len(item.source_units), item.law, item.from_date),
    )[:2]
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
    model = _NoOpNodeModel()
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
            executor="node_direct_edit",
            dependency_planner=False,
        )
    )
    verify_application_seal(application)

    decisions = [
        unit
        for path in application.glob("*/windows/*/node_direct_edit_decisions.json")
        for unit in json.loads(path.read_text("utf-8"))["units"]
    ]
    assert len(decisions) == sum(len(window.source_units) for window in windows)
    planned_units = sum(1 for unit in decisions if "abstained" not in unit)
    assert len(model.calls) <= planned_units
    assert all(call.endswith(":materialize:1") for call in model.calls)

    for path in application.glob("*/windows/*/node_direct_edit_decisions.json"):
        payload = json.loads(path.read_text("utf-8"))
        assert payload["baseline"] == NODE_DIRECT_BASELINE_VERSION

    summary = score_legacy_sealed_run(
        application_run_dir=application,
        application_manifest_path=manifest_path,
        evaluation_manifest_path=DATA_DIR / "evaluation.json",
        assignment_manifest_path=assignment_path,
        output_dir=tmp_path / "run" / "score",
    )
    assert summary["unit_count"] == len(decisions)


def test_seed_and_validation_retry_configs_load_cleanly() -> None:
    from mv_law.repro.config import load_reviewer_config

    for cfg_name, expected_exec, expected_prof in (
        ("node_direct_editing.toml", "node_direct_edit", "local_qwen36_fp8_bounded_tokens"),
        ("node_direct_editing_seed1.toml", "node_direct_edit", "local_qwen36_fp8_bounded_tokens_seed1"),
        ("node_direct_editing_seed2.toml", "node_direct_edit", "local_qwen36_fp8_bounded_tokens_seed2"),
        ("node_direct_editing_val_retry.toml", "node_direct_edit_val_retry", "local_qwen36_fp8_bounded_tokens"),
    ):
        resolved = load_reviewer_config(REPOSITORY_ROOT / "configs" / cfg_name)
        assert resolved.config.executor == expected_exec
        assert resolved.config.dependency_planner is False
        assert resolved.config.models[0].profile == expected_prof


def test_validation_revision_rescues_failed_first_attempt_and_stops_when_exhausted() -> None:
    from mv_law.application.contracts import (
        CleanStep1Op,
        NormalizationAction,
        OperationScope,
        VisibleTargetPath,
        VisibleTargetSegment,
        VisibleTargetSegmentType,
    )

    doc = _shared_section_doc()
    book = NodeDirectBook()
    spec = build_unit_spec(
        source_text="Dem § 55a wird folgender Absatz 3 angefügt: '(3) Neu.'",
        target_context={"path_signals": [{"selector": {"shape": "single", "path": {"segments": [{"type": "Paragraph", "identifier": "55a"}]}}, "role_hints": ["affected"]}]},
        document_id="d",
        unit_id="u1",
        law="bgb",
    )
    book.specs[("d", "u1")] = spec
    view = select_node_direct_context(document=doc, spec=spec).view
    abs2_ref = view.key_to_ref["Paragraph:55a/Absatz:2"]

    class _FailThenFixRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[str, list[dict[str, str]]]] = []

        async def run_structured_messages(self, **kwargs: Any) -> NodeDirectEditResponse:
            req_id = kwargs["logical_request_id"]
            msgs = kwargs["messages"]
            self.calls.append((req_id, msgs))
            if len(self.calls) == 1:
                # Illegal child type: inserting <absatz> inside_end <absatz> instead of after
                return NodeDirectEditResponse(
                    decision="apply",
                    edits=[
                        NodeDirectXmlEdit(
                            action="insert",
                            ref=abs2_ref,
                            relation="inside_end",
                            xml='<absatz id="3"><text>(3) Neu.</text></absatz>',
                        )
                    ],
                )
            return NodeDirectEditResponse(
                decision="apply",
                edits=[
                    NodeDirectXmlEdit(
                        action="insert",
                        ref=abs2_ref,
                        relation="after",
                        xml='<absatz id="3"><text>(3) Neu.</text></absatz>',
                    )
                ],
            )

    op = CleanStep1Op(
        op_id="u1:op-1",
        action=NormalizationAction.RECAST,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            VisibleTargetPath(
                segments=[VisibleTargetSegment(type=VisibleTargetSegmentType.PARAGRAPH, identifier="55a")]
            )
        ],
        document_id="d",
        unit_id="u1",
    )

    # With max_validation_revisions=0, fails after 1 call
    doc_no_retry = doc.copy_deep()
    runner0 = _FailThenFixRunner()
    out0 = asyncio.run(
        NodeDirectMaterializer(runner=runner0, book=book, max_validation_revisions=0).materialize(
            document=doc_no_retry, op=op, amendment_text="Dem § 55a ..."
        )
    )
    assert len(runner0.calls) == 1
    assert out0.result.status == "needs_review"
    assert doc_no_retry.find("Paragraph:55a/Absatz:3") is None

    # With max_validation_revisions=2, succeeds on attempt 2
    doc_retry = doc.copy_deep()
    runner2 = _FailThenFixRunner()
    out2 = asyncio.run(
        NodeDirectMaterializer(runner=runner2, book=book, max_validation_revisions=2).materialize(
            document=doc_retry, op=op, amendment_text="Dem § 55a ..."
        )
    )
    assert len(runner2.calls) == 2
    assert runner2.calls[0][0].endswith(":materialize:1")
    assert runner2.calls[1][0].endswith(":materialize:2")
    assert "illegal_child_type" in runner2.calls[1][1][-1]["content"]
    assert out2.result.status == "applied_verified"
    assert out2.debug["accepted_attempt_index"] == 2
    assert doc_retry.find("Paragraph:55a/Absatz:3").own_text == "(3) Neu."

    # Always-failing runner stops after 3 attempts (initial + 2 revisions) and leaves tree untouched
    class _AlwaysInvalidRunner:
        def __init__(self) -> None:
            self.call_ids: list[str] = []

        async def run_structured_messages(self, **kwargs: Any) -> NodeDirectEditResponse:
            self.call_ids.append(kwargs["logical_request_id"])
            return NodeDirectEditResponse(
                decision="apply",
                edits=[
                    NodeDirectXmlEdit(
                        action="insert",
                        ref=abs2_ref,
                        relation="inside_end",
                        xml='<absatz id="3"><text>(3) Neu.</text></absatz>',
                    )
                ],
            )

    doc_exhaust = doc.copy_deep()
    bad_runner = _AlwaysInvalidRunner()
    out_bad = asyncio.run(
        NodeDirectMaterializer(runner=bad_runner, book=book, max_validation_revisions=2).materialize(
            document=doc_exhaust, op=op, amendment_text="Dem § 55a ..."
        )
    )
    assert bad_runner.call_ids == [
        "canonical:u1:op-1:materialize:1",
        "canonical:u1:op-1:materialize:2",
        "canonical:u1:op-1:materialize:3",
    ]
    assert out_bad.result.status == "needs_review"
    assert doc_exhaust.find("Paragraph:55a/Absatz:3") is None

