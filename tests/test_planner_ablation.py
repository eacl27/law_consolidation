"""The planner ablation: no grouping of operations, plans reused from a donor."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from mv_law.application.canonical.models import (
    CanonicalLawDocument,
    CanonicalNode,
    child_part,
    text_part,
)
from mv_law.application.contracts import (
    CleanStep1Op,
    InsertAnchor,
    NormalizationAction,
    OperationScope,
    Step1WirePlan,
    VisibleTargetPath,
    VisibleTargetSegment,
    VisibleTargetSegmentType,
)
from mv_law.llm import LLMStructuredResponseError
from mv_law.matcher_graph.application_provenance.canonical_tx_runner import (
    _canonical_transaction_batches,
    _CanonicalOpRecord,
)
from mv_law.repro.checkpoint import run_checkpointed_application
from mv_law.repro.config import ReviewerRunConfig
from mv_law.repro.contract import build_run_contract, initialize_or_verify_run_contract
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.models import BlindApplicationManifest
from mv_law.repro.plan_donor import (
    PLAN_DONOR_DIR_ENV,
    DonorPlanRunner,
    PlanDonor,
    PlanDonorError,
)
from mv_law.repro.routing import (
    ModelRouteSpec,
    assign_windows,
    write_assignment_manifest,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY_ROOT / "data"


def _path(*segments: tuple[VisibleTargetSegmentType, str]) -> VisibleTargetPath:
    return VisibleTargetPath(
        segments=[
            VisibleTargetSegment(type=kind, identifier=identifier)
            for kind, identifier in segments
        ]
    )


def _one_paragraph(absatz: str) -> CanonicalLawDocument:
    return CanonicalLawDocument(
        law="ao",
        nodes=[
            CanonicalNode(
                node_type="Paragraph",
                identifier="93",
                key="Paragraph:93",
                content=[child_part(f"Paragraph:93/Absatz:{absatz}")],
                children=[
                    CanonicalNode(
                        node_type="Absatz",
                        identifier=absatz,
                        key=f"Paragraph:93/Absatz:{absatz}",
                        content=[text_part("old")],
                    )
                ],
            )
        ],
    )


def _records(ops: list[CleanStep1Op]) -> list[_CanonicalOpRecord]:
    return [
        _CanonicalOpRecord(op=op, source_key=("doc", op.op_id), preferred_target_keys=[])
        for op in ops
    ]


def test_planner_off_does_not_group_updates_of_one_node() -> None:
    target = _path(
        (VisibleTargetSegmentType.PARAGRAPH, "93"),
        (VisibleTargetSegmentType.ABSATZ, "8"),
    )
    ops = [
        CleanStep1Op(
            op_id=f"op-{index}",
            action=NormalizationAction.UPDATE,
            affected_targets=[target],
        )
        for index in (1, 2)
    ]
    grouped = _canonical_transaction_batches(
        document=_one_paragraph("8"),
        op_records=_records(ops),
    )
    separate = _canonical_transaction_batches(
        document=_one_paragraph("8"),
        op_records=_records(ops),
        dependency_planner=False,
    )

    assert [[op.op_id for op in batch.ops] for batch in grouped] == [["op-1", "op-2"]]
    assert [[op.op_id for op in batch.ops] for batch in separate] == [
        ["op-1"],
        ["op-2"],
    ]
    assert all(batch.dependency_reasons == () for batch in separate)
    assert {batch.transaction_kind for batch in separate} == {"replace_node"}
    assert {batch.rewrite_root_key for batch in separate} == {"Paragraph:93/Absatz:8"}


def test_planner_off_keeps_the_order_of_the_operations() -> None:
    def add(op_id: str, new: str, after: str) -> CleanStep1Op:
        return CleanStep1Op(
            op_id=op_id,
            action=NormalizationAction.ADD,
            scope=OperationScope.STRUCTURE,
            result_targets=[
                _path(
                    (VisibleTargetSegmentType.PARAGRAPH, "93"),
                    (VisibleTargetSegmentType.ABSATZ, new),
                )
            ],
            insert_anchor=InsertAnchor(
                target=_path(
                    (VisibleTargetSegmentType.PARAGRAPH, "93"),
                    (VisibleTargetSegmentType.ABSATZ, after),
                ),
                relation="after",
            ),
        )

    # The second insertion is anchored at the node the first one creates; the
    # planner therefore puts both into one transaction.
    ops = [add("op-1", "2", "1"), add("op-2", "3", "2")]
    planned = _canonical_transaction_batches(
        document=_one_paragraph("1"),
        op_records=_records(ops),
    )
    unplanned = _canonical_transaction_batches(
        document=_one_paragraph("1"),
        op_records=_records(ops),
        dependency_planner=False,
    )

    assert [[op.op_id for op in batch.ops] for batch in planned] == [["op-1", "op-2"]]
    assert planned[0].transaction_kind == "edit_children"
    assert [[op.op_id for op in batch.ops] for batch in unplanned] == [
        ["op-1"],
        ["op-2"],
    ]
    assert all(batch.dependencies == () for batch in unplanned)


def test_configuration_binds_the_ablation_switches() -> None:
    base = {
        "schema_version": "mv_law_reviewer_config_v1",
        "models": [{"alias": "m", "profile": "p"}],
    }
    default = ReviewerRunConfig.model_validate(base)
    assert default.dependency_planner is True
    assert default.plan_donor_seal_sha256 is None
    ablation = ReviewerRunConfig.model_validate(
        {**base, "dependency_planner": False, "plan_donor_seal_sha256": "a" * 64}
    )
    assert ablation.dependency_planner is False
    with pytest.raises(ValueError, match="plan donor"):
        ReviewerRunConfig.model_validate(
            {**base, "executor": "rule_applier", "plan_donor_seal_sha256": "a" * 64}
        )
    with pytest.raises(ValueError):
        ReviewerRunConfig.model_validate({**base, "plan_donor_seal_sha256": "short"})


class _PlanningModel:
    """Plans nothing; fails for one chosen unit as a model would."""

    def __init__(self, *, failing_request: str | None = None) -> None:
        self.failing_request = failing_request
        self.plan_requests: list[str] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        assert kwargs["step_name"] == "step1_plan"
        self.plan_requests.append(kwargs["logical_request_id"])
        if kwargs["logical_request_id"] == self.failing_request:
            raise LLMStructuredResponseError("the plan was not valid JSON")
        return Step1WirePlan(ops=[])


class _NoPlanning:
    async def run_structured_messages(self, **kwargs: Any) -> Any:
        raise AssertionError(f"unexpected model call: {kwargs.get('step_name')}")


def _run(
    application_dir: Path,
    *,
    runner: Any,
    plan_runner: Any | None = None,
    run_notes: Any | None = None,
    dependency_planner: bool = True,
):
    manifest_path = DATA_DIR / "application.json"
    manifest = load_model(manifest_path, BlindApplicationManifest)
    window = min(
        (item for item in manifest.windows if len(item.source_units) >= 2),
        key=lambda item: (len(item.source_units), item.law, item.from_date),
    )
    models = (ModelRouteSpec(alias="mock", profile="mock-profile"),)
    assignments = assign_windows(
        windows=[window],
        manifest_path=manifest_path,
        blind_manifest_sha256=sha256_file(manifest_path),
        models=models,
    )
    application_dir.mkdir(parents=True)
    write_assignment_manifest(assignments, application_dir / "window_assignments.json")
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
    )
    initialize_or_verify_run_contract(application_dir=application_dir, contract=contract)
    asyncio.run(
        run_checkpointed_application(
            manifest_path=manifest_path,
            output_dir=application_dir,
            assignments=assignments,
            runners={"mock": runner},
            contract_sha256=contract.contract_sha256,
            input_closure_sha256="b" * 64,
            jobs=1,
            plan_path_concurrency=1,
            dependency_planner=dependency_planner,
            plan_runner=plan_runner,
            run_notes=run_notes,
        )
    )
    return window


def _statuses(application_dir: Path) -> list[tuple[str, str, str | None]]:
    return [
        (trace["unit_id"], trace["status"], trace.get("status_reason"))
        for path in application_dir.glob("*/windows/*/application_provenance_report.json")
        for window in json.loads(path.read_text("utf-8"))["windows"]
        for trace in window["path_traces"]
    ]


@pytest.mark.slow
def test_plans_of_a_sealed_donor_are_reused_without_a_planning_call(
    tmp_path: Path,
) -> None:
    donor_dir = tmp_path / "donor" / "application"
    probe = _PlanningModel()
    window = _run(donor_dir, runner=probe)
    failing = probe.plan_requests[0]

    # A second donor in which the model fails to plan the first unit.
    failing_dir = tmp_path / "failing" / "application"
    _run(failing_dir, runner=_PlanningModel(failing_request=failing))
    seal_sha256 = sha256_file(failing_dir / "run_seal.json")

    donor = PlanDonor.load(
        expected_seal_sha256=seal_sha256,
        environ={PLAN_DONOR_DIR_ENV: str(failing_dir)},
    )
    assert len(donor) == len(window.source_units)

    reuse_dir = tmp_path / "reuse" / "application"
    _run(
        reuse_dir,
        runner=_NoPlanning(),
        plan_runner=DonorPlanRunner(donor),
        run_notes=donor.summary,
        dependency_planner=False,
    )

    assert _statuses(reuse_dir) == _statuses(failing_dir)
    assert any(status == "planning_failed" for _unit, status, _reason in _statuses(reuse_dir))
    notes = json.loads((reuse_dir / "run_notes.json").read_text("utf-8"))
    assert notes["donor_seal_sha256"] == seal_sha256
    assert notes["replayed"] == len(window.source_units)
    assert notes["replayed_structured_errors"] == 1
    # The reusing run made no planning call, so its journal holds no plan.
    assert not list((reuse_dir / "responses").rglob("*.json"))


@pytest.mark.slow
def test_plan_donor_fails_closed(tmp_path: Path) -> None:
    donor_dir = tmp_path / "donor" / "application"
    probe = _PlanningModel()
    _run(donor_dir, runner=probe)
    environ = {PLAN_DONOR_DIR_ENV: str(donor_dir)}
    seal_sha256 = sha256_file(donor_dir / "run_seal.json")

    with pytest.raises(PlanDonorError, match=PLAN_DONOR_DIR_ENV):
        PlanDonor.load(expected_seal_sha256=seal_sha256, environ={})
    with pytest.raises(PlanDonorError, match="seal differs"):
        PlanDonor.load(expected_seal_sha256="0" * 64, environ=environ)

    donor = PlanDonor.load(expected_seal_sha256=seal_sha256, environ=environ)
    entry = next(iter((donor_dir / "responses").rglob("*.json")))
    request = json.loads(entry.read_text("utf-8"))["request"]
    arguments = {
        "step_name": "step1_plan",
        "prompt_name": request["prompt_name"],
        "prompt_version": request["prompt_version"],
        "messages": request["messages"],
        "output_type": Step1WirePlan,
        "logical_request_id": request["logical_request_id"],
    }
    assert donor.answer(**arguments) == Step1WirePlan(ops=[])
    changed = [dict(message) for message in request["messages"]]
    changed[-1]["content"] += " "
    with pytest.raises(PlanDonorError, match="differs from the donor"):
        donor.answer(**{**arguments, "messages": changed})
    with pytest.raises(PlanDonorError, match="no outcome"):
        donor.answer(**{**arguments, "logical_request_id": "unknown"})
    with pytest.raises(PlanDonorError, match="planning requests only"):
        donor.answer(**{**arguments, "step_name": "canonical_apply_rewrite"})

    # A donor that is not sealed is refused.
    (donor_dir / "run_seal.json").unlink()
    with pytest.raises(PlanDonorError, match="not a sealed"):
        PlanDonor.load(expected_seal_sha256=seal_sha256, environ=environ)
