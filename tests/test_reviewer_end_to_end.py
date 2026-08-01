from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from mv_law.application.contracts import Step1WirePlan
from mv_law.repro.checkpoint import (
    run_checkpointed_application,
    verify_application_seal,
)
from mv_law.repro.contract import (
    build_run_contract,
    initialize_or_verify_run_contract,
)
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.models import BlindApplicationManifest
from mv_law.repro.routing import (
    ModelRouteSpec,
    assign_windows,
    write_assignment_manifest,
)
from mv_law.repro.scoring import (
    score_legacy_sealed_run,
    verify_legacy_score,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
REPOSITORY_ROOT = DATA_DIR.parent


class _EmptyPlanRunner:
    """A deterministic no-mutation model used only for an offline wiring test."""

    def __init__(self) -> None:
        self.calls = 0

    async def run_structured_messages(self, **kwargs):
        self.calls += 1
        assert kwargs["output_type"] is Step1WirePlan
        return Step1WirePlan(ops=[])


@pytest.mark.slow
def test_mock_application_seals_before_withheld_legacy_scoring(
    tmp_path: Path,
) -> None:
    application_manifest_path = DATA_DIR / "application.json"
    manifest = load_model(
        application_manifest_path,
        BlindApplicationManifest,
    )
    window = min(
        manifest.windows,
        key=lambda item: (
            len(item.source_units),
            item.law,
            item.from_date,
            item.to_date,
        ),
    )
    models = (
        ModelRouteSpec(
            alias="mock",
            profile="mock-profile",
            max_parallel_requests=1,
        ),
    )
    assignments = assign_windows(
        windows=[window],
        manifest_path=application_manifest_path,
        blind_manifest_sha256=sha256_file(application_manifest_path),
        models=models,
    )
    application_dir = tmp_path / "application"
    application_dir.mkdir()
    assignment_path = application_dir / "window_assignments.json"
    write_assignment_manifest(assignments, assignment_path)
    contract = build_run_contract(
        reviewer_config_path=REPOSITORY_ROOT / "configs" / "reviewer.toml",
        provider_profiles_path=REPOSITORY_ROOT / "configs" / "deepinfra.yaml",
        application_manifest_path=application_manifest_path,
        blind_input_closure_sha256="b" * 64,
        assignments=assignments,
        provider_locks={"mock": {"profile": "mock-profile"}},
        response_protocol="bounded_structured_16k_v1",
        scoring_protocol="legacy_v6_batch_attribution",
        jobs=1,
        plan_path_concurrency=1,
    )
    initialize_or_verify_run_contract(
        application_dir=application_dir,
        contract=contract,
    )
    runner = _EmptyPlanRunner()

    seal = asyncio.run(
        run_checkpointed_application(
            manifest_path=application_manifest_path,
            output_dir=application_dir,
            assignments=assignments,
            runners={"mock": runner},
            contract_sha256=contract.contract_sha256,
            input_closure_sha256="b" * 64,
            jobs=1,
            plan_path_concurrency=1,
        )
    )

    assert seal.information_condition == "blind"
    assert verify_application_seal(application_dir) == seal
    assert runner.calls == len(window.source_units)

    seal_path = application_dir / "run_seal.json"
    original_seal = seal_path.read_text(encoding="utf-8")
    incomplete_seal = json.loads(original_seal)
    incomplete_seal["application_reports"] = {}
    incomplete_seal["application_report_sha256"] = {}
    seal_path.write_text(
        json.dumps(incomplete_seal, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="report mapping changed"):
        verify_application_seal(application_dir)
    seal_path.write_text(original_seal, encoding="utf-8")

    unexpected = application_dir / "unexpected-after-seal.txt"
    unexpected.write_text("not sealed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="artifact inventory changed"):
        verify_application_seal(application_dir)
    unexpected.unlink()

    nested_reserved = application_dir / "nested" / "run_seal.json"
    nested_reserved.parent.mkdir()
    nested_reserved.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="artifact inventory changed"):
        verify_application_seal(application_dir)
    nested_reserved.unlink()
    nested_reserved.parent.rmdir()

    score_dir = tmp_path / "score"
    summary = score_legacy_sealed_run(
        application_run_dir=application_dir,
        application_manifest_path=application_manifest_path,
        evaluation_manifest_path=DATA_DIR / "evaluation.json",
        assignment_manifest_path=assignment_path,
        output_dir=score_dir,
    )

    assert summary["seal_verified_before_scoring"] is True
    assert summary["scoring_protocol"] == "legacy_v6_batch_attribution"
    assert summary["window_count"] == 1
    assert summary["unit_count"] == len(window.source_units)
    assert verify_legacy_score(score_dir) == summary

    nested_score_marker = score_dir / "nested" / "score_completion.json"
    nested_score_marker.parent.mkdir()
    nested_score_marker.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="artifacts changed"):
        verify_legacy_score(score_dir)
    nested_score_marker.unlink()
    nested_score_marker.parent.rmdir()

    changed_evaluation = tmp_path / "changed-evaluation.json"
    changed_payload = json.loads(
        (DATA_DIR / "evaluation.json").read_text(encoding="utf-8")
    )
    changed_payload["description"] = "changed valid evaluation manifest"
    changed_evaluation.write_text(
        json.dumps(changed_payload, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="retained closure"):
        score_legacy_sealed_run(
            application_run_dir=application_dir,
            application_manifest_path=application_manifest_path,
            evaluation_manifest_path=changed_evaluation,
            assignment_manifest_path=assignment_path,
            output_dir=tmp_path / "changed-score",
        )

    different_assignments = assign_windows(
        windows=[window],
        manifest_path=application_manifest_path,
        blind_manifest_sha256=sha256_file(application_manifest_path),
        models=(
            ModelRouteSpec(
                alias="different",
                profile="different-profile",
                max_parallel_requests=1,
            ),
        ),
    )
    different_assignment_path = tmp_path / "different-assignments.json"
    write_assignment_manifest(different_assignments, different_assignment_path)
    with pytest.raises(RuntimeError, match="sealed run contract"):
        score_legacy_sealed_run(
            application_run_dir=application_dir,
            application_manifest_path=application_manifest_path,
            evaluation_manifest_path=DATA_DIR / "evaluation.json",
            assignment_manifest_path=different_assignment_path,
            output_dir=tmp_path / "different-assignment-score",
        )

    # Both completed phases are idempotent and require no additional model call.
    asyncio.run(
        run_checkpointed_application(
            manifest_path=application_manifest_path,
            output_dir=application_dir,
            assignments=assignments,
            runners={"mock": runner},
            contract_sha256=contract.contract_sha256,
            input_closure_sha256="b" * 64,
            jobs=1,
            plan_path_concurrency=1,
        )
    )
    assert runner.calls == len(window.source_units)
    assert (
        score_legacy_sealed_run(
            application_run_dir=application_dir,
            application_manifest_path=application_manifest_path,
            evaluation_manifest_path=DATA_DIR / "evaluation.json",
            assignment_manifest_path=assignment_path,
            output_dir=score_dir,
        )
        == summary
    )


def test_scoring_cannot_open_evaluation_before_a_valid_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation = (DATA_DIR / "evaluation.json").resolve()
    original_read_text = Path.read_text
    evaluation_opened = False

    def guarded_read_text(path: Path, *args, **kwargs):
        nonlocal evaluation_opened
        if path.resolve() == evaluation:
            evaluation_opened = True
            raise AssertionError("evaluation opened before application seal")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    with pytest.raises(FileNotFoundError):
        score_legacy_sealed_run(
            application_run_dir=tmp_path / "unsealed",
            application_manifest_path=DATA_DIR / "application.json",
            evaluation_manifest_path=evaluation,
            assignment_manifest_path=tmp_path / "assignments.json",
            output_dir=tmp_path / "score",
        )

    assert evaluation_opened is False
