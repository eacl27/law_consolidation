from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import mv_law.repro.data as data_module
from mv_law.repro.data import (
    RETAINED_APPLICATION_MANIFEST_SHA256,
    RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
    verify_blind_application_bundle,
    verify_reviewer_bundle,
)
from mv_law.repro.models import (
    BlindApplicationManifest,
    EvaluationManifest,
    EvaluationWindow,
    LagCase,
    LagManifest,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _load_json(name: str) -> dict[str, Any]:
    payload = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _all_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {
            key for child in value.values() for key in _all_keys(child)
        }
    if isinstance(value, list):
        return {key for child in value for key in _all_keys(child)}
    return set()


def test_application_manifest_is_blind_and_frozen() -> None:
    path = DATA_DIR / "application.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        RETAINED_APPLICATION_MANIFEST_SHA256
    )
    payload = _load_json("application.json")
    assert _all_keys(payload).isdisjoint(
        {
            "actual_diff",
            "candidate_target_keys",
            "category",
            "exclusion_counts",
            "expected_counts",
            "expected_target_keys",
            "gold_date",
            "later_snapshot",
            "retrospective",
            "special_case",
        }
    )
    manifest = BlindApplicationManifest.model_validate(payload)
    assert len(manifest.windows) == 149
    assert sum(len(window.source_units) for window in manifest.windows) == 1_862


def test_withheld_evaluation_contains_no_precomputed_diffs() -> None:
    payload = _load_json("evaluation.json")
    assert "actual_diff" not in _all_keys(payload)
    manifest = EvaluationManifest.model_validate(payload)
    assert len(manifest.windows) == 149
    assert sum(len(window.source_units) for window in manifest.windows) == 1_862
    assert not list(DATA_DIR.rglob("*.diff.json"))
    assert not any("actual_diff" in path.parts for path in DATA_DIR.rglob("*"))


def test_lag_manifest_contains_inputs_not_derived_results() -> None:
    payload = _load_json("lag.json")
    assert set(payload) == {"cases", "description", "rules", "schema_version"}
    assert _all_keys(payload).isdisjoint(
        {"category", "exclusion_counts", "expected_counts", "retrospective"}
    )
    manifest = LagManifest.model_validate(payload)
    assert len(manifest.cases) == 1_862


def test_application_evaluation_and_lag_unit_identities_match() -> None:
    application = BlindApplicationManifest.model_validate(
        _load_json("application.json")
    )
    evaluation = EvaluationManifest.model_validate(_load_json("evaluation.json"))
    application_ids = {
        (window.law, window.window_key, unit.document_id, unit.unit_id)
        for window in application.windows
        for unit in window.source_units
    }
    evaluation_ids = {
        (window.law, window.window_key, unit.document_id, unit.unit_id)
        for window in evaluation.windows
        for unit in window.source_units
    }
    lag = LagManifest.model_validate(_load_json("lag.json"))
    lag_ids = {
        (case.law, case.window, case.document_id, case.unit_id) for case in lag.cases
    }
    assert application_ids == evaluation_ids
    assert application_ids == lag_ids
    assert len(application_ids) == 1_862


def test_models_reject_leaked_or_unlinked_fields() -> None:
    application = _load_json("application.json")
    application["windows"][0]["source_units"][0]["expected_target_keys"] = []
    with pytest.raises(ValidationError):
        BlindApplicationManifest.model_validate(application)

    evaluation = _load_json("evaluation.json")
    evaluation_window = evaluation["windows"][0]
    evaluation_window["actual_diff"] = "scoring/actual.diff.json"
    with pytest.raises(ValidationError):
        EvaluationWindow.model_validate(evaluation_window)
    evaluation_window.pop("actual_diff")
    evaluation_window["later_snapshot"] = "../withheld.xml"
    with pytest.raises(ValidationError):
        EvaluationWindow.model_validate(evaluation_window)

    lag = _load_json("lag.json")
    lag_case = lag["cases"][0]
    lag_case["category"] = "in_window"
    lag_case["retrospective"] = False
    with pytest.raises(ValidationError):
        LagCase.model_validate(lag_case)


def test_blind_verifier_never_opens_withheld_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = {"evaluation.json", "lag.json", "manifest.json", "SHA256SUMS"}
    opened: set[str] = set()
    original_open = Path.open

    def guarded_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.name in forbidden:
            raise AssertionError(f"blind verification opened {path.name}")
        opened.add(path.as_posix())
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    report = verify_blind_application_bundle(
        DATA_DIR / "application.json",
        expected_manifest_sha256=RETAINED_APPLICATION_MANIFEST_SHA256,
        expected_closure_sha256=RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
    )
    assert report["ok"] is True
    assert report["verified_file_count"] == 2_012
    assert report["input_closure_sha256"] == (RETAINED_BLIND_APPLICATION_CLOSURE_SHA256)
    assert all(Path(path).name not in forbidden for path in opened)


def test_blind_verifier_rejects_changed_tree_content_before_paid_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_sha256 = data_module.sha256_file
    changed = False

    def changed_tree_sha256(path: Path) -> str:
        nonlocal changed
        if not changed and path.suffix == ".md":
            changed = True
            return "0" * 64
        return original_sha256(path)

    monkeypatch.setattr(data_module, "sha256_file", changed_tree_sha256)
    with pytest.raises(RuntimeError, match="input closure sha256 mismatch"):
        verify_blind_application_bundle(
            DATA_DIR / "application.json",
            expected_manifest_sha256=RETAINED_APPLICATION_MANIFEST_SHA256,
            expected_closure_sha256=RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
        )
    assert changed is True


@pytest.mark.slow
def test_complete_reviewer_data_closure() -> None:
    report = verify_reviewer_bundle(DATA_DIR)
    assert report == {
        "schema_version": "mv_law_reviewer_data_verification_v1",
        "bundle_dir": str(DATA_DIR),
        "application_windows": 149,
        "application_units": 1_862,
        "evaluation_windows": 149,
        "evaluation_units": 1_862,
        "lag_cases": 1_862,
        "amendment_tree_files": 1_862,
        "linked_snapshot_files": 178,
        "inventory_items": 2_043,
        "checksum_files": 2_044,
        "unique_earlier_snapshots": 149,
        "unique_later_snapshots": 149,
        "shared_snapshots": 120,
        "ok": True,
    }
