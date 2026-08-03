from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import mv_law.repro.lag as lag_module
from mv_law.repro.lag import reproduce_lag, verify_lag_result

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RULES = {
    "delayed": "published_at <= gold_date < from_date",
    "early": "gold_date > to_date",
    "exclude_retrospective": "gold_date < published_at",
    "in_window": "from_date <= gold_date <= to_date",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(path: Path, cases: list[dict[str, Any]]) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "mv_law_temporal_lag_inputs_v1",
                "description": "test inputs",
                "rules": RULES,
                "cases": cases,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _case(
    *,
    unit_id: str,
    published_at: str,
    gold_date: str,
    special_case: str | None,
) -> dict[str, Any]:
    return {
        "law": "bgb",
        "document_id": "2020/1/1",
        "unit_id": unit_id,
        "case_id": f"2020/1/1::{unit_id}",
        "published_at": published_at,
        "gold_date": gold_date,
        "special_case": special_case,
        "window": "2020-01-03__2020-01-10",
        "from_date": "2020-01-03",
        "to_date": "2020-01-10",
    }


def test_full_lag_reproduction_is_self_consistent_for_input_closure(
    tmp_path: Path,
) -> None:
    output = tmp_path / "lag"
    summary = reproduce_lag(
        manifest_path=DATA_DIR / "lag.json",
        output_dir=output,
    )

    assert summary["input_case_count"] == 1_862
    assert summary["comparable_case_count"] == 1_773
    assert summary["excluded_case_count"] == 89
    assert summary["cohort_counts_by_law"] == {
        "bgb": {
            "input_case_count": 265,
            "excluded_case_count": 1,
            "comparable_case_count": 264,
        },
        "estg": {
            "input_case_count": 951,
            "excluded_case_count": 87,
            "comparable_case_count": 864,
        },
        "hgb": {
            "input_case_count": 367,
            "excluded_case_count": 1,
            "comparable_case_count": 366,
        },
        "stgb": {
            "input_case_count": 279,
            "excluded_case_count": 0,
            "comparable_case_count": 279,
        },
    }
    assert summary["documentary_visibility_bins"] == {
        "measure": "to_date - gold_date",
        "cohort": "non-excluded cases",
        "definitions": {
            "before_effective_date": "lag_days < 0",
            "same_day": "lag_days == 0",
            "days_1_to_7": "1 <= lag_days <= 7",
            "days_8_to_30": "8 <= lag_days <= 30",
            "days_31_to_180": "31 <= lag_days <= 180",
            "days_over_180": "lag_days > 180",
        },
        "by_law": {
            "bgb": {
                "before_effective_date": 1,
                "same_day": 223,
                "days_1_to_7": 36,
                "days_8_to_30": 1,
                "days_31_to_180": 3,
                "days_over_180": 0,
            },
            "estg": {
                "before_effective_date": 16,
                "same_day": 334,
                "days_1_to_7": 273,
                "days_8_to_30": 218,
                "days_31_to_180": 22,
                "days_over_180": 1,
            },
            "hgb": {
                "before_effective_date": 2,
                "same_day": 242,
                "days_1_to_7": 90,
                "days_8_to_30": 23,
                "days_31_to_180": 9,
                "days_over_180": 0,
            },
            "stgb": {
                "before_effective_date": 21,
                "same_day": 178,
                "days_1_to_7": 57,
                "days_8_to_30": 21,
                "days_31_to_180": 2,
                "days_over_180": 0,
            },
        },
        "all_laws": {
            "before_effective_date": 40,
            "same_day": 977,
            "days_1_to_7": 456,
            "days_8_to_30": 263,
            "days_31_to_180": 36,
            "days_over_180": 1,
        },
    }
    assert (
        summary["comparable_case_count"] + summary["excluded_case_count"]
        == summary["input_case_count"]
    )
    assert sum(summary["counts"].values()) == summary["comparable_case_count"]
    assert sum(summary["exclusions"].values()) == summary["excluded_case_count"]
    assert all(
        distribution["count"] == summary["comparable_case_count"]
        for distribution in summary["distributions"].values()
    )
    assert verify_lag_result(output) == summary
    assert {path.name for path in output.iterdir()} == {
        "lag_cases.csv",
        "lag_completion.json",
        "lag_summary.json",
    }
    with (output / "lag_cases.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1_862
    assert (
        sum(row["included_in_distribution"] == "True" for row in rows)
        == summary["comparable_case_count"]
    )
    assert (
        sum(row["included_in_distribution"] == "False" for row in rows)
        == summary["excluded_case_count"]
    )
    assert "special_case" in rows[0]


def test_completed_lag_run_is_idempotent(tmp_path: Path) -> None:
    output = tmp_path / "lag"
    first = reproduce_lag(
        manifest_path=DATA_DIR / "lag.json",
        output_dir=output,
    )
    before = {path.name: _sha256(path) for path in output.iterdir()}

    second = reproduce_lag(
        manifest_path=DATA_DIR / "lag.json",
        output_dir=output,
    )

    assert second == first
    assert {path.name: _sha256(path) for path in output.iterdir()} == before
    completion = json.loads(
        (output / "lag_completion.json").read_text(encoding="utf-8")
    )
    assert completion["artifact_sha256"] == {
        "lag_cases.csv": before["lag_cases.csv"],
        "lag_summary.json": before["lag_summary.json"],
    }


def test_standalone_reuse_rejects_application_bound_lag_output(
    tmp_path: Path,
) -> None:
    output = tmp_path / "bound"
    reproduce_lag(
        manifest_path=DATA_DIR / "lag.json",
        output_dir=output,
        application_seal_sha256="a" * 64,
        run_contract_sha256="b" * 64,
    )

    with pytest.raises(RuntimeError, match="bound to an application run"):
        reproduce_lag(
            manifest_path=DATA_DIR / "lag.json",
            output_dir=output,
        )
    with pytest.raises(RuntimeError, match="bound to an application run"):
        verify_lag_result(output, require_unbound=True)


def test_special_cases_survive_comparable_and_excluded_rows(tmp_path: Path) -> None:
    manifest = tmp_path / "lag.json"
    _write_manifest(
        manifest,
        [
            _case(
                unit_id="in-window",
                published_at="2020-01-01",
                gold_date="2020-01-05",
                special_case="manual_review",
            ),
            _case(
                unit_id="retrospective",
                published_at="2020-01-05",
                gold_date="2020-01-04",
                special_case="retrospective_note",
            ),
            _case(
                unit_id="delayed",
                published_at="2020-01-01",
                gold_date="2020-01-02",
                special_case=None,
            ),
        ],
    )
    output = tmp_path / "output"

    manifest_sha256 = _sha256(manifest)
    summary = reproduce_lag(
        manifest_path=manifest,
        output_dir=output,
        expected_manifest_sha256=manifest_sha256,
    )

    assert (
        verify_lag_result(
            output,
            expected_manifest_sha256=manifest_sha256,
        )
        == summary
    )
    assert summary["special_case_counts"] == {
        "all_input_cases": {
            "manual_review": 1,
            "retrospective_note": 1,
        },
        "comparable_cases": {"manual_review": 1},
        "excluded_cases": {"retrospective_note": 1},
    }
    with (output / "lag_cases.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        by_unit = {row["unit_id"]: row for row in csv.DictReader(handle)}
    assert by_unit["in-window"]["special_case"] == "manual_review"
    assert by_unit["retrospective"]["special_case"] == "retrospective_note"
    assert by_unit["retrospective"]["exclusion_reason"] == (
        "retrospective_effective_date"
    )


def test_tampered_or_incomplete_output_is_not_reused(tmp_path: Path) -> None:
    output = tmp_path / "lag"
    reproduce_lag(manifest_path=DATA_DIR / "lag.json", output_dir=output)
    with (output / "lag_cases.csv").open("a", encoding="utf-8") as handle:
        handle.write("tampered\n")
    with pytest.raises(RuntimeError, match="changed after completion"):
        reproduce_lag(manifest_path=DATA_DIR / "lag.json", output_dir=output)

    nested_output = tmp_path / "nested-reserved"
    reproduce_lag(manifest_path=DATA_DIR / "lag.json", output_dir=nested_output)
    nested_marker = nested_output / "nested" / "lag_completion.json"
    nested_marker.parent.mkdir()
    nested_marker.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after completion"):
        verify_lag_result(nested_output)

    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "partial.txt").write_text("partial", encoding="utf-8")
    with pytest.raises(FileExistsError, match="non-empty and incomplete"):
        reproduce_lag(manifest_path=DATA_DIR / "lag.json", output_dir=incomplete)

    bound_output = tmp_path / "bound"
    reproduce_lag(
        manifest_path=DATA_DIR / "lag.json",
        output_dir=bound_output,
    )
    changed_manifest = tmp_path / "changed-lag.json"
    changed_payload = json.loads((DATA_DIR / "lag.json").read_text(encoding="utf-8"))
    changed_payload["description"] = "a different valid input contract"
    changed_manifest.write_text(
        json.dumps(changed_payload, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="retained closure"):
        reproduce_lag(
            manifest_path=changed_manifest,
            output_dir=tmp_path / "changed-input",
        )
    with pytest.raises(FileExistsError, match="different manifest"):
        reproduce_lag(
            manifest_path=changed_manifest,
            output_dir=bound_output,
            expected_manifest_sha256=_sha256(changed_manifest),
        )


def test_failed_staging_write_leaves_no_published_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "lag"

    def fail_csv(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("injected CSV failure")

    monkeypatch.setattr(lag_module, "_atomic_write_csv", fail_csv)
    with pytest.raises(OSError, match="injected CSV failure"):
        reproduce_lag(manifest_path=DATA_DIR / "lag.json", output_dir=output)

    assert not output.exists()
    assert not list(tmp_path.glob(".mv-law-lag.*.tmp"))
