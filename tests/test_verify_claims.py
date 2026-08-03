from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from mv_law.repro.lag import reproduce_lag
from scripts.verify_claims import verify_claims

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_claims.py"
REFERENCE = ROOT / "reference" / "paper_claims.json"


def _lag_summary() -> dict[str, Any]:
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    claim = reference["deterministic_temporal_lag"]
    bins = dict(claim["documentary_visibility_bins"])
    bins.pop("bin_order")
    return {
        "schema_version": claim["lag_summary_schema_version"],
        "lag_protocol": claim["lag_protocol"],
        "distribution_cohort": claim["distribution_cohort"],
        **claim["cohort_counts"],
        "cohort_counts_by_law": claim["cohort_counts_by_law"],
        "documentary_visibility_bins": bins,
    }


def _reference() -> dict[str, Any]:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def _run(output_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--reference",
            str(REFERENCE),
            "--lag-output",
            str(output_dir),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_verify_claims_accepts_exact_deterministic_lag_claims() -> None:
    report = verify_claims(
        reference=_reference(),
        lag_summary=_lag_summary(),
    )

    assert report["ok"] is True
    assert report["deterministic_temporal_lag"]["status"] == "verified"
    assert report["deterministic_temporal_lag"]["differences"] == []
    historical = report["historical_application"]
    assert historical["verification_status"] == (
        "reference_not_verifiable_from_bundled_outputs"
    )
    assert historical["verification_attempted"] is False
    assert historical["status_counts"]["applied"] == 1_359
    assert historical["direct_targets"]["gold"] == 5_171


def test_verify_claims_accepts_generated_bundled_lag_summary(
    tmp_path: Path,
) -> None:
    lag_output = tmp_path / "lag"
    reproduce_lag(
        manifest_path=ROOT / "data" / "lag.json",
        output_dir=lag_output,
    )

    result = _run(lag_output)

    assert result.returncode == 0, result.stdout
    report = json.loads(result.stdout)
    assert report["ok"] is True
    assert report["deterministic_temporal_lag"]["status"] == "verified"
    assert report["lag_artifact_integrity"]["status"] == "verified"


def test_verify_claims_fails_closed_when_one_law_bin_drifts() -> None:
    summary = _lag_summary()
    summary["documentary_visibility_bins"]["by_law"]["bgb"]["same_day"] = 222
    report = verify_claims(reference=_reference(), lag_summary=summary)

    assert report["ok"] is False
    assert report["deterministic_temporal_lag"]["status"] == "drift_detected"
    assert report["deterministic_temporal_lag"]["differences"] == [
        {
            "path": "documentary_visibility_bins.by_law.bgb.same_day",
            "expected": 223,
            "actual": 222,
        }
    ]
    assert report["historical_application"]["verification_status"] == (
        "reference_not_verifiable_from_bundled_outputs"
    )
    assert report["historical_application"]["verification_attempted"] is False


def test_verify_claims_fails_closed_when_per_law_exclusion_drifts() -> None:
    summary = _lag_summary()
    summary["cohort_counts_by_law"]["bgb"]["excluded_case_count"] = 0

    report = verify_claims(reference=_reference(), lag_summary=summary)

    assert report["ok"] is False
    assert report["deterministic_temporal_lag"]["differences"] == [
        {
            "path": "cohort_counts_by_law.bgb.excluded_case_count",
            "expected": 1,
            "actual": 0,
        }
    ]


def test_verify_claims_cli_rejects_tampered_lag_artifact(tmp_path: Path) -> None:
    lag_output = tmp_path / "lag"
    reproduce_lag(
        manifest_path=ROOT / "data" / "lag.json",
        output_dir=lag_output,
    )
    with (lag_output / "lag_cases.csv").open("a", encoding="utf-8") as handle:
        handle.write("tampered\n")

    result = _run(lag_output)

    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["ok"] is False
    assert report["lag_artifact_integrity"]["status"] == "verification_error"
    assert "changed after completion" in report["error"]
