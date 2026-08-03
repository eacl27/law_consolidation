#!/usr/bin/env python3
"""Verify paper claims that are reproducible from the bundled lag inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mv_law.repro.lag import verify_lag_result

_REFERENCE_SCHEMA = "mv_law_paper_claim_reference_v1"
_REPORT_SCHEMA = "mv_law_paper_claim_verification_v1"
_VERIFIABLE = "verifiable_from_bundled_inputs"
_NOT_VERIFIABLE = "reference_not_verifiable_from_bundled_outputs"
_BIN_ORDER = (
    "before_effective_date",
    "same_day",
    "days_1_to_7",
    "days_8_to_30",
    "days_31_to_180",
    "days_over_180",
)
_LAWS = frozenset({"bgb", "stgb", "estg", "hgb"})


def _load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _difference(
    *,
    path: str,
    expected: Any,
    actual: Any,
) -> dict[str, Any]:
    return {"path": path, "expected": expected, "actual": actual}


def _compare(
    *,
    path: str,
    expected: Any,
    actual: Any,
    differences: list[dict[str, Any]],
) -> None:
    if type(actual) is not type(expected):
        differences.append(_difference(path=path, expected=expected, actual=actual))
        return
    if isinstance(expected, dict):
        expected_keys = set(expected)
        actual_keys = set(actual)
        if actual_keys != expected_keys:
            differences.append(
                _difference(
                    path=f"{path}.__keys__",
                    expected=sorted(expected_keys),
                    actual=sorted(actual_keys),
                )
            )
        for name in sorted(expected_keys & actual_keys):
            _compare(
                path=f"{path}.{name}",
                expected=expected[name],
                actual=actual[name],
                differences=differences,
            )
        return
    if expected != actual:
        differences.append(_difference(path=path, expected=expected, actual=actual))


def _expect_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"reference field {path} must be an object")
    return value


def _expect_nonnegative_integer(value: Any, path: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"reference field {path} must be a nonnegative integer")
    return value


def _validate_reference(
    reference: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if reference.get("schema_version") != _REFERENCE_SCHEMA:
        raise ValueError(
            "reference schema_version must be "
            f"{_REFERENCE_SCHEMA!r}, got {reference.get('schema_version')!r}"
        )
    deterministic = _expect_mapping(
        reference.get("deterministic_temporal_lag"),
        "deterministic_temporal_lag",
    )
    historical = _expect_mapping(
        reference.get("historical_application"),
        "historical_application",
    )
    if deterministic.get("verification_status") != _VERIFIABLE:
        raise ValueError(
            f"deterministic_temporal_lag.verification_status must be {_VERIFIABLE!r}"
        )
    if historical.get("verification_status") != _NOT_VERIFIABLE:
        raise ValueError(
            f"historical_application.verification_status must be {_NOT_VERIFIABLE!r}"
        )
    if historical.get("protocol") != "historical_mixed_protocol":
        raise ValueError(
            "historical_application.protocol must be 'historical_mixed_protocol'"
        )

    counts = _expect_mapping(
        deterministic.get("cohort_counts"),
        "deterministic_temporal_lag.cohort_counts",
    )
    if set(counts) != {
        "input_case_count",
        "excluded_case_count",
        "comparable_case_count",
    }:
        raise ValueError("reference cohort_counts has an unexpected schema")
    input_count = _expect_nonnegative_integer(
        counts["input_case_count"], "cohort_counts.input_case_count"
    )
    excluded_count = _expect_nonnegative_integer(
        counts["excluded_case_count"], "cohort_counts.excluded_case_count"
    )
    comparable_count = _expect_nonnegative_integer(
        counts["comparable_case_count"], "cohort_counts.comparable_case_count"
    )
    if excluded_count + comparable_count != input_count:
        raise ValueError("reference cohort counts do not add up")
    counts_by_law = _expect_mapping(
        deterministic.get("cohort_counts_by_law"),
        "deterministic_temporal_lag.cohort_counts_by_law",
    )
    if set(counts_by_law) != _LAWS:
        raise ValueError(
            "reference cohort_counts_by_law must contain exactly bgb, stgb, estg, hgb"
        )
    derived_cohort = dict.fromkeys(counts, 0)
    for law, law_counts_value in counts_by_law.items():
        law_counts = _expect_mapping(
            law_counts_value,
            f"deterministic_temporal_lag.cohort_counts_by_law.{law}",
        )
        if set(law_counts) != set(counts):
            raise ValueError(f"reference {law} cohort counts have a wrong schema")
        for name in counts:
            derived_cohort[name] += _expect_nonnegative_integer(
                law_counts[name], f"cohort_counts_by_law.{law}.{name}"
            )
        if (
            law_counts["excluded_case_count"] + law_counts["comparable_case_count"]
            != law_counts["input_case_count"]
        ):
            raise ValueError(f"reference {law} cohort counts do not add up")
    if derived_cohort != counts:
        raise ValueError("reference per-law cohort totals do not match all-law counts")

    bins = _expect_mapping(
        deterministic.get("documentary_visibility_bins"),
        "deterministic_temporal_lag.documentary_visibility_bins",
    )
    if bins.get("bin_order") != list(_BIN_ORDER):
        raise ValueError("reference documentary_visibility_bins.bin_order is invalid")
    definitions = _expect_mapping(
        bins.get("definitions"), "documentary_visibility_bins.definitions"
    )
    if tuple(definitions) != _BIN_ORDER:
        raise ValueError("reference bin definitions are missing or out of order")
    by_law = _expect_mapping(bins.get("by_law"), "documentary_visibility_bins.by_law")
    if set(by_law) != _LAWS:
        raise ValueError("reference by_law must contain exactly bgb, stgb, estg, hgb")
    all_laws = _expect_mapping(
        bins.get("all_laws"), "documentary_visibility_bins.all_laws"
    )
    if tuple(all_laws) != _BIN_ORDER:
        raise ValueError("reference all_laws bins are missing or out of order")

    derived_all = dict.fromkeys(_BIN_ORDER, 0)
    for law, law_bins_value in by_law.items():
        law_bins = _expect_mapping(
            law_bins_value, f"documentary_visibility_bins.by_law.{law}"
        )
        if tuple(law_bins) != _BIN_ORDER:
            raise ValueError(f"reference {law} bins are missing or out of order")
        for name in _BIN_ORDER:
            count = _expect_nonnegative_integer(
                law_bins[name], f"documentary_visibility_bins.by_law.{law}.{name}"
            )
            derived_all[name] += count
    for name in _BIN_ORDER:
        expected_total = _expect_nonnegative_integer(
            all_laws[name], f"documentary_visibility_bins.all_laws.{name}"
        )
        if derived_all[name] != expected_total:
            raise ValueError(
                f"reference aggregate for {name} does not match by-law sum"
            )
    if sum(all_laws.values()) != comparable_count:
        raise ValueError("reference bin totals do not match comparable_case_count")
    return deterministic, historical


def verify_claims(
    *,
    reference: dict[str, Any],
    lag_summary: dict[str, Any],
) -> dict[str, Any]:
    deterministic, historical = _validate_reference(reference)
    differences: list[dict[str, Any]] = []

    _compare(
        path="schema_version",
        expected=deterministic["lag_summary_schema_version"],
        actual=lag_summary.get("schema_version"),
        differences=differences,
    )
    _compare(
        path="lag_protocol",
        expected=deterministic["lag_protocol"],
        actual=lag_summary.get("lag_protocol"),
        differences=differences,
    )
    _compare(
        path="distribution_cohort",
        expected=deterministic["distribution_cohort"],
        actual=lag_summary.get("distribution_cohort"),
        differences=differences,
    )
    for name, expected in deterministic["cohort_counts"].items():
        _compare(
            path=name,
            expected=expected,
            actual=lag_summary.get(name),
            differences=differences,
        )
    _compare(
        path="cohort_counts_by_law",
        expected=deterministic["cohort_counts_by_law"],
        actual=lag_summary.get("cohort_counts_by_law"),
        differences=differences,
    )

    expected_bins = dict(deterministic["documentary_visibility_bins"])
    expected_bins.pop("bin_order")
    _compare(
        path="documentary_visibility_bins",
        expected=expected_bins,
        actual=lag_summary.get("documentary_visibility_bins"),
        differences=differences,
    )

    ok = not differences
    return {
        "schema_version": _REPORT_SCHEMA,
        "ok": ok,
        "deterministic_temporal_lag": {
            "status": "verified" if ok else "drift_detected",
            "verification_status": _VERIFIABLE,
            "checked_claim_groups": [
                "result_schema_and_protocol",
                "cohort_counts_by_law_and_total",
                "documentary_visibility_bins_by_law_and_total",
            ],
            "differences": differences,
        },
        "historical_application": {
            **historical,
            "verification_status": _NOT_VERIFIABLE,
            "verification_attempted": False,
        },
    }


def _failure_report(
    message: str,
    *,
    output_dir: Path,
    integrity_status: str,
) -> dict[str, Any]:
    return {
        "schema_version": _REPORT_SCHEMA,
        "ok": False,
        "deterministic_temporal_lag": {
            "status": "verification_error",
            "verification_status": _VERIFIABLE,
            "differences": [],
        },
        "historical_application": {
            "verification_status": _NOT_VERIFIABLE,
            "verification_attempted": False,
        },
        "lag_artifact_integrity": {
            "status": integrity_status,
            "output_dir": str(output_dir.resolve()),
        },
        "error": message,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify deterministic paper claims against lag_summary.json."
    )
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument(
        "--lag-output",
        required=True,
        type=Path,
        help="completed lag output directory containing completion, summary, and CSV",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        lag_summary = verify_lag_result(args.lag_output)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        report = _failure_report(
            str(exc),
            output_dir=args.lag_output,
            integrity_status="verification_error",
        )
    else:
        try:
            report = verify_claims(
                reference=_load_object(args.reference),
                lag_summary=lag_summary,
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            report = _failure_report(
                str(exc),
                output_dir=args.lag_output,
                integrity_status="verified",
            )
        else:
            report["lag_artifact_integrity"] = {
                "status": "verified",
                "output_dir": str(args.lag_output.resolve()),
            }
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
