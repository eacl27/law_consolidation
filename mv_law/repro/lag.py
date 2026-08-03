from __future__ import annotations

import csv
import json
import math
import os
import shutil
import tempfile
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from mv_law.repro.contract import (
    canonical_sha256,
    protocol_file_hashes,
    runtime_file_hashes,
)
from mv_law.repro.data import RETAINED_LAG_MANIFEST_SHA256
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.models import LagManifest

_LAG_RESULT_SCHEMA = "mv_law_temporal_lag_result_v1"
_LAG_COMPLETION_SCHEMA = "mv_law_temporal_lag_completion_v1"
_LAG_PROTOCOL = "reviewed_temporal_inputs_v1"
_CLASSIFICATION_RULES = {
    "delayed": "published_at <= gold_date < from_date",
    "early": "gold_date > to_date",
    "exclude_retrospective": "gold_date < published_at",
    "in_window": "from_date <= gold_date <= to_date",
}
_CATEGORY_NAMES = (
    "delayed_visibility",
    "early_or_retroactive_visibility",
    "in_window",
)
_VISIBILITY_BIN_DEFINITIONS = {
    "before_effective_date": "lag_days < 0",
    "same_day": "lag_days == 0",
    "days_1_to_7": "1 <= lag_days <= 7",
    "days_8_to_30": "8 <= lag_days <= 30",
    "days_31_to_180": "31 <= lag_days <= 180",
    "days_over_180": "lag_days > 180",
}
_VISIBILITY_BIN_NAMES = tuple(_VISIBILITY_BIN_DEFINITIONS)
_COHORT_COUNT_NAMES = (
    "input_case_count",
    "excluded_case_count",
    "comparable_case_count",
)
_CSV_FIELDS = (
    "law",
    "document_id",
    "unit_id",
    "case_id",
    "published_at",
    "gold_date",
    "special_case",
    "window",
    "from_date",
    "to_date",
    "included_in_distribution",
    "exclusion_reason",
    "category",
    "publication_to_gold_date_days",
    "documentary_visibility_lag_days",
)


def reproduce_lag(
    *,
    manifest_path: Path,
    output_dir: Path,
    expected_manifest_sha256: str = RETAINED_LAG_MANIFEST_SHA256,
    application_seal_sha256: str | None = None,
    run_contract_sha256: str | None = None,
) -> dict[str, Any]:
    """Derive temporal-lag results and publish one atomic output directory.

    A completed directory is idempotently reused only when its completion
    marker is bound to the same lag manifest and all artifact hashes verify.
    """

    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_path = manifest_path.resolve()
    manifest_sha256 = sha256_file(manifest_path)
    implementation_sha256 = _implementation_sha256()
    if manifest_sha256 != expected_manifest_sha256:
        raise RuntimeError("lag manifest differs from the retained closure")
    if output_dir.is_symlink():
        raise RuntimeError(f"lag output directory must not be a symlink: {output_dir}")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"lag output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            return _verify_completed_lag(
                output_dir,
                expected_manifest_sha256=expected_manifest_sha256,
                expected_application_seal_sha256=application_seal_sha256,
                expected_run_contract_sha256=run_contract_sha256,
                require_unbound=(
                    application_seal_sha256 is None and run_contract_sha256 is None
                ),
            )

    manifest = load_model(manifest_path, LagManifest)
    if manifest.rules != _CLASSIFICATION_RULES:
        raise RuntimeError(
            "lag classification rules differ from the documented protocol: "
            f"expected={_CLASSIFICATION_RULES} actual={manifest.rules}"
        )
    summary, rows = _derive_lag(
        manifest=manifest,
        manifest_sha256=manifest_sha256,
    )
    summary.update(
        {
            "application_seal_sha256": application_seal_sha256,
            "run_contract_sha256": run_contract_sha256,
            "implementation_sha256": implementation_sha256,
        }
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".mv-law-lag.{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    try:
        _atomic_write_json(staging / "lag_summary.json", summary)
        _atomic_write_csv(
            staging / "lag_cases.csv",
            fieldnames=_CSV_FIELDS,
            rows=rows,
        )
        completion = {
            "schema_version": _LAG_COMPLETION_SCHEMA,
            "lag_manifest_sha256": manifest_sha256,
            "lag_protocol": _LAG_PROTOCOL,
            "application_seal_sha256": application_seal_sha256,
            "run_contract_sha256": run_contract_sha256,
            "implementation_sha256": implementation_sha256,
            "artifact_sha256": _artifact_hashes(
                staging,
                excluded={"lag_completion.json"},
            ),
        }
        _atomic_write_json(staging / "lag_completion.json", completion)
        if output_dir.exists():
            if any(output_dir.iterdir()):
                raise FileExistsError(
                    f"lag output directory became non-empty: {output_dir}"
                )
            output_dir.rmdir()
        staging.replace(output_dir)
        _fsync_directory(output_dir.parent)
        return summary
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def verify_lag_result(
    output_dir: Path,
    *,
    expected_manifest_sha256: str = RETAINED_LAG_MANIFEST_SHA256,
    expected_application_seal_sha256: str | None = None,
    expected_run_contract_sha256: str | None = None,
    require_unbound: bool = False,
) -> dict[str, Any]:
    """Verify a completed lag result and return its summary."""

    if output_dir.is_symlink():
        raise RuntimeError(f"lag output directory must not be a symlink: {output_dir}")
    return _verify_completed_lag(
        output_dir.resolve(),
        expected_manifest_sha256=expected_manifest_sha256,
        expected_application_seal_sha256=expected_application_seal_sha256,
        expected_run_contract_sha256=expected_run_contract_sha256,
        require_unbound=require_unbound,
    )


def _derive_lag(
    *,
    manifest: LagManifest,
    manifest_sha256: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    categories: Counter[str] = Counter({name: 0 for name in _CATEGORY_NAMES})
    exclusions: Counter[str] = Counter()
    all_special_cases: Counter[str] = Counter()
    comparable_special_cases: Counter[str] = Counter()
    excluded_special_cases: Counter[str] = Counter()
    publication_lags: list[int] = []
    visibility_lags: list[int] = []
    visibility_bins: Counter[str] = Counter({name: 0 for name in _VISIBILITY_BIN_NAMES})
    visibility_bins_by_law: dict[str, Counter[str]] = {}
    input_cases_by_law: Counter[str] = Counter()
    comparable_cases_by_law: Counter[str] = Counter()
    excluded_cases_by_law: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []

    for case in manifest.cases:
        input_cases_by_law[case.law] += 1
        if case.special_case is not None:
            all_special_cases[case.special_case] += 1
        row: dict[str, Any] = {
            "law": case.law,
            "document_id": case.document_id,
            "unit_id": case.unit_id,
            "case_id": case.case_id,
            "published_at": case.published_at,
            "gold_date": case.gold_date,
            "special_case": case.special_case,
            "window": case.window,
            "from_date": case.from_date,
            "to_date": case.to_date,
            "included_in_distribution": False,
            "exclusion_reason": None,
            "category": None,
            "publication_to_gold_date_days": None,
            "documentary_visibility_lag_days": None,
        }

        parsed, exclusion_reason = _parse_case_dates(
            published_at=case.published_at,
            gold_date=case.gold_date,
            from_date=case.from_date,
            to_date=case.to_date,
        )
        if exclusion_reason is None:
            assert parsed is not None
            published, gold, start, end = parsed
            publication_lag = (gold - published).days
            visibility_lag = (end - gold).days
            row["publication_to_gold_date_days"] = publication_lag
            row["documentary_visibility_lag_days"] = visibility_lag
            if publication_lag < 0:
                exclusion_reason = "retrospective_effective_date"
            elif gold < start:
                row["category"] = "delayed_visibility"
            elif gold > end:
                row["category"] = "early_or_retroactive_visibility"
            else:
                row["category"] = "in_window"

        if exclusion_reason is not None:
            row["exclusion_reason"] = exclusion_reason
            exclusions[exclusion_reason] += 1
            excluded_cases_by_law[case.law] += 1
            if case.special_case is not None:
                excluded_special_cases[case.special_case] += 1
        else:
            category = row["category"]
            publication_lag = row["publication_to_gold_date_days"]
            visibility_lag = row["documentary_visibility_lag_days"]
            assert isinstance(category, str)
            assert isinstance(publication_lag, int)
            assert isinstance(visibility_lag, int)
            row["included_in_distribution"] = True
            categories[category] += 1
            comparable_cases_by_law[case.law] += 1
            publication_lags.append(publication_lag)
            visibility_lags.append(visibility_lag)
            bin_name = _visibility_bin(visibility_lag)
            visibility_bins[bin_name] += 1
            law_bins = visibility_bins_by_law.setdefault(
                case.law,
                Counter({name: 0 for name in _VISIBILITY_BIN_NAMES}),
            )
            law_bins[bin_name] += 1
            if case.special_case is not None:
                comparable_special_cases[case.special_case] += 1
        rows.append(row)

    rows.sort(
        key=lambda row: (
            row["law"],
            row["from_date"],
            row["to_date"],
            row["document_id"],
            row["unit_id"],
            row["case_id"],
        )
    )
    comparable_count = sum(categories.values())
    excluded_count = sum(exclusions.values())
    summary = {
        "schema_version": _LAG_RESULT_SCHEMA,
        "lag_protocol": _LAG_PROTOCOL,
        "lag_manifest_sha256": manifest_sha256,
        "input_case_count": len(manifest.cases),
        "comparable_case_count": comparable_count,
        "excluded_case_count": excluded_count,
        "cohort_counts_by_law": {
            law: {
                "input_case_count": input_cases_by_law[law],
                "excluded_case_count": excluded_cases_by_law[law],
                "comparable_case_count": comparable_cases_by_law[law],
            }
            for law in sorted(input_cases_by_law)
        },
        "counts": dict(sorted(categories.items())),
        "exclusions": dict(sorted(exclusions.items())),
        "special_case_counts": {
            "all_input_cases": dict(sorted(all_special_cases.items())),
            "comparable_cases": dict(sorted(comparable_special_cases.items())),
            "excluded_cases": dict(sorted(excluded_special_cases.items())),
        },
        "distributions": {
            "publication_to_gold_date_days": _distribution(publication_lags),
            "documentary_visibility_lag_days": _distribution(visibility_lags),
        },
        "documentary_visibility_bins": {
            "measure": "to_date - gold_date",
            "cohort": "non-excluded cases",
            "definitions": _VISIBILITY_BIN_DEFINITIONS,
            "by_law": {
                law: dict(bins) for law, bins in sorted(visibility_bins_by_law.items())
            },
            "all_laws": dict(visibility_bins),
        },
        "measure_definitions": {
            "publication_to_gold_date_days": "gold_date - published_at",
            "documentary_visibility_lag_days": "to_date - gold_date",
        },
        "distribution_cohort": "non-excluded cases",
        "percentile_method": "nearest rank using ceil(p * n)",
        "classification_rules": dict(sorted(manifest.rules.items())),
    }
    if comparable_count + excluded_count != len(manifest.cases):
        raise RuntimeError("lag derivation did not account for every input case")
    return summary, rows


def _visibility_bin(lag_days: int) -> str:
    if lag_days < 0:
        return "before_effective_date"
    if lag_days == 0:
        return "same_day"
    if lag_days <= 7:
        return "days_1_to_7"
    if lag_days <= 30:
        return "days_8_to_30"
    if lag_days <= 180:
        return "days_31_to_180"
    return "days_over_180"


def _parse_case_dates(
    *,
    published_at: str | None,
    gold_date: str | None,
    from_date: str,
    to_date: str,
) -> tuple[tuple[date, date, date, date] | None, str | None]:
    if not gold_date:
        return None, "missing_gold_date"
    if not published_at:
        return None, "missing_publication_date"
    try:
        published = date.fromisoformat(published_at)
        gold = date.fromisoformat(gold_date)
        start = date.fromisoformat(from_date)
        end = date.fromisoformat(to_date)
    except ValueError:
        return None, "invalid_date"
    if start >= end:
        return None, "invalid_window"
    return (published, gold, start, end), None


def _distribution(values: Sequence[int]) -> dict[str, int | float | None]:
    if not values:
        return {
            "count": 0,
            "sum_days": 0,
            "minimum_days": None,
            "p05_days": None,
            "p25_days": None,
            "median_days": None,
            "p75_days": None,
            "p95_days": None,
            "maximum_days": None,
            "mean_days": None,
        }
    ordered = sorted(values)
    count = len(ordered)

    def percentile(proportion: float) -> int:
        return ordered[max(0, math.ceil(proportion * count) - 1)]

    total = sum(ordered)
    return {
        "count": count,
        "sum_days": total,
        "minimum_days": ordered[0],
        "p05_days": percentile(0.05),
        "p25_days": percentile(0.25),
        "median_days": percentile(0.50),
        "p75_days": percentile(0.75),
        "p95_days": percentile(0.95),
        "maximum_days": ordered[-1],
        "mean_days": round(total / count, 6),
    }


def _verify_completed_lag(
    output_dir: Path,
    *,
    expected_manifest_sha256: str,
    expected_application_seal_sha256: str | None,
    expected_run_contract_sha256: str | None,
    require_unbound: bool,
) -> dict[str, Any]:
    completion_path = output_dir / "lag_completion.json"
    if not completion_path.is_file() or completion_path.is_symlink():
        raise FileExistsError(
            f"lag output directory is non-empty and incomplete: {output_dir}"
        )
    completion = _load_json(completion_path)
    if completion.get("schema_version") != _LAG_COMPLETION_SCHEMA:
        raise RuntimeError("lag completion marker has the wrong schema")
    if completion.get("lag_protocol") != _LAG_PROTOCOL:
        raise RuntimeError("lag completion marker has the wrong protocol")
    if completion.get("implementation_sha256") != _implementation_sha256():
        raise RuntimeError("lag result was produced by a different implementation")
    if require_unbound and (
        completion.get("application_seal_sha256") is not None
        or completion.get("run_contract_sha256") is not None
    ):
        raise RuntimeError("standalone lag result is bound to an application run")
    if (
        expected_application_seal_sha256 is not None
        and completion.get("application_seal_sha256")
        != expected_application_seal_sha256
    ):
        raise RuntimeError("lag result belongs to a different application seal")
    if (
        expected_run_contract_sha256 is not None
        and completion.get("run_contract_sha256") != expected_run_contract_sha256
    ):
        raise RuntimeError("lag result belongs to a different run contract")
    manifest_sha256 = completion.get("lag_manifest_sha256")
    _require_sha256(manifest_sha256, label="lag completion manifest")
    if manifest_sha256 != expected_manifest_sha256:
        raise FileExistsError(
            f"lag output directory belongs to a different manifest: {output_dir}"
        )
    expected_artifacts = completion.get("artifact_sha256")
    if not isinstance(expected_artifacts, dict):
        raise RuntimeError("lag completion marker lacks an artifact inventory")
    actual_artifacts = _artifact_hashes(
        output_dir,
        excluded={"lag_completion.json"},
    )
    if expected_artifacts != actual_artifacts:
        raise RuntimeError("lag artifacts changed after completion")

    summary = _load_json(output_dir / "lag_summary.json")
    if summary.get("schema_version") != _LAG_RESULT_SCHEMA:
        raise RuntimeError("lag summary has the wrong schema")
    if summary.get("lag_protocol") != _LAG_PROTOCOL:
        raise RuntimeError("lag summary has the wrong protocol")
    if summary.get("lag_manifest_sha256") != manifest_sha256:
        raise RuntimeError("lag summary is bound to a different manifest")
    for field in (
        "application_seal_sha256",
        "run_contract_sha256",
        "implementation_sha256",
    ):
        if summary.get(field) != completion.get(field):
            raise RuntimeError("lag summary binding differs from completion")
    _verify_summary_arithmetic(summary)
    _verify_csv(output_dir / "lag_cases.csv", summary=summary)
    return summary


def _implementation_sha256() -> str:
    repository_config = (
        Path(__file__).resolve().parents[2] / "configs" / "reviewer.toml"
    )
    return canonical_sha256(
        {
            "protocol_files_sha256": protocol_file_hashes(),
            "runtime_files_sha256": runtime_file_hashes(repository_config),
        }
    )


def _verify_summary_arithmetic(summary: Mapping[str, Any]) -> None:
    input_count = summary.get("input_case_count")
    comparable_count = summary.get("comparable_case_count")
    excluded_count = summary.get("excluded_case_count")
    counts = summary.get("counts")
    exclusions = summary.get("exclusions")
    if not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in (input_count, comparable_count, excluded_count)
    ):
        raise RuntimeError("lag summary counts are invalid")
    if not isinstance(counts, dict) or not isinstance(exclusions, dict):
        raise RuntimeError("lag summary breakdowns are invalid")
    if set(counts) != set(_CATEGORY_NAMES):
        raise RuntimeError("lag summary category set is invalid")
    if any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in [*counts.values(), *exclusions.values()]
    ):
        raise RuntimeError("lag summary breakdown counts are invalid")
    if (
        sum(counts.values()) != comparable_count
        or sum(exclusions.values()) != excluded_count
        or comparable_count + excluded_count != input_count
    ):
        raise RuntimeError("lag summary counts are inconsistent")
    cohort_by_law = summary.get("cohort_counts_by_law")
    if not isinstance(cohort_by_law, dict):
        raise RuntimeError("lag per-law cohort counts are missing")
    cohort_totals = Counter({name: 0 for name in _COHORT_COUNT_NAMES})
    for law, law_counts in cohort_by_law.items():
        if not isinstance(law, str) or not isinstance(law_counts, dict):
            raise RuntimeError("lag per-law cohort counts are invalid")
        if set(law_counts) != set(_COHORT_COUNT_NAMES) or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in law_counts.values()
        ):
            raise RuntimeError(f"lag cohort counts are invalid: {law}")
        if (
            law_counts["excluded_case_count"] + law_counts["comparable_case_count"]
            != law_counts["input_case_count"]
        ):
            raise RuntimeError(f"lag cohort counts are inconsistent: {law}")
        cohort_totals.update(law_counts)
    if dict(cohort_totals) != {
        "input_case_count": input_count,
        "excluded_case_count": excluded_count,
        "comparable_case_count": comparable_count,
    }:
        raise RuntimeError("lag per-law cohort totals are inconsistent")
    distributions = summary.get("distributions")
    if not isinstance(distributions, dict):
        raise RuntimeError("lag summary distributions are missing")
    for name in (
        "publication_to_gold_date_days",
        "documentary_visibility_lag_days",
    ):
        distribution = distributions.get(name)
        if (
            not isinstance(distribution, dict)
            or distribution.get("count") != comparable_count
        ):
            raise RuntimeError(f"lag distribution count is invalid: {name}")
    bins = summary.get("documentary_visibility_bins")
    if not isinstance(bins, dict):
        raise RuntimeError("documentary visibility bins are missing")
    if bins.get("measure") != "to_date - gold_date":
        raise RuntimeError("documentary visibility bin measure is invalid")
    if bins.get("cohort") != "non-excluded cases":
        raise RuntimeError("documentary visibility bin cohort is invalid")
    if bins.get("definitions") != _VISIBILITY_BIN_DEFINITIONS:
        raise RuntimeError("documentary visibility bin definitions are invalid")
    all_laws = bins.get("all_laws")
    by_law = bins.get("by_law")
    if not isinstance(all_laws, dict) or not isinstance(by_law, dict):
        raise RuntimeError("documentary visibility bin breakdowns are invalid")
    if set(by_law) != set(cohort_by_law):
        raise RuntimeError("documentary visibility laws differ from cohort laws")
    _verify_visibility_bin_counts(all_laws, label="all_laws")
    if sum(all_laws.values()) != comparable_count:
        raise RuntimeError("documentary visibility bins have the wrong total")
    aggregate = Counter({name: 0 for name in _VISIBILITY_BIN_NAMES})
    for law, law_counts in by_law.items():
        if not isinstance(law, str) or not isinstance(law_counts, dict):
            raise RuntimeError("documentary visibility law bins are invalid")
        _verify_visibility_bin_counts(law_counts, label=law)
        if sum(law_counts.values()) != cohort_by_law[law]["comparable_case_count"]:
            raise RuntimeError(
                f"documentary visibility law bins have the wrong total: {law}"
            )
        aggregate.update(law_counts)
    if dict(aggregate) != all_laws:
        raise RuntimeError("documentary visibility law bins are inconsistent")


def _verify_visibility_bin_counts(
    counts: Mapping[str, Any],
    *,
    label: str,
) -> None:
    if set(counts) != set(_VISIBILITY_BIN_NAMES):
        raise RuntimeError(f"documentary visibility bin set is invalid: {label}")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in counts.values()
    ):
        raise RuntimeError(f"documentary visibility bin count is invalid: {label}")


def _verify_csv(path: Path, *, summary: Mapping[str, Any]) -> None:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _CSV_FIELDS:
            raise RuntimeError("lag CSV has the wrong columns")
        rows = list(reader)
    if len(rows) != summary["input_case_count"]:
        raise RuntimeError("lag CSV row count differs from the summary")
    included = [row for row in rows if row["included_in_distribution"] == "True"]
    excluded = [row for row in rows if row["included_in_distribution"] == "False"]
    if len(included) != summary["comparable_case_count"]:
        raise RuntimeError("lag CSV comparable count differs from the summary")
    if len(excluded) != summary["excluded_case_count"]:
        raise RuntimeError("lag CSV exclusion count differs from the summary")
    csv_categories = Counter({name: 0 for name in _CATEGORY_NAMES})
    csv_categories.update(row["category"] for row in included)
    csv_exclusions = Counter(row["exclusion_reason"] for row in excluded)
    if dict(sorted(csv_categories.items())) != summary["counts"]:
        raise RuntimeError("lag CSV categories differ from the summary")
    if dict(sorted(csv_exclusions.items())) != summary["exclusions"]:
        raise RuntimeError("lag CSV exclusions differ from the summary")
    csv_cohorts: dict[str, dict[str, int]] = {}
    for row in rows:
        counts = csv_cohorts.setdefault(
            row["law"],
            dict.fromkeys(_COHORT_COUNT_NAMES, 0),
        )
        counts["input_case_count"] += 1
        if row["included_in_distribution"] == "True":
            counts["comparable_case_count"] += 1
        else:
            counts["excluded_case_count"] += 1
    if dict(sorted(csv_cohorts.items())) != summary["cohort_counts_by_law"]:
        raise RuntimeError("lag CSV per-law cohorts differ from the summary")
    csv_bins: Counter[str] = Counter({name: 0 for name in _VISIBILITY_BIN_NAMES})
    csv_bins_by_law: dict[str, Counter[str]] = {}
    for row in included:
        try:
            lag_days = int(row["documentary_visibility_lag_days"])
        except ValueError as exc:
            raise RuntimeError("lag CSV has an invalid visibility lag") from exc
        name = _visibility_bin(lag_days)
        csv_bins[name] += 1
        law_bins = csv_bins_by_law.setdefault(
            row["law"],
            Counter({bin_name: 0 for bin_name in _VISIBILITY_BIN_NAMES}),
        )
        law_bins[name] += 1
    expected_bins = summary["documentary_visibility_bins"]
    if dict(csv_bins) != expected_bins["all_laws"]:
        raise RuntimeError("lag CSV visibility bins differ from the summary")
    if {
        law: dict(counts) for law, counts in sorted(csv_bins_by_law.items())
    } != expected_bins["by_law"]:
        raise RuntimeError("lag CSV law visibility bins differ from the summary")


def _artifact_hashes(root: Path, *, excluded: set[str]) -> dict[str, str]:
    artifacts: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"lag output contains a symlink: {path}")
        relative = path.relative_to(root).as_posix()
        if path.is_file() and relative not in excluded:
            artifacts[relative] = sha256_file(path)
    return artifacts


def _load_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON file: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON file must contain an object: {path}")
    return payload


def _require_sha256(value: Any, *, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{label} sha256 is invalid")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _atomic_write_csv(
    path: Path,
    *,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = ["reproduce_lag", "verify_lag_result"]
