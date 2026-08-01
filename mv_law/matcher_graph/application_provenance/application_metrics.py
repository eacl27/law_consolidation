from __future__ import annotations

from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz.distance import Levenshtein

from mv_law.consolidated.artifacts import (
    PreparedConsolidatedDiff,
    PreparedDiffTargetEvidence,
)
from mv_law.consolidated.elements import LawElementDifference
from mv_law.matcher_graph.application_provenance.diffs import (
    load_actual_canonical_prepared_diff,
)
from mv_law.matcher_graph.application_provenance.metrics import (
    ApplicationScopedDiffMetrics,
    _direct_evidence_by_metric_key,
    _normalize_text,
    _token_edit_distance,
    canonical_vs_consolidated_metric_key,
    compute_scoped_application_metrics,
)
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationPathTrace,
    ApplicationRunResult,
    ApplicationWindowTrace,
)
from mv_law.matcher_graph.application_provenance.trace_io import safe_name

EVALUABLE_APPLICATION_STATUSES = {
    "applied",
    "applied_no_effect",
    "covered_by_other_path",
    "true_no_effect",
    "partial_applied",
}
_JOINT_APPLICATION_STATUS = "applied"
_JOINT_TEXT_KINDS = {
    LawElementDifference.ADDED,
    LawElementDifference.MODIFIED_DIRECTLY,
}
_DIRECT_CHANGE_KINDS = {
    LawElementDifference.ADDED,
    LawElementDifference.REMOVED,
    LawElementDifference.MODIFIED_DIRECTLY,
}

APPLIED_UNIT_JOINT_METRIC_DEFINITION: Final[dict[str, Any]] = {
    "definition_id": "exact_targets_kind_and_own_text_v1",
    "population": "application path traces whose final status is exactly applied",
    "counting_unit": "applied amendment unit attributed to its final application window",
    "target_set": (
        "non-empty expected direct-target keys must exactly equal both the prepared "
        "path artifact and its durable path-local trace after canonical_v1 key normalization"
    ),
    "change_kind": "every expected direct target must match the canonical actual change kind",
    "text_scope": "after_own_text for added and modified_directly targets only",
    "strict_exact": "Unicode whitespace runs collapsed to one space and ends stripped",
    "raw_character_distance": "Unicode-code-point Levenshtein distance; whitespace counts",
    "whitespace_character_distance": (
        "Unicode-code-point Levenshtein distance after strict whitespace normalization"
    ),
    "token_distance": (
        "case-folded token Levenshtein using parenthesized alphanumeric markers, word "
        "sequences, and individual non-whitespace punctuation as tokens"
    ),
    "multi_target_rule": "unit distance is the maximum distance over all text-applicable targets",
    "not_applicable": "kind-correct removal-only units",
    "indeterminate": (
        "missing prepared path artifact, trace/artifact direct-set disagreement, empty expected "
        "target set, or missing/empty actual or predicted applicable local text"
    ),
}

THESIS_LOCAL_TEXT_METRIC_DEFINITION: Final[dict[str, Any]] = {
    "definition_id": "thesis_whitespace_exact_token_distance_v2",
    "population": (
        "all structurally aligned direct-target address pairs with exact target overlap, "
        "matching change kind, and non-empty actual and predicted local text"
    ),
    "counting_unit": "direct-target application element address/text pair",
    "text_scope": "after_own_text for added and modified_directly targets only",
    "strict_exact": "Unicode whitespace runs collapsed to one space and ends stripped",
    "near_exact": "case-folded token Levenshtein distance at most two",
    "tokenization": (
        "parenthesized alphanumeric markers, word sequences, and individual "
        "non-whitespace punctuation; whitespace separates tokens"
    ),
    "unit_aggregation": "none; buckets count address/text pairs, not amendment units",
}


class AppliedUnitJointMetrics(BaseModel):
    """Strict, per-unit joint structure/kind/local-text diagnostics."""

    model_config = ConfigDict(extra="forbid")

    applied_unit_count: int = 0
    target_set_exact_unit_count: int = 0
    target_set_nonexact_unit_count: int = 0
    target_set_indeterminate_unit_count: int = 0
    kind_mismatch_unit_count: int = 0
    text_not_applicable_unit_count: int = 0
    text_indeterminate_unit_count: int = 0
    text_comparable_unit_count: int = 0
    whitespace_exact_unit_count: int = 0
    raw_character_distance_0_unit_count: int = 0
    raw_character_distance_1_unit_count: int = 0
    raw_character_distance_2_unit_count: int = 0
    raw_character_distance_gt2_unit_count: int = 0
    whitespace_character_distance_0_unit_count: int = 0
    whitespace_character_distance_1_unit_count: int = 0
    whitespace_character_distance_2_unit_count: int = 0
    whitespace_character_distance_gt2_unit_count: int = 0
    token_distance_0_unit_count: int = 0
    token_distance_1_unit_count: int = 0
    token_distance_2_unit_count: int = 0
    token_distance_gt2_unit_count: int = 0


class ApplicationMetricsWindowReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_key: str
    law: str
    from_date: str
    to_date: str
    predicted_diff_path: str | None = None
    predicted_path_diff_count: int = 0
    actual_from_xml_path: str | None = None
    actual_to_xml_path: str | None = None
    availability: dict[str, bool] = Field(default_factory=dict)
    metrics: ApplicationScopedDiffMetrics
    evaluable_metrics: ApplicationScopedDiffMetrics
    joint_metrics: AppliedUnitJointMetrics = Field(
        default_factory=AppliedUnitJointMetrics
    )


class ApplicationMetricsReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "application_metrics_v1"
    application_report_path: str
    application_output_dir: str
    summary: dict[str, Any] = Field(default_factory=dict)
    windows: list[ApplicationMetricsWindowReport] = Field(default_factory=list)


def build_application_metrics_report(
    *,
    application_report_path: Path,
) -> ApplicationMetricsReport:
    application_report_path = application_report_path.resolve()
    application_run = ApplicationRunResult.model_validate_json(
        application_report_path.read_text(encoding="utf-8")
    )
    application_output_dir = _application_output_dir(
        application_run, application_report_path=application_report_path
    )
    windows = [
        _build_window_metrics(
            window_trace=window_trace,
            application_output_dir=application_output_dir,
        )
        for window_trace in application_run.windows
    ]
    return ApplicationMetricsReport(
        application_report_path=str(application_report_path),
        application_output_dir=str(application_output_dir),
        summary=_aggregate_summary(windows),
        windows=windows,
    )


def write_application_metrics_report(
    report: ApplicationMetricsReport,
    *,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "application_metrics_report.json").write_text(
        report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "application_metrics_summary.json").write_text(
        _json_dump(report.summary),
        encoding="utf-8",
    )
    (output_dir / "application_metrics_by_window.json").write_text(
        _json_dump([window.model_dump(mode="json") for window in report.windows]),
        encoding="utf-8",
    )


def _build_window_metrics(
    *,
    window_trace: ApplicationWindowTrace,
    application_output_dir: Path,
) -> ApplicationMetricsWindowReport:
    window = window_trace.window
    gold_keys = {
        canonical_vs_consolidated_metric_key(key)
        for source_unit in window.source_units
        for key in source_unit.expected_target_keys
    }
    predicted_full, predicted_diff_path = _load_full_predicted_diff(
        window_trace=window_trace,
        application_output_dir=application_output_dir,
    )
    path_diffs = _load_path_predicted_diffs(
        window_trace=window_trace,
        application_output_dir=application_output_dir,
        path_traces=window_trace.path_traces,
    )
    path_attribution_available = len(path_diffs) == len(window.source_units)
    if path_attribution_available:
        predicted_eval = _merge_predicted_diffs(
            diffs=path_diffs,
            fallback=predicted_full,
        )
        text_metrics_available = _has_text_evidence(predicted_eval)
    else:
        predicted_eval = _legacy_predicted_diff(window_trace=window_trace)
        text_metrics_available = False
    actual = load_actual_canonical_prepared_diff(window.diff_path)
    metrics = compute_scoped_application_metrics(
        full_predicted_diff=predicted_full,
        predicted_eval_diff=predicted_eval,
        actual_diff=actual,
        gold_keys=gold_keys,
        path_attribution_available=path_attribution_available,
        text_metrics_available=text_metrics_available,
        key_normalizer=canonical_vs_consolidated_metric_key,
        key_normalization_name="canonical_v1",
    )
    evaluable_path_traces = [
        path_trace
        for path_trace in window_trace.path_traces
        if path_trace.status in EVALUABLE_APPLICATION_STATUSES
    ]
    evaluable_path_diffs = _load_path_predicted_diffs(
        window_trace=window_trace,
        application_output_dir=application_output_dir,
        path_traces=evaluable_path_traces,
    )
    evaluable_path_attribution_available = len(evaluable_path_diffs) == len(
        evaluable_path_traces
    )
    evaluable_predicted = _merge_predicted_diffs(
        diffs=evaluable_path_diffs,
        fallback=predicted_full,
    )
    evaluable_text_metrics_available = (
        evaluable_path_attribution_available and _has_text_evidence(evaluable_predicted)
    )
    evaluable_gold_keys = {
        canonical_vs_consolidated_metric_key(key)
        for path_trace in evaluable_path_traces
        for key in path_trace.expected_target_keys
    }
    evaluable_metrics = compute_scoped_application_metrics(
        full_predicted_diff=predicted_full,
        predicted_eval_diff=evaluable_predicted,
        actual_diff=actual,
        gold_keys=evaluable_gold_keys,
        path_attribution_available=evaluable_path_attribution_available,
        text_metrics_available=evaluable_text_metrics_available,
        key_normalizer=canonical_vs_consolidated_metric_key,
        key_normalization_name="canonical_v1",
    )
    joint_metrics = _compute_applied_unit_joint_metrics(
        window_trace=window_trace,
        application_output_dir=application_output_dir,
        actual=actual,
    )
    return ApplicationMetricsWindowReport(
        window_key=window.window_key,
        law=window.law,
        from_date=window.from_date,
        to_date=window.to_date,
        predicted_diff_path=None
        if predicted_diff_path is None
        else str(predicted_diff_path),
        predicted_path_diff_count=len(path_diffs),
        actual_from_xml_path=actual.from_structure_path or None,
        actual_to_xml_path=actual.to_structure_path or None,
        availability={
            "path_attribution": path_attribution_available,
            "text_metrics": text_metrics_available,
            "evaluable_path_attribution": (evaluable_path_attribution_available),
            "evaluable_text_metrics": evaluable_text_metrics_available,
        },
        metrics=metrics,
        evaluable_metrics=evaluable_metrics,
        joint_metrics=joint_metrics,
    )


def _application_output_dir(
    application_run: ApplicationRunResult,
    *,
    application_report_path: Path,
) -> Path:
    output_dir = Path(application_run.output_dir)
    if not output_dir.is_absolute():
        output_dir = application_report_path.parent / output_dir
    if output_dir.exists():
        return output_dir.resolve()
    return application_report_path.parent


def _load_full_predicted_diff(
    *,
    window_trace: ApplicationWindowTrace,
    application_output_dir: Path,
) -> tuple[PreparedConsolidatedDiff, Path | None]:
    candidate_paths = []
    if window_trace.predicted_diff_path:
        candidate_paths.append(
            _resolve_output_artifact(
                window_trace.predicted_diff_path,
                application_output_dir=application_output_dir,
            )
        )
    candidate_paths.append(
        application_output_dir
        / "predicted_diffs"
        / f"{safe_name(window_trace.window.window_key)}.prepared_diff.json"
    )
    for path in candidate_paths:
        if path.exists():
            return PreparedConsolidatedDiff.model_validate_json(
                path.read_text(encoding="utf-8")
            ), path
    return _legacy_predicted_diff(window_trace=window_trace), None


def _load_path_predicted_diffs(
    *,
    window_trace: ApplicationWindowTrace,
    application_output_dir: Path,
    path_traces: list[ApplicationPathTrace],
) -> list[PreparedConsolidatedDiff]:
    out: list[PreparedConsolidatedDiff] = []
    for path_trace in path_traces:
        predicted = _load_path_predicted_diff(
            window_trace=window_trace,
            application_output_dir=application_output_dir,
            path_trace=path_trace,
        )
        if predicted is not None:
            out.append(predicted)
    return out


def _load_path_predicted_diff(
    *,
    window_trace: ApplicationWindowTrace,
    application_output_dir: Path,
    path_trace: ApplicationPathTrace,
) -> PreparedConsolidatedDiff | None:
    candidate_paths = []
    if path_trace.predicted_diff_path:
        candidate_paths.append(
            _resolve_output_artifact(
                path_trace.predicted_diff_path,
                application_output_dir=application_output_dir,
            )
        )
    candidate_paths.append(
        application_output_dir
        / "predicted_path_diffs"
        / safe_name(window_trace.window.window_key)
        / f"{_source_key_artifact_name(path_trace.document_id, path_trace.unit_id)}.prepared_diff.json"
    )
    for path in candidate_paths:
        if path.exists():
            return PreparedConsolidatedDiff.model_validate_json(
                path.read_text(encoding="utf-8")
            )
    return None


def _resolve_output_artifact(
    raw_path: str,
    *,
    application_output_dir: Path,
) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    resolved = (application_output_dir / path).resolve()
    if not resolved.is_relative_to(application_output_dir.resolve()):
        raise ValueError(f"application artifact path escapes output: {raw_path!r}")
    return resolved


def _legacy_predicted_diff(
    *, window_trace: ApplicationWindowTrace
) -> PreparedConsolidatedDiff:
    return PreparedConsolidatedDiff(
        law=window_trace.window.law,
        from_date=window_trace.window.from_date,
        to_date=window_trace.window.to_date,
        from_structure_path="",
        to_structure_path="",
        changed_target_keys=list(window_trace.predicted_diff),
        target_evidence={
            key: PreparedDiffTargetEvidence(change_kind=LawElementDifference(value))
            for key, value in window_trace.predicted_diff.items()
        },
    )


def _merge_predicted_diffs(
    *,
    diffs: list[PreparedConsolidatedDiff],
    fallback: PreparedConsolidatedDiff,
) -> PreparedConsolidatedDiff:
    keys: list[str] = []
    evidence: dict[str, PreparedDiffTargetEvidence] = {}
    for diff in diffs:
        for key in diff.changed_target_keys:
            if key in evidence or key not in diff.target_evidence:
                continue
            keys.append(key)
            evidence[key] = diff.target_evidence[key]
    return PreparedConsolidatedDiff(
        law=fallback.law,
        from_date=fallback.from_date,
        to_date=fallback.to_date,
        from_structure_path=fallback.from_structure_path,
        to_structure_path=fallback.to_structure_path,
        changed_target_keys=keys,
        target_evidence=evidence,
    )


def _has_text_evidence(diff: PreparedConsolidatedDiff) -> bool:
    return any(
        evidence.after_own_text is not None
        or evidence.before_own_text is not None
        or evidence.after_text is not None
        or evidence.before_text is not None
        for evidence in diff.target_evidence.values()
    )


def _compute_applied_unit_joint_metrics(
    *,
    window_trace: ApplicationWindowTrace,
    application_output_dir: Path,
    actual: PreparedConsolidatedDiff,
) -> AppliedUnitJointMetrics:
    """Score the conjunction of target set, kind, and local text per applied unit.

    A unit becomes text-comparable only after its normalized direct-target set
    exactly matches the expected set and every target's change kind matches the
    canonical actual diff. Added and directly modified targets compare
    ``after_own_text``; removal-only units are explicitly not applicable.
    """

    metrics = AppliedUnitJointMetrics()
    actual_evidence = _joint_direct_evidence(actual)
    for path_trace in window_trace.path_traces:
        if path_trace.status != _JOINT_APPLICATION_STATUS:
            continue
        metrics.applied_unit_count += 1
        predicted = _load_path_predicted_diff(
            window_trace=window_trace,
            application_output_dir=application_output_dir,
            path_trace=path_trace,
        )
        if predicted is None:
            metrics.target_set_indeterminate_unit_count += 1
            continue
        predicted_evidence = _joint_direct_evidence(predicted)
        artifact_keys = set(predicted_evidence)
        trace_keys = _joint_trace_direct_keys(path_trace)
        if trace_keys is None or trace_keys != artifact_keys:
            # A stale or mismatched trace must never be silently accepted as
            # exact merely because the prepared path artifact looks plausible.
            metrics.target_set_indeterminate_unit_count += 1
            continue
        expected_keys = {
            canonical_vs_consolidated_metric_key(key)
            for key in path_trace.expected_target_keys
        }
        if not expected_keys:
            metrics.target_set_indeterminate_unit_count += 1
            continue
        if artifact_keys != expected_keys:
            metrics.target_set_nonexact_unit_count += 1
            continue
        metrics.target_set_exact_unit_count += 1

        target_pairs: list[
            tuple[PreparedDiffTargetEvidence, PreparedDiffTargetEvidence]
        ] = []
        kind_mismatch = False
        for key in sorted(expected_keys):
            predicted_target = predicted_evidence.get(key)
            actual_target = actual_evidence.get(key)
            if (
                predicted_target is None
                or actual_target is None
                or predicted_target.change_kind != actual_target.change_kind
            ):
                kind_mismatch = True
                break
            if actual_target.change_kind in _JOINT_TEXT_KINDS:
                target_pairs.append((predicted_target, actual_target))
        if kind_mismatch:
            metrics.kind_mismatch_unit_count += 1
            continue
        if not target_pairs:
            metrics.text_not_applicable_unit_count += 1
            continue

        raw_distances: list[int] = []
        whitespace_distances: list[int] = []
        token_distances: list[int] = []
        for predicted_target, actual_target in target_pairs:
            predicted_text = predicted_target.after_own_text
            actual_text = actual_target.after_own_text
            if _joint_missing_text(predicted_text) or _joint_missing_text(actual_text):
                break
            predicted_text = predicted_text or ""
            actual_text = actual_text or ""
            predicted_whitespace = _joint_normalize_whitespace(predicted_text)
            actual_whitespace = _joint_normalize_whitespace(actual_text)
            raw_distances.append(int(Levenshtein.distance(predicted_text, actual_text)))
            whitespace_distances.append(
                int(Levenshtein.distance(predicted_whitespace, actual_whitespace))
            )
            token_distances.append(_token_edit_distance(predicted_text, actual_text))
        if len(raw_distances) != len(target_pairs):
            metrics.text_indeterminate_unit_count += 1
            continue

        metrics.text_comparable_unit_count += 1
        raw_max = max(raw_distances)
        whitespace_max = max(whitespace_distances)
        token_max = max(token_distances)
        if whitespace_max == 0:
            metrics.whitespace_exact_unit_count += 1
        _increment_joint_distance_bucket(metrics, prefix="raw_character", value=raw_max)
        _increment_joint_distance_bucket(
            metrics,
            prefix="whitespace_character",
            value=whitespace_max,
        )
        _increment_joint_distance_bucket(metrics, prefix="token", value=token_max)
    return metrics


def _joint_direct_evidence(
    diff: PreparedConsolidatedDiff,
) -> dict[str, PreparedDiffTargetEvidence]:
    return _direct_evidence_by_metric_key(
        diff,
        key_normalizer=canonical_vs_consolidated_metric_key,
    )


def _joint_trace_direct_keys(path_trace: ApplicationPathTrace) -> set[str] | None:
    keys: set[str] = set()
    for key, raw_kind in path_trace.path_local_diff.items():
        try:
            kind = LawElementDifference(raw_kind)
        except ValueError:
            return None
        if kind in _DIRECT_CHANGE_KINDS:
            keys.add(canonical_vs_consolidated_metric_key(key))
    return keys


def _joint_missing_text(text: str | None) -> bool:
    return text is None or _normalize_text(text) == ""


def _joint_normalize_whitespace(text: str) -> str:
    return _normalize_text(text)


def _increment_joint_distance_bucket(
    metrics: AppliedUnitJointMetrics,
    *,
    prefix: str,
    value: int,
) -> None:
    bucket = str(value) if value <= 2 else "gt2"
    field_name = f"{prefix}_distance_{bucket}_unit_count"
    setattr(metrics, field_name, int(getattr(metrics, field_name)) + 1)


def _aggregate_summary(windows: list[ApplicationMetricsWindowReport]) -> dict[str, Any]:
    count_fields = [
        "gold_key_count",
        "predicted_eval_key_count",
        "actual_canonical_direct_key_count",
        "direct_key_overlap_count",
        "direct_key_missing_count",
        "direct_key_extra_count",
        "paragraph_relative_key_gold_count",
        "paragraph_relative_key_predicted_count",
        "paragraph_relative_key_overlap_count",
        "paragraph_relative_key_missing_count",
        "paragraph_relative_key_extra_count",
        "gold_missing_in_actual_count",
        "actual_outside_gold_direct_key_count",
        "change_kind_compared_count",
        "change_kind_match_count",
        "change_kind_mismatch_count",
        "own_text_eligible_count",
        "own_text_compared_count",
        "own_text_exact_match_count",
        "own_text_normalized_exact_match_count",
        "own_text_low_similarity_count",
        "own_text_empty_mismatch_count",
        "paragraph_text_clean_eligible_count",
        "paragraph_text_clean_compared_count",
        "paragraph_text_clean_exact_match_count",
        "paragraph_text_clean_normalized_exact_match_count",
        "paragraph_text_clean_low_similarity_count",
        "paragraph_text_clean_empty_mismatch_count",
        "paragraph_text_mixed_count",
    ]
    summary: dict[str, Any] = {
        "window_count": len(windows),
        "path_attribution_available_window_count": sum(
            1 for window in windows if window.availability.get("path_attribution")
        ),
        "text_metrics_available_window_count": sum(
            1 for window in windows if window.availability.get("text_metrics")
        ),
        "evaluable_path_attribution_available_window_count": sum(
            1
            for window in windows
            if window.availability.get("evaluable_path_attribution")
        ),
        "evaluable_text_metrics_available_window_count": sum(
            1 for window in windows if window.availability.get("evaluable_text_metrics")
        ),
    }
    for field_name in count_fields:
        summary[field_name] = sum(
            int(getattr(window.metrics, field_name)) for window in windows
        )
        summary[f"evaluable_{field_name}"] = sum(
            int(getattr(window.evaluable_metrics, field_name)) for window in windows
        )
    joint_count_fields = list(AppliedUnitJointMetrics.model_fields)
    for field_name in joint_count_fields:
        summary[f"joint_{field_name}"] = sum(
            int(getattr(window.joint_metrics, field_name)) for window in windows
        )
    for bucket in ("0", "1", "2"):
        summary[f"own_text_token_edit_distance_{bucket}_count"] = sum(
            int(
                window.metrics.own_text_token_edit_distance_bucket_counts.get(bucket, 0)
            )
            for window in windows
        )
        summary[f"evaluable_own_text_token_edit_distance_{bucket}_count"] = sum(
            int(
                window.evaluable_metrics.own_text_token_edit_distance_bucket_counts.get(
                    bucket,
                    0,
                )
            )
            for window in windows
        )
    summary["own_text_token_edit_distance_gt2_count"] = sum(
        int(count)
        for window in windows
        for bucket, count in window.metrics.own_text_token_edit_distance_bucket_counts.items()
        if bucket not in {"0", "1", "2"}
    )
    summary["evaluable_own_text_token_edit_distance_gt2_count"] = sum(
        int(count)
        for window in windows
        for bucket, count in window.evaluable_metrics.own_text_token_edit_distance_bucket_counts.items()
        if bucket not in {"0", "1", "2"}
    )
    summary["direct_key_recall"] = _ratio(
        summary["direct_key_overlap_count"], summary["gold_key_count"]
    )
    if summary["path_attribution_available_window_count"] == summary["window_count"]:
        summary["direct_key_precision"] = _ratio(
            summary["direct_key_overlap_count"],
            summary["predicted_eval_key_count"],
        )
    else:
        summary["direct_key_precision"] = None
    summary["direct_key_f1"] = _f1(
        precision=summary["direct_key_precision"],
        recall=summary["direct_key_recall"],
    )
    summary["paragraph_relative_key_recall"] = _ratio(
        summary["paragraph_relative_key_overlap_count"],
        summary["paragraph_relative_key_gold_count"],
    )
    if summary["path_attribution_available_window_count"] == summary["window_count"]:
        summary["paragraph_relative_key_precision"] = _ratio(
            summary["paragraph_relative_key_overlap_count"],
            summary["paragraph_relative_key_predicted_count"],
        )
    else:
        summary["paragraph_relative_key_precision"] = None
    summary["paragraph_relative_key_f1"] = _f1(
        precision=summary["paragraph_relative_key_precision"],
        recall=summary["paragraph_relative_key_recall"],
    )
    summary["evaluable_direct_key_recall"] = _ratio(
        summary["evaluable_direct_key_overlap_count"],
        summary["evaluable_gold_key_count"],
    )
    if (
        summary["evaluable_path_attribution_available_window_count"]
        == summary["window_count"]
    ):
        summary["evaluable_direct_key_precision"] = _ratio(
            summary["evaluable_direct_key_overlap_count"],
            summary["evaluable_predicted_eval_key_count"],
        )
    else:
        summary["evaluable_direct_key_precision"] = None
    summary["evaluable_direct_key_f1"] = _f1(
        precision=summary["evaluable_direct_key_precision"],
        recall=summary["evaluable_direct_key_recall"],
    )
    summary["evaluable_paragraph_relative_key_recall"] = _ratio(
        summary["evaluable_paragraph_relative_key_overlap_count"],
        summary["evaluable_paragraph_relative_key_gold_count"],
    )
    if (
        summary["evaluable_path_attribution_available_window_count"]
        == summary["window_count"]
    ):
        summary["evaluable_paragraph_relative_key_precision"] = _ratio(
            summary["evaluable_paragraph_relative_key_overlap_count"],
            summary["evaluable_paragraph_relative_key_predicted_count"],
        )
    else:
        summary["evaluable_paragraph_relative_key_precision"] = None
    summary["evaluable_paragraph_relative_key_f1"] = _f1(
        precision=summary["evaluable_paragraph_relative_key_precision"],
        recall=summary["evaluable_paragraph_relative_key_recall"],
    )
    summary["change_kind_accuracy"] = _ratio(
        summary["change_kind_match_count"],
        summary["change_kind_compared_count"],
    )
    summary["own_text_exact_match_rate"] = _ratio(
        summary["own_text_exact_match_count"],
        summary["own_text_compared_count"],
    )
    summary["own_text_normalized_exact_match_rate"] = _ratio(
        summary["own_text_normalized_exact_match_count"],
        summary["own_text_compared_count"],
    )
    summary["paragraph_text_clean_exact_match_rate"] = _ratio(
        summary["paragraph_text_clean_exact_match_count"],
        summary["paragraph_text_clean_compared_count"],
    )
    summary["paragraph_text_clean_normalized_exact_match_rate"] = _ratio(
        summary["paragraph_text_clean_normalized_exact_match_count"],
        summary["paragraph_text_clean_compared_count"],
    )
    return summary


def _source_key_artifact_name(document_id: str | None, unit_id: str) -> str:
    return f"{safe_name(document_id or 'doc')}__{safe_name(unit_id)}"


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 3)


def _f1(*, precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 3)


def _json_dump(payload: Any) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"


__all__ = [
    "APPLIED_UNIT_JOINT_METRIC_DEFINITION",
    "ApplicationMetricsReport",
    "ApplicationMetricsWindowReport",
    "AppliedUnitJointMetrics",
    "THESIS_LOCAL_TEXT_METRIC_DEFINITION",
    "build_application_metrics_report",
    "write_application_metrics_report",
]
