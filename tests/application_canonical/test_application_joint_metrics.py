from __future__ import annotations

from pathlib import Path

from mv_law.consolidated.artifacts import (
    PreparedConsolidatedDiff,
    PreparedDiffTargetEvidence,
)
from mv_law.consolidated.elements import LawElementDifference
from mv_law.matcher_graph.application_provenance.application_metrics import (
    ApplicationMetricsWindowReport,
    THESIS_LOCAL_TEXT_METRIC_DEFINITION,
    _aggregate_summary,
    _compute_applied_unit_joint_metrics,
)
from mv_law.matcher_graph.application_provenance.metrics import (
    ApplicationScopedDiffMetrics,
)
from mv_law.matcher_graph.application_provenance.models import (
    ApplicationPathTrace,
    ApplicationWindow,
    ApplicationWindowTrace,
)


def _evidence(
    kind: LawElementDifference,
    text: str | None = None,
) -> PreparedDiffTargetEvidence:
    return PreparedDiffTargetEvidence(change_kind=kind, after_own_text=text)


def _diff(
    evidence: dict[str, PreparedDiffTargetEvidence],
) -> PreparedConsolidatedDiff:
    return PreparedConsolidatedDiff(
        law="BGB",
        from_date="2020-01-01",
        to_date="2020-01-02",
        from_structure_path="from.json",
        to_structure_path="to.json",
        changed_target_keys=list(evidence),
        target_evidence=evidence,
    )


def _path(
    *,
    unit_id: str,
    evidence: dict[str, PreparedDiffTargetEvidence],
    output_dir: Path,
    expected: list[str] | None = None,
    trace_diff: dict[str, str] | None = None,
) -> ApplicationPathTrace:
    artifact_name = f"{unit_id}.prepared_diff.json"
    (output_dir / artifact_name).write_text(
        _diff(evidence).model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return ApplicationPathTrace(
        unit_id=unit_id,
        status="applied",
        expected_target_keys=list(evidence) if expected is None else expected,
        predicted_diff_path=artifact_name,
        path_local_diff=(
            {key: value.change_kind.value for key, value in evidence.items()}
            if trace_diff is None
            else trace_diff
        ),
    )


def _window_trace(paths: list[ApplicationPathTrace]) -> ApplicationWindowTrace:
    return ApplicationWindowTrace(
        window=ApplicationWindow(
            law="BGB",
            from_date="2020-01-01",
            to_date="2020-01-02",
            diff_path="actual.prepared_diff.json",
        ),
        path_traces=paths,
    )


def test_joint_metrics_require_every_target_and_bucket_by_maximum_distance(
    tmp_path: Path,
) -> None:
    actual = _diff(
        {
            "Paragraph:1": _evidence(
                LawElementDifference.MODIFIED_DIRECTLY, "Alpha beta"
            ),
            "Paragraph:2": _evidence(
                LawElementDifference.MODIFIED_DIRECTLY, "one two three"
            ),
            "Paragraph:3": _evidence(LawElementDifference.REMOVED),
            "Paragraph:4": _evidence(LawElementDifference.ADDED, "actual"),
            "Paragraph:5": _evidence(LawElementDifference.ADDED, "text"),
            "Paragraph:6": _evidence(LawElementDifference.ADDED),
        }
    )
    paths = [
        _path(
            unit_id="whitespace",
            evidence={
                "Paragraph:1": _evidence(
                    LawElementDifference.MODIFIED_DIRECTLY,
                    "Alpha  beta",
                )
            },
            output_dir=tmp_path,
        ),
        _path(
            unit_id="multi-target",
            evidence={
                "Paragraph:1": _evidence(
                    LawElementDifference.MODIFIED_DIRECTLY,
                    "Alpha zeta",
                ),
                "Paragraph:2": _evidence(
                    LawElementDifference.MODIFIED_DIRECTLY,
                    "one four five",
                ),
            },
            output_dir=tmp_path,
        ),
        _path(
            unit_id="removal",
            evidence={"Paragraph:3": _evidence(LawElementDifference.REMOVED)},
            output_dir=tmp_path,
        ),
        _path(
            unit_id="missing-text",
            evidence={"Paragraph:4": _evidence(LawElementDifference.ADDED, "  ")},
            output_dir=tmp_path,
        ),
        _path(
            unit_id="wrong-kind",
            evidence={"Paragraph:5": _evidence(LawElementDifference.REMOVED)},
            output_dir=tmp_path,
        ),
        _path(
            unit_id="missing-actual-text",
            evidence={"Paragraph:6": _evidence(LawElementDifference.ADDED, "present")},
            output_dir=tmp_path,
        ),
        _path(
            unit_id="wrong-target",
            evidence={"Paragraph:99": _evidence(LawElementDifference.ADDED, "x")},
            output_dir=tmp_path,
            expected=["Paragraph:5"],
        ),
        _path(
            unit_id="trace-disagreement",
            evidence={"Paragraph:5": _evidence(LawElementDifference.ADDED, "text")},
            output_dir=tmp_path,
            trace_diff={"Paragraph:6": "added"},
        ),
        _path(
            unit_id="empty-expected",
            evidence={},
            output_dir=tmp_path,
        ),
    ]

    metrics = _compute_applied_unit_joint_metrics(
        window_trace=_window_trace(paths),
        application_output_dir=tmp_path,
        actual=actual,
    )

    assert metrics.applied_unit_count == 9
    assert metrics.target_set_exact_unit_count == 6
    assert metrics.target_set_nonexact_unit_count == 1
    assert metrics.target_set_indeterminate_unit_count == 2
    assert metrics.kind_mismatch_unit_count == 1
    assert metrics.text_not_applicable_unit_count == 1
    assert metrics.text_indeterminate_unit_count == 2
    assert metrics.text_comparable_unit_count == 2
    assert metrics.whitespace_exact_unit_count == 1
    assert metrics.raw_character_distance_1_unit_count == 1
    assert metrics.raw_character_distance_gt2_unit_count == 1
    assert metrics.whitespace_character_distance_0_unit_count == 1
    assert metrics.whitespace_character_distance_gt2_unit_count == 1
    assert metrics.token_distance_0_unit_count == 1
    assert metrics.token_distance_2_unit_count == 1


def test_joint_aggregate_fields_are_integer_counts_with_bucket_identities(
    tmp_path: Path,
) -> None:
    actual = _diff(
        {
            "Paragraph:1": _evidence(LawElementDifference.ADDED, "one two"),
            "Paragraph:2": _evidence(LawElementDifference.ADDED, "three four"),
        }
    )
    paths = [
        _path(
            unit_id="distance-one",
            evidence={"Paragraph:1": _evidence(LawElementDifference.ADDED, "one six")},
            output_dir=tmp_path,
        ),
        _path(
            unit_id="distance-two",
            evidence={
                "Paragraph:2": _evidence(LawElementDifference.ADDED, "seven eight")
            },
            output_dir=tmp_path,
        ),
    ]
    joint = _compute_applied_unit_joint_metrics(
        window_trace=_window_trace(paths),
        application_output_dir=tmp_path,
        actual=actual,
    )
    evaluable = ApplicationScopedDiffMetrics(
        own_text_token_edit_distance_bucket_counts={
            "0": 3,
            "1": 2,
            "2": 1,
            "3-5": 4,
            ">50": 2,
        }
    )
    all_scope = ApplicationScopedDiffMetrics(
        own_text_token_edit_distance_bucket_counts={
            "0": 7,
            "1": 5,
            "2": 3,
            "6-10": 2,
        }
    )
    window = ApplicationMetricsWindowReport(
        window_key="2020-01-01__2020-01-02",
        law="BGB",
        from_date="2020-01-01",
        to_date="2020-01-02",
        metrics=all_scope,
        evaluable_metrics=evaluable,
        joint_metrics=joint,
    )

    summary = _aggregate_summary([window])

    assert summary["joint_applied_unit_count"] == 2
    assert summary["joint_token_distance_1_unit_count"] == 1
    assert summary["joint_token_distance_2_unit_count"] == 1
    assert (
        sum(
            summary[f"joint_token_distance_{bucket}_unit_count"]
            for bucket in ("0", "1", "2", "gt2")
        )
        == summary["joint_text_comparable_unit_count"]
    )
    assert (
        sum(
            summary[f"joint_raw_character_distance_{bucket}_unit_count"]
            for bucket in ("0", "1", "2", "gt2")
        )
        == summary["joint_text_comparable_unit_count"]
    )
    assert (
        sum(
            summary[f"joint_whitespace_character_distance_{bucket}_unit_count"]
            for bucket in ("0", "1", "2", "gt2")
        )
        == summary["joint_text_comparable_unit_count"]
    )
    assert summary["evaluable_own_text_token_edit_distance_0_count"] == 3
    assert summary["evaluable_own_text_token_edit_distance_1_count"] == 2
    assert summary["evaluable_own_text_token_edit_distance_2_count"] == 1
    assert summary["evaluable_own_text_token_edit_distance_gt2_count"] == 6
    assert summary["own_text_token_edit_distance_0_count"] == 7
    assert summary["own_text_token_edit_distance_1_count"] == 5
    assert summary["own_text_token_edit_distance_2_count"] == 3
    assert summary["own_text_token_edit_distance_gt2_count"] == 2
    assert all(
        isinstance(value, int)
        for key, value in summary.items()
        if key.startswith("joint_")
        or key.startswith("own_text_token_edit_distance_")
        or key.startswith("evaluable_own_text_token_edit_distance_")
    )


def test_thesis_metric_definition_uses_all_structurally_aligned_pairs() -> None:
    assert (
        THESIS_LOCAL_TEXT_METRIC_DEFINITION["definition_id"]
        == "thesis_whitespace_exact_token_distance_v2"
    )
    population = THESIS_LOCAL_TEXT_METRIC_DEFINITION["population"]
    assert "all structurally aligned" in population
    assert "evaluable" not in population
