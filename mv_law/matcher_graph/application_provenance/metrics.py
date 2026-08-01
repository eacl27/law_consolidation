from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from math import ceil
from statistics import mean, median
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz.distance import Levenshtein

from mv_law.consolidated.artifacts import PreparedConsolidatedDiff, PreparedDiffTargetEvidence
from mv_law.consolidated.elements import LawElementDifference


DIRECT_CHANGE_KINDS = {
    LawElementDifference.ADDED,
    LawElementDifference.REMOVED,
    LawElementDifference.MODIFIED_DIRECTLY,
}
CONTENT_THRESHOLD = 0.85
OWN_TEXT_LOW_SIMILARITY_THRESHOLD = 0.95
OWN_TEXT_DIAGNOSTIC_LIMIT = 25
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_EDIT_TOKEN_RE = re.compile(r"\([A-Za-z0-9]+\)|\w+|[^\w\s]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+", flags=re.UNICODE)
_TOC_SEPARATOR_RE = re.compile(r"\s*\|\s*")
_ASCII_LETTERS_RE = re.compile(r"[A-Za-z]+")
KeyNormalizer = Callable[[str], str]


class OwnTextComparisonDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_key: str
    change_kind: str
    token_f1: float
    char_similarity: float
    predicted_after_own_text: str
    actual_after_own_text: str


class ParagraphTextComparisonDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paragraph_key: str
    token_f1: float
    char_similarity: float
    predicted_after_text: str
    actual_after_text: str


class ApplicationDiffMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actual_direct_key_count: int = 0
    predicted_direct_key_count: int = 0
    direct_key_overlap_count: int = 0
    direct_key_missing_count: int = 0
    direct_key_extra_count: int = 0
    toc_heading_reparenting_churn_key_count: int = 0
    direct_key_missing_excluding_toc_churn_count: int = 0
    direct_key_extra_excluding_toc_churn_count: int = 0
    direct_key_recall_excluding_toc_churn: float | None = None
    direct_key_precision_excluding_toc_churn: float | None = None
    direct_key_f1_excluding_toc_churn: float | None = None
    direct_key_recall: float | None = None
    direct_key_precision: float | None = None
    direct_key_f1: float | None = None
    change_kind_compared_count: int = 0
    change_kind_match_count: int = 0
    change_kind_mismatch_count: int = 0
    added_match_count: int = 0
    removed_match_count: int = 0
    modified_directly_match_count: int = 0
    change_kind_accuracy: float | None = None
    own_text_eligible_count: int = 0
    own_text_compared_count: int = 0
    own_text_exact_match_count: int = 0
    own_text_exact_match_rate: float | None = None
    own_text_normalized_exact_match_count: int = 0
    own_text_normalized_exact_match_rate: float | None = None
    own_text_token_edit_distance_mean: float | None = None
    own_text_token_edit_distance_median: float | None = None
    own_text_token_edit_distance_p90: int | None = None
    own_text_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    own_text_normalized_token_edit_distance_mean: float | None = None
    own_text_normalized_token_edit_distance_median: float | None = None
    own_text_normalized_token_edit_distance_p90: int | None = None
    own_text_normalized_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    own_text_token_f1_mean: float | None = None
    own_text_token_f1_min: float | None = None
    own_text_char_similarity_mean: float | None = None
    own_text_char_similarity_min: float | None = None
    own_text_low_similarity_count: int = 0
    own_text_empty_mismatch_count: int = 0
    own_text_low_similarity_examples: list[OwnTextComparisonDiagnostic] = Field(default_factory=list)
    paragraph_text_eligible_count: int = 0
    paragraph_text_compared_count: int = 0
    paragraph_text_exact_match_count: int = 0
    paragraph_text_exact_match_rate: float | None = None
    paragraph_text_normalized_exact_match_count: int = 0
    paragraph_text_normalized_exact_match_rate: float | None = None
    paragraph_text_token_edit_distance_mean: float | None = None
    paragraph_text_token_edit_distance_median: float | None = None
    paragraph_text_token_edit_distance_p90: int | None = None
    paragraph_text_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    paragraph_text_normalized_token_edit_distance_mean: float | None = None
    paragraph_text_normalized_token_edit_distance_median: float | None = None
    paragraph_text_normalized_token_edit_distance_p90: int | None = None
    paragraph_text_normalized_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    paragraph_text_token_f1_mean: float | None = None
    paragraph_text_token_f1_min: float | None = None
    paragraph_text_char_similarity_mean: float | None = None
    paragraph_text_char_similarity_min: float | None = None
    paragraph_text_low_similarity_count: int = 0
    paragraph_text_empty_mismatch_count: int = 0
    paragraph_text_low_similarity_examples: list[ParagraphTextComparisonDiagnostic] = Field(default_factory=list)
    key_normalization: str = "exact"


class ApplicationScopedDiffMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key_normalization: str = "exact"
    path_attribution_available: bool = True
    text_metrics_available: bool = True
    gold_key_count: int = 0
    predicted_eval_key_count: int = 0
    actual_canonical_direct_key_count: int = 0
    direct_key_overlap_count: int = 0
    direct_key_missing_count: int = 0
    direct_key_extra_count: int = 0
    direct_key_recall: float | None = None
    direct_key_precision: float | None = None
    direct_key_f1: float | None = None
    paragraph_relative_key_gold_count: int = 0
    paragraph_relative_key_predicted_count: int = 0
    paragraph_relative_key_overlap_count: int = 0
    paragraph_relative_key_missing_count: int = 0
    paragraph_relative_key_extra_count: int = 0
    paragraph_relative_key_recall: float | None = None
    paragraph_relative_key_precision: float | None = None
    paragraph_relative_key_f1: float | None = None
    gold_missing_in_actual_count: int = 0
    gold_missing_in_actual_keys: list[str] = Field(default_factory=list)
    actual_outside_gold_direct_key_count: int = 0
    change_kind_compared_count: int = 0
    change_kind_match_count: int = 0
    change_kind_mismatch_count: int = 0
    added_match_count: int = 0
    removed_match_count: int = 0
    modified_directly_match_count: int = 0
    change_kind_accuracy: float | None = None
    own_text_eligible_count: int = 0
    own_text_compared_count: int = 0
    own_text_exact_match_count: int = 0
    own_text_exact_match_rate: float | None = None
    own_text_normalized_exact_match_count: int = 0
    own_text_normalized_exact_match_rate: float | None = None
    own_text_token_edit_distance_mean: float | None = None
    own_text_token_edit_distance_median: float | None = None
    own_text_token_edit_distance_p90: int | None = None
    own_text_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    own_text_normalized_token_edit_distance_mean: float | None = None
    own_text_normalized_token_edit_distance_median: float | None = None
    own_text_normalized_token_edit_distance_p90: int | None = None
    own_text_normalized_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    own_text_token_f1_mean: float | None = None
    own_text_token_f1_min: float | None = None
    own_text_char_similarity_mean: float | None = None
    own_text_char_similarity_min: float | None = None
    own_text_low_similarity_count: int = 0
    own_text_empty_mismatch_count: int = 0
    own_text_low_similarity_examples: list[OwnTextComparisonDiagnostic] = Field(default_factory=list)
    paragraph_text_clean_eligible_count: int = 0
    paragraph_text_clean_compared_count: int = 0
    paragraph_text_clean_exact_match_count: int = 0
    paragraph_text_clean_exact_match_rate: float | None = None
    paragraph_text_clean_normalized_exact_match_count: int = 0
    paragraph_text_clean_normalized_exact_match_rate: float | None = None
    paragraph_text_clean_token_edit_distance_mean: float | None = None
    paragraph_text_clean_token_edit_distance_median: float | None = None
    paragraph_text_clean_token_edit_distance_p90: int | None = None
    paragraph_text_clean_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    paragraph_text_clean_normalized_token_edit_distance_mean: float | None = None
    paragraph_text_clean_normalized_token_edit_distance_median: float | None = None
    paragraph_text_clean_normalized_token_edit_distance_p90: int | None = None
    paragraph_text_clean_normalized_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    paragraph_text_clean_token_f1_mean: float | None = None
    paragraph_text_clean_token_f1_min: float | None = None
    paragraph_text_clean_char_similarity_mean: float | None = None
    paragraph_text_clean_char_similarity_min: float | None = None
    paragraph_text_clean_low_similarity_count: int = 0
    paragraph_text_clean_empty_mismatch_count: int = 0
    paragraph_text_clean_low_similarity_examples: list[ParagraphTextComparisonDiagnostic] = Field(default_factory=list)
    paragraph_text_mixed_count: int = 0
    paragraph_text_mixed_keys: list[str] = Field(default_factory=list)


class ApplicationPathMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path_key_predicted_count: int = 0
    path_key_actual_overlap_count: int = 0
    path_key_predicted_only_count: int = 0
    path_direct_key_predicted_count: int = 0
    path_direct_key_actual_overlap_count: int = 0
    path_direct_key_predicted_only_count: int = 0
    path_change_kind_compared_count: int = 0
    path_change_kind_match_count: int = 0
    path_change_kind_mismatch_count: int = 0
    path_added_match_count: int = 0
    path_removed_match_count: int = 0
    path_modified_directly_match_count: int = 0
    path_content_compared_count: int = 0
    path_content_similarity_mean: float | None = None
    path_content_similarity_min: float | None = None
    path_content_match_count: int = 0
    path_content_mismatch_count: int = 0
    path_candidate_key_count: int = 0
    path_candidate_overlap_count: int = 0


def compute_window_application_metrics(
    *,
    predicted_diff: PreparedConsolidatedDiff,
    actual_diff: PreparedConsolidatedDiff,
    expected_target_keys: set[str] | None = None,
    key_normalizer: KeyNormalizer | None = None,
    key_normalization_name: str = "exact",
) -> ApplicationDiffMetrics:
    metrics = _compute_diff_metrics(
        predicted_diff=predicted_diff,
        actual_diff=actual_diff,
        expected_target_keys=expected_target_keys,
        key_normalizer=key_normalizer,
        key_normalization_name=key_normalization_name,
    )
    return ApplicationDiffMetrics(**metrics.model_dump())


def direct_metric_keys(
    diff: PreparedConsolidatedDiff,
    *,
    key_normalizer: KeyNormalizer | None = None,
) -> set[str]:
    return set(_direct_evidence_by_metric_key(diff, key_normalizer=key_normalizer))


def canonical_vs_consolidated_metric_key(key: str) -> str:
    """Normalize known canonical/consolidated representation differences.

    Consolidated GiI diffs historically model nested letter markers such as
    ``aa)`` as ``Buchstabe:aa``. The canonical application tree models the
    same legal marker as ``Doppelbuchstabe:aa``. Metrics should not count that
    parser/modeling difference as an application miss.
    """

    return "/".join(_canonical_vs_consolidated_metric_segment(segment) for segment in key.split("/"))


def compute_path_application_metrics(
    *,
    path_diff: PreparedConsolidatedDiff,
    actual_diff: PreparedConsolidatedDiff,
    candidate_keys: set[str] | None = None,
) -> ApplicationPathMetrics:
    base = _compute_legacy_path_diff_metrics(predicted_diff=path_diff, actual_diff=actual_diff)
    predicted_keys = set(path_diff.changed_target_keys)
    candidate_keys = set(candidate_keys or set())
    return ApplicationPathMetrics(
        path_key_predicted_count=base.key_predicted_count,
        path_key_actual_overlap_count=base.key_overlap_count,
        path_key_predicted_only_count=base.key_predicted_only_count,
        path_direct_key_predicted_count=base.direct_key_predicted_count,
        path_direct_key_actual_overlap_count=base.direct_key_overlap_count,
        path_direct_key_predicted_only_count=base.direct_key_predicted_count - base.direct_key_overlap_count,
        path_change_kind_compared_count=base.change_kind_compared_count,
        path_change_kind_match_count=base.change_kind_match_count,
        path_change_kind_mismatch_count=base.change_kind_mismatch_count,
        path_added_match_count=base.added_match_count,
        path_removed_match_count=base.removed_match_count,
        path_modified_directly_match_count=base.modified_directly_match_count,
        path_content_compared_count=base.content_compared_count,
        path_content_similarity_mean=base.content_similarity_mean,
        path_content_similarity_min=base.content_similarity_min,
        path_content_match_count=base.content_match_count,
        path_content_mismatch_count=base.content_mismatch_count,
        path_candidate_key_count=len(candidate_keys),
        path_candidate_overlap_count=len(predicted_keys & candidate_keys),
    )


def compute_scoped_application_metrics(
    *,
    full_predicted_diff: PreparedConsolidatedDiff,
    predicted_eval_diff: PreparedConsolidatedDiff,
    actual_diff: PreparedConsolidatedDiff,
    gold_keys: set[str],
    path_attribution_available: bool,
    text_metrics_available: bool,
    key_normalizer: KeyNormalizer | None = None,
    key_normalization_name: str = "exact",
) -> ApplicationScopedDiffMetrics:
    normalize = key_normalizer or _identity_key
    normalized_gold_keys = {normalize(key) for key in gold_keys}
    predicted_eval_evidence_by_key = _direct_evidence_by_metric_key(
        predicted_eval_diff,
        key_normalizer=key_normalizer,
    )
    actual_evidence_by_key = _direct_evidence_by_metric_key(actual_diff, key_normalizer=key_normalizer)
    predicted_eval_keys = set(predicted_eval_evidence_by_key)
    actual_direct_keys = set(actual_evidence_by_key)
    overlap_keys = normalized_gold_keys & predicted_eval_keys
    missing_keys = normalized_gold_keys - predicted_eval_keys
    extra_keys = predicted_eval_keys - normalized_gold_keys
    gold_missing_in_actual = normalized_gold_keys - actual_direct_keys
    paragraph_relative_gold_keys = {
        paragraph_key
        for key in normalized_gold_keys
        if (paragraph_key := _paragraph_relative_key(key)) is not None
    }
    paragraph_relative_predicted_keys = {
        paragraph_key
        for key in predicted_eval_keys
        if (paragraph_key := _paragraph_relative_key(key)) is not None
    }
    paragraph_relative_overlap_keys = paragraph_relative_gold_keys & paragraph_relative_predicted_keys
    paragraph_relative_recall = _ratio(
        len(paragraph_relative_overlap_keys),
        len(paragraph_relative_gold_keys),
    )
    paragraph_relative_precision = (
        _ratio(len(paragraph_relative_overlap_keys), len(paragraph_relative_predicted_keys))
        if path_attribution_available
        else None
    )

    change_kind_compared = 0
    change_kind_match = 0
    kind_matches: Counter[LawElementDifference] = Counter()
    own_text = _OwnTextAccumulator()
    if text_metrics_available:
        for key in sorted(overlap_keys & actual_direct_keys):
            predicted_evidence = predicted_eval_evidence_by_key.get(key)
            actual_evidence = actual_evidence_by_key.get(key)
            if predicted_evidence is None or actual_evidence is None:
                continue
            change_kind_compared += 1
            if predicted_evidence.change_kind == actual_evidence.change_kind:
                change_kind_match += 1
                kind_matches[predicted_evidence.change_kind] += 1
                own_text.add(key=key, predicted=predicted_evidence, actual=actual_evidence)
    else:
        for key in sorted(overlap_keys & actual_direct_keys):
            predicted_evidence = predicted_eval_evidence_by_key.get(key)
            actual_evidence = actual_evidence_by_key.get(key)
            if predicted_evidence is None or actual_evidence is None:
                continue
            change_kind_compared += 1
            if predicted_evidence.change_kind == actual_evidence.change_kind:
                change_kind_match += 1
                kind_matches[predicted_evidence.change_kind] += 1

    paragraph_text = _ParagraphTextAccumulator()
    mixed_paragraph_keys: list[str] = []
    if text_metrics_available:
        gold_paragraphs = {
            paragraph_key
            for key in normalized_gold_keys
            if (paragraph_key := _paragraph_key(key)) is not None
        }
        actual_direct_keys_by_paragraph: dict[str, set[str]] = {}
        for key in actual_direct_keys:
            paragraph_key = _paragraph_key(key)
            if paragraph_key is not None:
                actual_direct_keys_by_paragraph.setdefault(paragraph_key, set()).add(key)
        clean_paragraphs: set[str] = set()
        for paragraph_key in gold_paragraphs:
            actual_under_paragraph = actual_direct_keys_by_paragraph.get(paragraph_key, set())
            if actual_under_paragraph - normalized_gold_keys:
                mixed_paragraph_keys.append(paragraph_key)
                continue
            clean_paragraphs.add(paragraph_key)
        predicted_paragraph_evidence = _paragraph_evidence_by_metric_key(
            full_predicted_diff,
            key_normalizer=key_normalizer,
        )
        actual_paragraph_evidence = _paragraph_evidence_by_metric_key(actual_diff, key_normalizer=key_normalizer)
        for paragraph_key in sorted(clean_paragraphs):
            predicted_evidence = predicted_paragraph_evidence.get(paragraph_key)
            actual_evidence = actual_paragraph_evidence.get(paragraph_key)
            if predicted_evidence is None or actual_evidence is None:
                continue
            paragraph_text.add(key=paragraph_key, predicted=predicted_evidence, actual=actual_evidence)

    own_text_metrics = own_text.metrics()
    paragraph_text_metrics = paragraph_text.metrics()
    recall = _ratio(len(overlap_keys), len(normalized_gold_keys))
    precision = _ratio(len(overlap_keys), len(predicted_eval_keys)) if path_attribution_available else None
    return ApplicationScopedDiffMetrics(
        key_normalization=key_normalization_name,
        path_attribution_available=path_attribution_available,
        text_metrics_available=text_metrics_available,
        gold_key_count=len(normalized_gold_keys),
        predicted_eval_key_count=len(predicted_eval_keys),
        actual_canonical_direct_key_count=len(actual_direct_keys),
        direct_key_overlap_count=len(overlap_keys),
        direct_key_missing_count=len(missing_keys),
        direct_key_extra_count=len(extra_keys) if path_attribution_available else 0,
        direct_key_recall=recall,
        direct_key_precision=precision,
        direct_key_f1=_f1(precision=precision, recall=recall),
        paragraph_relative_key_gold_count=len(paragraph_relative_gold_keys),
        paragraph_relative_key_predicted_count=len(paragraph_relative_predicted_keys),
        paragraph_relative_key_overlap_count=len(paragraph_relative_overlap_keys),
        paragraph_relative_key_missing_count=len(paragraph_relative_gold_keys - paragraph_relative_predicted_keys),
        paragraph_relative_key_extra_count=(
            len(paragraph_relative_predicted_keys - paragraph_relative_gold_keys)
            if path_attribution_available
            else 0
        ),
        paragraph_relative_key_recall=paragraph_relative_recall,
        paragraph_relative_key_precision=paragraph_relative_precision,
        paragraph_relative_key_f1=_f1(
            precision=paragraph_relative_precision,
            recall=paragraph_relative_recall,
        ),
        gold_missing_in_actual_count=len(gold_missing_in_actual),
        gold_missing_in_actual_keys=sorted(gold_missing_in_actual),
        actual_outside_gold_direct_key_count=len(actual_direct_keys - normalized_gold_keys),
        change_kind_compared_count=change_kind_compared,
        change_kind_match_count=change_kind_match,
        change_kind_mismatch_count=change_kind_compared - change_kind_match,
        added_match_count=kind_matches[LawElementDifference.ADDED],
        removed_match_count=kind_matches[LawElementDifference.REMOVED],
        modified_directly_match_count=kind_matches[LawElementDifference.MODIFIED_DIRECTLY],
        change_kind_accuracy=_ratio(change_kind_match, change_kind_compared),
        own_text_eligible_count=own_text_metrics.own_text_eligible_count,
        own_text_compared_count=own_text_metrics.own_text_compared_count,
        own_text_exact_match_count=own_text_metrics.own_text_exact_match_count,
        own_text_exact_match_rate=own_text_metrics.own_text_exact_match_rate,
        own_text_normalized_exact_match_count=own_text_metrics.own_text_normalized_exact_match_count,
        own_text_normalized_exact_match_rate=own_text_metrics.own_text_normalized_exact_match_rate,
        own_text_token_edit_distance_mean=own_text_metrics.own_text_token_edit_distance_mean,
        own_text_token_edit_distance_median=own_text_metrics.own_text_token_edit_distance_median,
        own_text_token_edit_distance_p90=own_text_metrics.own_text_token_edit_distance_p90,
        own_text_token_edit_distance_bucket_counts=own_text_metrics.own_text_token_edit_distance_bucket_counts,
        own_text_normalized_token_edit_distance_mean=own_text_metrics.own_text_normalized_token_edit_distance_mean,
        own_text_normalized_token_edit_distance_median=own_text_metrics.own_text_normalized_token_edit_distance_median,
        own_text_normalized_token_edit_distance_p90=own_text_metrics.own_text_normalized_token_edit_distance_p90,
        own_text_normalized_token_edit_distance_bucket_counts=(
            own_text_metrics.own_text_normalized_token_edit_distance_bucket_counts
        ),
        own_text_token_f1_mean=own_text_metrics.own_text_token_f1_mean,
        own_text_token_f1_min=own_text_metrics.own_text_token_f1_min,
        own_text_char_similarity_mean=own_text_metrics.own_text_char_similarity_mean,
        own_text_char_similarity_min=own_text_metrics.own_text_char_similarity_min,
        own_text_low_similarity_count=own_text_metrics.own_text_low_similarity_count,
        own_text_empty_mismatch_count=own_text_metrics.own_text_empty_mismatch_count,
        own_text_low_similarity_examples=own_text_metrics.own_text_low_similarity_examples,
        paragraph_text_clean_eligible_count=paragraph_text_metrics.paragraph_text_eligible_count,
        paragraph_text_clean_compared_count=paragraph_text_metrics.paragraph_text_compared_count,
        paragraph_text_clean_exact_match_count=paragraph_text_metrics.paragraph_text_exact_match_count,
        paragraph_text_clean_exact_match_rate=paragraph_text_metrics.paragraph_text_exact_match_rate,
        paragraph_text_clean_normalized_exact_match_count=(
            paragraph_text_metrics.paragraph_text_normalized_exact_match_count
        ),
        paragraph_text_clean_normalized_exact_match_rate=(
            paragraph_text_metrics.paragraph_text_normalized_exact_match_rate
        ),
        paragraph_text_clean_token_edit_distance_mean=(
            paragraph_text_metrics.paragraph_text_token_edit_distance_mean
        ),
        paragraph_text_clean_token_edit_distance_median=(
            paragraph_text_metrics.paragraph_text_token_edit_distance_median
        ),
        paragraph_text_clean_token_edit_distance_p90=paragraph_text_metrics.paragraph_text_token_edit_distance_p90,
        paragraph_text_clean_token_edit_distance_bucket_counts=(
            paragraph_text_metrics.paragraph_text_token_edit_distance_bucket_counts
        ),
        paragraph_text_clean_normalized_token_edit_distance_mean=(
            paragraph_text_metrics.paragraph_text_normalized_token_edit_distance_mean
        ),
        paragraph_text_clean_normalized_token_edit_distance_median=(
            paragraph_text_metrics.paragraph_text_normalized_token_edit_distance_median
        ),
        paragraph_text_clean_normalized_token_edit_distance_p90=(
            paragraph_text_metrics.paragraph_text_normalized_token_edit_distance_p90
        ),
        paragraph_text_clean_normalized_token_edit_distance_bucket_counts=(
            paragraph_text_metrics.paragraph_text_normalized_token_edit_distance_bucket_counts
        ),
        paragraph_text_clean_token_f1_mean=paragraph_text_metrics.paragraph_text_token_f1_mean,
        paragraph_text_clean_token_f1_min=paragraph_text_metrics.paragraph_text_token_f1_min,
        paragraph_text_clean_char_similarity_mean=paragraph_text_metrics.paragraph_text_char_similarity_mean,
        paragraph_text_clean_char_similarity_min=paragraph_text_metrics.paragraph_text_char_similarity_min,
        paragraph_text_clean_low_similarity_count=paragraph_text_metrics.paragraph_text_low_similarity_count,
        paragraph_text_clean_empty_mismatch_count=paragraph_text_metrics.paragraph_text_empty_mismatch_count,
        paragraph_text_clean_low_similarity_examples=paragraph_text_metrics.paragraph_text_low_similarity_examples,
        paragraph_text_mixed_count=len(mixed_paragraph_keys),
        paragraph_text_mixed_keys=sorted(mixed_paragraph_keys),
    )


def _compute_diff_metrics(
    *,
    predicted_diff: PreparedConsolidatedDiff,
    actual_diff: PreparedConsolidatedDiff,
    expected_target_keys: set[str] | None,
    key_normalizer: KeyNormalizer | None,
    key_normalization_name: str,
) -> ApplicationDiffMetrics:
    _ = expected_target_keys
    predicted_evidence_by_key = _direct_evidence_by_metric_key(predicted_diff, key_normalizer=key_normalizer)
    actual_evidence_by_key = _direct_evidence_by_metric_key(actual_diff, key_normalizer=key_normalizer)
    predicted_direct_keys = set(predicted_evidence_by_key)
    actual_direct_keys = set(actual_evidence_by_key)
    actual_toc_churn_keys = _toc_heading_reparenting_churn_keys(actual_evidence_by_key)
    predicted_toc_churn_keys = _toc_heading_reparenting_churn_keys(predicted_evidence_by_key)
    overlap_keys = predicted_direct_keys & actual_direct_keys
    missing_keys = actual_direct_keys - predicted_direct_keys
    extra_keys = predicted_direct_keys - actual_direct_keys
    predicted_without_toc_churn = predicted_direct_keys - predicted_toc_churn_keys
    actual_without_toc_churn = actual_direct_keys - actual_toc_churn_keys
    overlap_without_toc_churn = predicted_without_toc_churn & actual_without_toc_churn
    recall_without_toc_churn = _ratio(len(overlap_without_toc_churn), len(actual_without_toc_churn))
    precision_without_toc_churn = _ratio(len(overlap_without_toc_churn), len(predicted_without_toc_churn))
    recall = _ratio(len(overlap_keys), len(actual_direct_keys))
    precision = _ratio(len(overlap_keys), len(predicted_direct_keys))

    change_kind_compared = 0
    change_kind_match = 0
    kind_matches: Counter[LawElementDifference] = Counter()
    own_text = _OwnTextAccumulator()
    paragraph_text = _ParagraphTextAccumulator()
    for key in sorted(overlap_keys):
        predicted_evidence = predicted_evidence_by_key.get(key)
        actual_evidence = actual_evidence_by_key.get(key)
        if predicted_evidence is None or actual_evidence is None:
            continue
        change_kind_compared += 1
        if predicted_evidence.change_kind == actual_evidence.change_kind:
            change_kind_match += 1
            kind_matches[predicted_evidence.change_kind] += 1
        if predicted_evidence.change_kind == actual_evidence.change_kind:
            own_text.add(key=key, predicted=predicted_evidence, actual=actual_evidence)

    predicted_paragraph_evidence = _paragraph_evidence_by_metric_key(predicted_diff, key_normalizer=key_normalizer)
    actual_paragraph_evidence = _paragraph_evidence_by_metric_key(actual_diff, key_normalizer=key_normalizer)
    for paragraph_key in sorted(set(predicted_paragraph_evidence) & set(actual_paragraph_evidence)):
        paragraph_text.add(
            key=paragraph_key,
            predicted=predicted_paragraph_evidence[paragraph_key],
            actual=actual_paragraph_evidence[paragraph_key],
        )

    own_text_metrics = own_text.metrics()
    paragraph_text_metrics = paragraph_text.metrics()
    return ApplicationDiffMetrics(
        actual_direct_key_count=len(actual_direct_keys),
        predicted_direct_key_count=len(predicted_direct_keys),
        direct_key_overlap_count=len(overlap_keys),
        direct_key_missing_count=len(missing_keys),
        direct_key_extra_count=len(extra_keys),
        toc_heading_reparenting_churn_key_count=len(actual_toc_churn_keys | predicted_toc_churn_keys),
        direct_key_missing_excluding_toc_churn_count=len(actual_without_toc_churn - predicted_without_toc_churn),
        direct_key_extra_excluding_toc_churn_count=len(predicted_without_toc_churn - actual_without_toc_churn),
        direct_key_recall_excluding_toc_churn=recall_without_toc_churn,
        direct_key_precision_excluding_toc_churn=precision_without_toc_churn,
        direct_key_f1_excluding_toc_churn=_f1(
            precision=precision_without_toc_churn,
            recall=recall_without_toc_churn,
        ),
        direct_key_recall=recall,
        direct_key_precision=precision,
        direct_key_f1=_f1(precision=precision, recall=recall),
        change_kind_compared_count=change_kind_compared,
        change_kind_match_count=change_kind_match,
        change_kind_mismatch_count=change_kind_compared - change_kind_match,
        added_match_count=kind_matches[LawElementDifference.ADDED],
        removed_match_count=kind_matches[LawElementDifference.REMOVED],
        modified_directly_match_count=kind_matches[LawElementDifference.MODIFIED_DIRECTLY],
        change_kind_accuracy=_ratio(change_kind_match, change_kind_compared),
        own_text_eligible_count=own_text_metrics.own_text_eligible_count,
        own_text_compared_count=own_text_metrics.own_text_compared_count,
        own_text_exact_match_count=own_text_metrics.own_text_exact_match_count,
        own_text_exact_match_rate=own_text_metrics.own_text_exact_match_rate,
        own_text_normalized_exact_match_count=own_text_metrics.own_text_normalized_exact_match_count,
        own_text_normalized_exact_match_rate=own_text_metrics.own_text_normalized_exact_match_rate,
        own_text_token_edit_distance_mean=own_text_metrics.own_text_token_edit_distance_mean,
        own_text_token_edit_distance_median=own_text_metrics.own_text_token_edit_distance_median,
        own_text_token_edit_distance_p90=own_text_metrics.own_text_token_edit_distance_p90,
        own_text_token_edit_distance_bucket_counts=own_text_metrics.own_text_token_edit_distance_bucket_counts,
        own_text_normalized_token_edit_distance_mean=own_text_metrics.own_text_normalized_token_edit_distance_mean,
        own_text_normalized_token_edit_distance_median=own_text_metrics.own_text_normalized_token_edit_distance_median,
        own_text_normalized_token_edit_distance_p90=own_text_metrics.own_text_normalized_token_edit_distance_p90,
        own_text_normalized_token_edit_distance_bucket_counts=(
            own_text_metrics.own_text_normalized_token_edit_distance_bucket_counts
        ),
        own_text_token_f1_mean=own_text_metrics.own_text_token_f1_mean,
        own_text_token_f1_min=own_text_metrics.own_text_token_f1_min,
        own_text_char_similarity_mean=own_text_metrics.own_text_char_similarity_mean,
        own_text_char_similarity_min=own_text_metrics.own_text_char_similarity_min,
        own_text_low_similarity_count=own_text_metrics.own_text_low_similarity_count,
        own_text_empty_mismatch_count=own_text_metrics.own_text_empty_mismatch_count,
        own_text_low_similarity_examples=own_text_metrics.own_text_low_similarity_examples,
        paragraph_text_eligible_count=paragraph_text_metrics.paragraph_text_eligible_count,
        paragraph_text_compared_count=paragraph_text_metrics.paragraph_text_compared_count,
        paragraph_text_exact_match_count=paragraph_text_metrics.paragraph_text_exact_match_count,
        paragraph_text_exact_match_rate=paragraph_text_metrics.paragraph_text_exact_match_rate,
        paragraph_text_normalized_exact_match_count=paragraph_text_metrics.paragraph_text_normalized_exact_match_count,
        paragraph_text_normalized_exact_match_rate=paragraph_text_metrics.paragraph_text_normalized_exact_match_rate,
        paragraph_text_token_edit_distance_mean=paragraph_text_metrics.paragraph_text_token_edit_distance_mean,
        paragraph_text_token_edit_distance_median=paragraph_text_metrics.paragraph_text_token_edit_distance_median,
        paragraph_text_token_edit_distance_p90=paragraph_text_metrics.paragraph_text_token_edit_distance_p90,
        paragraph_text_token_edit_distance_bucket_counts=paragraph_text_metrics.paragraph_text_token_edit_distance_bucket_counts,
        paragraph_text_normalized_token_edit_distance_mean=(
            paragraph_text_metrics.paragraph_text_normalized_token_edit_distance_mean
        ),
        paragraph_text_normalized_token_edit_distance_median=(
            paragraph_text_metrics.paragraph_text_normalized_token_edit_distance_median
        ),
        paragraph_text_normalized_token_edit_distance_p90=(
            paragraph_text_metrics.paragraph_text_normalized_token_edit_distance_p90
        ),
        paragraph_text_normalized_token_edit_distance_bucket_counts=(
            paragraph_text_metrics.paragraph_text_normalized_token_edit_distance_bucket_counts
        ),
        paragraph_text_token_f1_mean=paragraph_text_metrics.paragraph_text_token_f1_mean,
        paragraph_text_token_f1_min=paragraph_text_metrics.paragraph_text_token_f1_min,
        paragraph_text_char_similarity_mean=paragraph_text_metrics.paragraph_text_char_similarity_mean,
        paragraph_text_char_similarity_min=paragraph_text_metrics.paragraph_text_char_similarity_min,
        paragraph_text_low_similarity_count=paragraph_text_metrics.paragraph_text_low_similarity_count,
        paragraph_text_empty_mismatch_count=paragraph_text_metrics.paragraph_text_empty_mismatch_count,
        paragraph_text_low_similarity_examples=paragraph_text_metrics.paragraph_text_low_similarity_examples,
        key_normalization=key_normalization_name,
    )


class _LegacyPathDiffMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key_predicted_count: int = 0
    key_overlap_count: int = 0
    key_predicted_only_count: int = 0
    direct_key_predicted_count: int = 0
    direct_key_overlap_count: int = 0
    change_kind_compared_count: int = 0
    change_kind_match_count: int = 0
    change_kind_mismatch_count: int = 0
    added_match_count: int = 0
    removed_match_count: int = 0
    modified_directly_match_count: int = 0
    content_compared_count: int = 0
    content_similarity_mean: float | None = None
    content_similarity_min: float | None = None
    content_match_count: int = 0
    content_mismatch_count: int = 0


class _OwnTextMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    own_text_eligible_count: int = 0
    own_text_compared_count: int = 0
    own_text_exact_match_count: int = 0
    own_text_exact_match_rate: float | None = None
    own_text_normalized_exact_match_count: int = 0
    own_text_normalized_exact_match_rate: float | None = None
    own_text_token_edit_distance_mean: float | None = None
    own_text_token_edit_distance_median: float | None = None
    own_text_token_edit_distance_p90: int | None = None
    own_text_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    own_text_normalized_token_edit_distance_mean: float | None = None
    own_text_normalized_token_edit_distance_median: float | None = None
    own_text_normalized_token_edit_distance_p90: int | None = None
    own_text_normalized_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    own_text_token_f1_mean: float | None = None
    own_text_token_f1_min: float | None = None
    own_text_char_similarity_mean: float | None = None
    own_text_char_similarity_min: float | None = None
    own_text_low_similarity_count: int = 0
    own_text_empty_mismatch_count: int = 0
    own_text_low_similarity_examples: list[OwnTextComparisonDiagnostic] = Field(default_factory=list)


class _ParagraphTextMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paragraph_text_eligible_count: int = 0
    paragraph_text_compared_count: int = 0
    paragraph_text_exact_match_count: int = 0
    paragraph_text_exact_match_rate: float | None = None
    paragraph_text_normalized_exact_match_count: int = 0
    paragraph_text_normalized_exact_match_rate: float | None = None
    paragraph_text_token_edit_distance_mean: float | None = None
    paragraph_text_token_edit_distance_median: float | None = None
    paragraph_text_token_edit_distance_p90: int | None = None
    paragraph_text_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    paragraph_text_normalized_token_edit_distance_mean: float | None = None
    paragraph_text_normalized_token_edit_distance_median: float | None = None
    paragraph_text_normalized_token_edit_distance_p90: int | None = None
    paragraph_text_normalized_token_edit_distance_bucket_counts: dict[str, int] = Field(default_factory=dict)
    paragraph_text_token_f1_mean: float | None = None
    paragraph_text_token_f1_min: float | None = None
    paragraph_text_char_similarity_mean: float | None = None
    paragraph_text_char_similarity_min: float | None = None
    paragraph_text_low_similarity_count: int = 0
    paragraph_text_empty_mismatch_count: int = 0
    paragraph_text_low_similarity_examples: list[ParagraphTextComparisonDiagnostic] = Field(default_factory=list)


def _compute_legacy_path_diff_metrics(
    *,
    predicted_diff: PreparedConsolidatedDiff,
    actual_diff: PreparedConsolidatedDiff,
) -> _LegacyPathDiffMetrics:
    predicted_keys = set(predicted_diff.changed_target_keys)
    actual_keys = set(actual_diff.changed_target_keys)
    overlap_keys = predicted_keys & actual_keys
    predicted_direct_keys = _direct_keys(predicted_diff)
    actual_direct_keys = _direct_keys(actual_diff)
    direct_overlap_keys = predicted_direct_keys & actual_direct_keys

    change_kind_compared = 0
    change_kind_match = 0
    kind_matches: Counter[LawElementDifference] = Counter()
    similarities: list[float] = []
    for key in sorted(overlap_keys):
        predicted_evidence = predicted_diff.target_evidence.get(key)
        actual_evidence = actual_diff.target_evidence.get(key)
        if predicted_evidence is None or actual_evidence is None:
            continue
        change_kind_compared += 1
        if predicted_evidence.change_kind == actual_evidence.change_kind:
            change_kind_match += 1
            kind_matches[predicted_evidence.change_kind] += 1
        similarity = _content_similarity(
            predicted=predicted_evidence,
            actual=actual_evidence,
        )
        if similarity is not None:
            similarities.append(similarity)

    return _LegacyPathDiffMetrics(
        key_predicted_count=len(predicted_keys),
        key_overlap_count=len(overlap_keys),
        key_predicted_only_count=len(predicted_keys - actual_keys),
        direct_key_predicted_count=len(predicted_direct_keys),
        direct_key_overlap_count=len(direct_overlap_keys),
        change_kind_compared_count=change_kind_compared,
        change_kind_match_count=change_kind_match,
        change_kind_mismatch_count=change_kind_compared - change_kind_match,
        added_match_count=kind_matches[LawElementDifference.ADDED],
        removed_match_count=kind_matches[LawElementDifference.REMOVED],
        modified_directly_match_count=kind_matches[LawElementDifference.MODIFIED_DIRECTLY],
        content_compared_count=len(similarities),
        content_similarity_mean=None if not similarities else round(mean(similarities), 3),
        content_similarity_min=None if not similarities else round(min(similarities), 3),
        content_match_count=sum(1 for value in similarities if value >= CONTENT_THRESHOLD),
        content_mismatch_count=sum(1 for value in similarities if value < CONTENT_THRESHOLD),
    )


def _direct_keys(diff: PreparedConsolidatedDiff) -> set[str]:
    return set(_direct_evidence_by_metric_key(diff))


def _direct_evidence_by_metric_key(
    diff: PreparedConsolidatedDiff,
    *,
    key_normalizer: KeyNormalizer | None = None,
) -> dict[str, PreparedDiffTargetEvidence]:
    evidence_by_key: dict[str, PreparedDiffTargetEvidence] = {}
    normalize = key_normalizer or _identity_key
    for key in diff.changed_target_keys:
        evidence = diff.target_evidence.get(key)
        if evidence is None:
            continue
        if evidence.change_kind in DIRECT_CHANGE_KINDS:
            evidence_by_key.setdefault(normalize(key), evidence)
    return evidence_by_key


def _paragraph_evidence_by_metric_key(
    diff: PreparedConsolidatedDiff,
    *,
    key_normalizer: KeyNormalizer | None = None,
) -> dict[str, PreparedDiffTargetEvidence]:
    normalize = key_normalizer or _identity_key
    evidence_by_key: dict[str, PreparedDiffTargetEvidence] = {}
    for key in diff.changed_target_keys:
        evidence = diff.target_evidence.get(key)
        if evidence is None or evidence.change_kind not in DIRECT_CHANGE_KINDS:
            continue
        paragraph_key = _paragraph_key(normalize(key))
        raw_paragraph_key = _paragraph_key(key)
        if paragraph_key is None or raw_paragraph_key is None:
            continue
        paragraph_evidence = diff.target_evidence.get(raw_paragraph_key)
        if paragraph_evidence is not None:
            evidence_by_key.setdefault(paragraph_key, paragraph_evidence)
    return evidence_by_key


def _paragraph_key(key: str) -> str | None:
    parts = key.split("/")
    for index, part in enumerate(parts):
        if part.startswith("Paragraph:"):
            return "/".join(parts[: index + 1])
    return None


def _paragraph_relative_key(key: str) -> str | None:
    parts = key.split("/")
    for index, part in enumerate(parts):
        if part.startswith("Paragraph:"):
            return "/".join(parts[index:])
    return None


def _toc_heading_reparenting_churn_keys(
    evidence_by_key: dict[str, PreparedDiffTargetEvidence],
) -> set[str]:
    entry_keys_by_leaf: dict[str, list[str]] = {}
    for key, evidence in evidence_by_key.items():
        if evidence.change_kind not in {LawElementDifference.ADDED, LawElementDifference.REMOVED}:
            continue
        if "/TOCEntry:" not in key:
            continue
        entry_keys_by_leaf.setdefault(key.rsplit("/", 1)[-1], []).append(key)

    churn_keys: set[str] = set()
    for keys in entry_keys_by_leaf.values():
        kinds = {evidence_by_key[key].change_kind for key in keys}
        parents = {key.rsplit("/", 1)[0] for key in keys}
        if LawElementDifference.ADDED not in kinds or LawElementDifference.REMOVED not in kinds or len(parents) < 2:
            continue
        churn_keys.update(keys)
        for key in keys:
            churn_keys.update(_toc_heading_ancestor_keys(key, evidence_by_key=evidence_by_key))
    return churn_keys


def _toc_heading_ancestor_keys(
    key: str,
    *,
    evidence_by_key: dict[str, PreparedDiffTargetEvidence],
) -> set[str]:
    out: set[str] = set()
    parts = key.split("/")[:-1]
    for length in range(1, len(parts) + 1):
        candidate = "/".join(parts[:length])
        if "/TOCHeading:" not in candidate and not candidate.startswith("TOCHeading:"):
            continue
        evidence = evidence_by_key.get(candidate)
        if evidence is not None and evidence.change_kind in {LawElementDifference.ADDED, LawElementDifference.REMOVED}:
            out.add(candidate)
    return out


def _identity_key(key: str) -> str:
    return key


def _canonical_vs_consolidated_metric_segment(segment: str) -> str:
    node_type, sep, identifier = segment.partition(":")
    if not sep or node_type != "Buchstabe":
        return segment
    base_identifier, occurrence = _split_occurrence(identifier)
    if not _ASCII_LETTERS_RE.fullmatch(base_identifier):
        return segment
    if len(base_identifier) == 2:
        return f"Doppelbuchstabe:{base_identifier}{occurrence}"
    if len(base_identifier) == 3:
        return f"Dreifachbuchstabe:{base_identifier}{occurrence}"
    return segment


def _split_occurrence(identifier: str) -> tuple[str, str]:
    head, sep, suffix = identifier.rpartition("#")
    if sep and suffix.isdigit():
        return head, f"#{suffix}"
    return identifier, ""


def _content_similarity(
    *,
    predicted: PreparedDiffTargetEvidence,
    actual: PreparedDiffTargetEvidence,
) -> float | None:
    if actual.change_kind in {LawElementDifference.ADDED, LawElementDifference.MODIFIED_DIRECTLY}:
        predicted_text = predicted.after_own_text if "after_own_text" in predicted.model_fields_set else predicted.after_text
        actual_text = actual.after_own_text if "after_own_text" in actual.model_fields_set else actual.after_text
    elif actual.change_kind == LawElementDifference.REMOVED:
        predicted_text = predicted.before_own_text if "before_own_text" in predicted.model_fields_set else predicted.before_text
        actual_text = actual.before_own_text if "before_own_text" in actual.model_fields_set else actual.before_text
    else:
        return None
    return _token_f1(predicted_text or "", actual_text or "")


class _OwnTextAccumulator:
    def __init__(self) -> None:
        self.eligible_count = 0
        self.compared_count = 0
        self.exact_match_count = 0
        self.normalized_exact_match_count = 0
        self.token_edit_distances: list[int] = []
        self.normalized_token_edit_distances: list[int] = []
        self.token_f1_values: list[float] = []
        self.char_similarity_values: list[float] = []
        self.empty_mismatch_count = 0
        self.low_similarity_examples: list[OwnTextComparisonDiagnostic] = []

    def add(self, *, key: str, predicted: PreparedDiffTargetEvidence, actual: PreparedDiffTargetEvidence) -> None:
        if actual.change_kind not in {LawElementDifference.ADDED, LawElementDifference.MODIFIED_DIRECTLY}:
            return
        self.eligible_count += 1
        predicted_text = _strict_after_own_text(predicted)
        actual_text = _strict_after_own_text(actual)
        if _missing_or_empty(predicted_text) or _missing_or_empty(actual_text):
            if _normalize_text(predicted_text or "") != _normalize_text(actual_text or ""):
                self.empty_mismatch_count += 1
            return
        predicted_normalized = _normalize_text(predicted_text or "")
        actual_normalized = _normalize_text(actual_text or "")
        self.compared_count += 1
        if predicted_normalized == actual_normalized:
            self.exact_match_count += 1
        if _normalize_own_text_for_exact_match(key=key, text=predicted_normalized) == _normalize_own_text_for_exact_match(
            key=key,
            text=actual_normalized,
        ):
            self.normalized_exact_match_count += 1
        self.token_edit_distances.append(_token_edit_distance(predicted_normalized, actual_normalized))
        self.normalized_token_edit_distances.append(
            _token_edit_distance(
                _normalize_own_text_for_exact_match(key=key, text=predicted_normalized),
                _normalize_own_text_for_exact_match(key=key, text=actual_normalized),
            )
        )
        token_f1 = _token_f1(predicted_normalized, actual_normalized)
        if token_f1 is not None:
            self.token_f1_values.append(token_f1)
        char_similarity = _char_similarity(predicted_normalized, actual_normalized)
        self.char_similarity_values.append(char_similarity)
        if (
            token_f1 is not None
            and token_f1 < OWN_TEXT_LOW_SIMILARITY_THRESHOLD
            and len(self.low_similarity_examples) < OWN_TEXT_DIAGNOSTIC_LIMIT
        ):
            self.low_similarity_examples.append(
                OwnTextComparisonDiagnostic(
                    target_key=key,
                    change_kind=actual.change_kind.value,
                    token_f1=token_f1,
                    char_similarity=char_similarity,
                    predicted_after_own_text=predicted_normalized,
                    actual_after_own_text=actual_normalized,
                )
            )

    def metrics(self) -> _OwnTextMetrics:
        token_values = self.token_f1_values
        edit_values = self.token_edit_distances
        normalized_edit_values = self.normalized_token_edit_distances
        char_values = self.char_similarity_values
        low_similarity = sum(1 for value in token_values if value < OWN_TEXT_LOW_SIMILARITY_THRESHOLD)
        return _OwnTextMetrics(
            own_text_eligible_count=self.eligible_count,
            own_text_compared_count=self.compared_count,
            own_text_exact_match_count=self.exact_match_count,
            own_text_exact_match_rate=_ratio(self.exact_match_count, self.compared_count),
            own_text_normalized_exact_match_count=self.normalized_exact_match_count,
            own_text_normalized_exact_match_rate=_ratio(self.normalized_exact_match_count, self.compared_count),
            own_text_token_edit_distance_mean=_rounded_mean(edit_values),
            own_text_token_edit_distance_median=_rounded_median(edit_values),
            own_text_token_edit_distance_p90=_p90(edit_values),
            own_text_token_edit_distance_bucket_counts=_edit_distance_bucket_counts(edit_values),
            own_text_normalized_token_edit_distance_mean=_rounded_mean(normalized_edit_values),
            own_text_normalized_token_edit_distance_median=_rounded_median(normalized_edit_values),
            own_text_normalized_token_edit_distance_p90=_p90(normalized_edit_values),
            own_text_normalized_token_edit_distance_bucket_counts=_edit_distance_bucket_counts(normalized_edit_values),
            own_text_token_f1_mean=None if not token_values else round(mean(token_values), 3),
            own_text_token_f1_min=None if not token_values else round(min(token_values), 3),
            own_text_char_similarity_mean=None if not char_values else round(mean(char_values), 3),
            own_text_char_similarity_min=None if not char_values else round(min(char_values), 3),
            own_text_low_similarity_count=low_similarity,
            own_text_empty_mismatch_count=self.empty_mismatch_count,
            own_text_low_similarity_examples=list(self.low_similarity_examples),
        )


class _ParagraphTextAccumulator:
    def __init__(self) -> None:
        self.eligible_count = 0
        self.compared_count = 0
        self.exact_match_count = 0
        self.normalized_exact_match_count = 0
        self.token_edit_distances: list[int] = []
        self.normalized_token_edit_distances: list[int] = []
        self.token_f1_values: list[float] = []
        self.char_similarity_values: list[float] = []
        self.empty_mismatch_count = 0
        self.low_similarity_examples: list[ParagraphTextComparisonDiagnostic] = []

    def add(self, *, key: str, predicted: PreparedDiffTargetEvidence, actual: PreparedDiffTargetEvidence) -> None:
        predicted_text = _strict_after_text(predicted)
        actual_text = _strict_after_text(actual)
        if _missing_or_empty(actual_text):
            return
        self.eligible_count += 1
        if _missing_or_empty(predicted_text):
            self.empty_mismatch_count += 1
            return
        predicted_normalized = _normalize_text(predicted_text or "")
        actual_normalized = _normalize_text(actual_text or "")
        self.compared_count += 1
        if predicted_normalized == actual_normalized:
            self.exact_match_count += 1
        if _normalize_paragraph_text_for_exact_match(predicted_normalized) == _normalize_paragraph_text_for_exact_match(
            actual_normalized
        ):
            self.normalized_exact_match_count += 1
        self.token_edit_distances.append(_token_edit_distance(predicted_normalized, actual_normalized))
        self.normalized_token_edit_distances.append(
            _token_edit_distance(
                _normalize_paragraph_text_for_exact_match(predicted_normalized),
                _normalize_paragraph_text_for_exact_match(actual_normalized),
            )
        )
        token_f1 = _token_f1(predicted_normalized, actual_normalized)
        if token_f1 is not None:
            self.token_f1_values.append(token_f1)
        char_similarity = _char_similarity(predicted_normalized, actual_normalized)
        self.char_similarity_values.append(char_similarity)
        if (
            token_f1 is not None
            and token_f1 < OWN_TEXT_LOW_SIMILARITY_THRESHOLD
            and len(self.low_similarity_examples) < OWN_TEXT_DIAGNOSTIC_LIMIT
        ):
            self.low_similarity_examples.append(
                ParagraphTextComparisonDiagnostic(
                    paragraph_key=key,
                    token_f1=token_f1,
                    char_similarity=char_similarity,
                    predicted_after_text=predicted_normalized,
                    actual_after_text=actual_normalized,
                )
            )

    def metrics(self) -> _ParagraphTextMetrics:
        token_values = self.token_f1_values
        edit_values = self.token_edit_distances
        normalized_edit_values = self.normalized_token_edit_distances
        char_values = self.char_similarity_values
        low_similarity = sum(1 for value in token_values if value < OWN_TEXT_LOW_SIMILARITY_THRESHOLD)
        return _ParagraphTextMetrics(
            paragraph_text_eligible_count=self.eligible_count,
            paragraph_text_compared_count=self.compared_count,
            paragraph_text_exact_match_count=self.exact_match_count,
            paragraph_text_exact_match_rate=_ratio(self.exact_match_count, self.compared_count),
            paragraph_text_normalized_exact_match_count=self.normalized_exact_match_count,
            paragraph_text_normalized_exact_match_rate=_ratio(self.normalized_exact_match_count, self.compared_count),
            paragraph_text_token_edit_distance_mean=_rounded_mean(edit_values),
            paragraph_text_token_edit_distance_median=_rounded_median(edit_values),
            paragraph_text_token_edit_distance_p90=_p90(edit_values),
            paragraph_text_token_edit_distance_bucket_counts=_edit_distance_bucket_counts(edit_values),
            paragraph_text_normalized_token_edit_distance_mean=_rounded_mean(normalized_edit_values),
            paragraph_text_normalized_token_edit_distance_median=_rounded_median(normalized_edit_values),
            paragraph_text_normalized_token_edit_distance_p90=_p90(normalized_edit_values),
            paragraph_text_normalized_token_edit_distance_bucket_counts=_edit_distance_bucket_counts(normalized_edit_values),
            paragraph_text_token_f1_mean=None if not token_values else round(mean(token_values), 3),
            paragraph_text_token_f1_min=None if not token_values else round(min(token_values), 3),
            paragraph_text_char_similarity_mean=None if not char_values else round(mean(char_values), 3),
            paragraph_text_char_similarity_min=None if not char_values else round(min(char_values), 3),
            paragraph_text_low_similarity_count=low_similarity,
            paragraph_text_empty_mismatch_count=self.empty_mismatch_count,
            paragraph_text_low_similarity_examples=list(self.low_similarity_examples),
        )


def _strict_after_own_text(evidence: PreparedDiffTargetEvidence) -> str | None:
    if "after_own_text" not in evidence.model_fields_set:
        return None
    return evidence.after_own_text


def _strict_after_text(evidence: PreparedDiffTargetEvidence) -> str | None:
    if "after_text" not in evidence.model_fields_set:
        return None
    return evidence.after_text


def _missing_or_empty(text: str | None) -> bool:
    return text is None or _normalize_text(text) == ""


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _normalize_own_text_for_exact_match(*, key: str, text: str) -> str:
    normalized = _normalize_quotes(_normalize_text(text))
    if _is_toc_entry_key(key):
        normalized = _TOC_SEPARATOR_RE.sub(" ", normalized)
    return _normalize_text(normalized)


def _normalize_paragraph_text_for_exact_match(text: str) -> str:
    return _normalize_text(_normalize_quotes(text))


def _normalize_quotes(text: str) -> str:
    return text.translate(
        str.maketrans(
            {
                "\u201e": '"',
                "\u201c": '"',
                "\u201d": '"',
                "\u201f": '"',
                "\u00ab": '"',
                "\u00bb": '"',
                "\u201a": "'",
                "\u2018": "'",
                "\u2019": "'",
                "\u201b": "'",
            }
        )
    )


def _is_toc_entry_key(key: str) -> bool:
    return key.split("/")[-1].startswith("TOCEntry:")


def _char_similarity(left: str, right: str) -> float:
    return round(SequenceMatcher(a=left, b=right).ratio(), 3)


def _token_f1(left: str, right: str) -> float | None:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens and not right_tokens:
        return None
    if not left_tokens or not right_tokens:
        return 0.0
    left_counts = Counter(left_tokens)
    right_counts = Counter(right_tokens)
    overlap = sum((left_counts & right_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(left_counts.values())
    recall = overlap / sum(right_counts.values())
    return round(2 * precision * recall / (precision + recall), 3)


def _token_edit_distance(left: str, right: str) -> int:
    left_tokens = _edit_tokens(left)
    right_tokens = _edit_tokens(right)
    return int(Levenshtein.distance(left_tokens, right_tokens))


def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _TOKEN_RE.finditer(text)]


def _edit_tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _EDIT_TOKEN_RE.finditer(text)]


def _rounded_mean(values: list[int]) -> float | None:
    return None if not values else round(mean(values), 3)


def _rounded_median(values: list[int]) -> float | None:
    return None if not values else round(float(median(values)), 3)


def _p90(values: list[int]) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[ceil(0.9 * len(ordered)) - 1]


def _edit_distance_bucket_counts(values: list[int]) -> dict[str, int]:
    counts = {bucket: 0 for bucket in ["0", "1", "2", "3-5", "6-10", "11-25", "26-50", ">50"]}
    for value in values:
        counts[_edit_distance_bucket(value)] += 1
    return counts


def _edit_distance_bucket(value: int) -> str:
    if value <= 2:
        return str(value)
    if value <= 5:
        return "3-5"
    if value <= 10:
        return "6-10"
    if value <= 25:
        return "11-25"
    if value <= 50:
        return "26-50"
    return ">50"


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


__all__ = [
    "ApplicationDiffMetrics",
    "ApplicationPathMetrics",
    "ApplicationScopedDiffMetrics",
    "CONTENT_THRESHOLD",
    "OWN_TEXT_LOW_SIMILARITY_THRESHOLD",
    "OwnTextComparisonDiagnostic",
    "ParagraphTextComparisonDiagnostic",
    "canonical_vs_consolidated_metric_key",
    "compute_path_application_metrics",
    "compute_scoped_application_metrics",
    "compute_window_application_metrics",
    "direct_metric_keys",
]
