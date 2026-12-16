"""Per-unit result table of an application run, checked against the stored aggregates.

Writes one row per amendment unit: status, reason, limit, and whether target set, change
kind and text equal the reference. The tables under results/units are excerpts of these
tables (the columns the paper uses).

Command line, from the root of the repository, for a run that ``mv-law apply`` wrote and
``mv-law score`` scored:

    python3 analysis/units/build_unit_table.py --app-dir <run> \
        --score-dir <run>/score --out-dir <folder> --prefix <name>

--no-hash-check skips the SHA-256 comparison of the files read with the hashes recorded
in run_seal.json, score_completion.json and data/manifest.json.

Inputs (all read-only):
  --app-dir:
    application/run_contract.json, run_seal.json, window_assignments.json,
    run_notes.json and responses/ (plan donor and planning issues),
    <law>/application_provenance_report.json, and per window
    <law>/windows/<checkpoint>/: application_provenance_trace.jsonl,
    predicted_diffs/<window>.prepared_diff.json,
    predicted_path_diffs/<window>/<doc>__<unit>.prepared_diff.json,
    sources/<window>/<doc>_<unit>.md
  --score-dir:
    score_summary.json, score_completion.json,
    enriched/<law>/application_provenance_report.json,
    metrics/<law>/application_metrics_by_window.json
  --data-dir (default: data):
    evaluation.json, manifest.json, application.json (hash only),
    snapshots/<law>/<date>.xml, amendment_trees/<law>/<doc>__<unit>.md

Outputs (written below --out-dir only; the names start with --prefix):
  <prefix>_units.csv               one row per amendment unit (1,862 rows)
  <prefix>_nonmatching_units.csv   applied units that miss at least one criterion
  nonmatching_texts/<law>/<window>/<doc>__<unit>.json
                                   predicted and reference state of every affected node
  <prefix>_self_check.json         every comparison with a stored aggregate
  <prefix>_window_checks.csv       per window: recomputed and stored joint counts
  <prefix>_op_results.csv          one row per recorded operation result
  <prefix>_limit_failures.csv      one row per recorded limit failure

What is recomputed and how:
  * Status, reason code and error of each unit come from the stored reports. The
    script also replays them from the operation results in the window traces (rule of
    _apply_canonical_results_to_path_traces in canonical_tx_runner.py) and reports
    every unit where the replay differs.
  * The joint outcome of each applied unit (target set, change kind, own text) is not
    stored per unit. It is recomputed with the rule of
    _compute_applied_unit_joint_metrics in
    mv_law/matcher_graph/application_provenance/application_metrics.py. The reference
    diff of each window is rebuilt from the two released snapshots with
    reference_diff.py (same folder).
  * The limit kind, stage, profile and endpoint are parsed from the error message text
    with two fixed regular expressions (_LIMIT_OUTPUT_RE for the output-token cap,
    _LIMIT_TIME_RE for the stage time limit); a message that matches neither is
    classified as "other".

The script reads runs of this package (response protocol bounded_structured_16k_v1) and
refuses others.

Exit status: 0 if every self-check passes, 1 otherwise (outputs are written in both
cases). Standard library and analysis.common only; no random numbers; deterministic.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import reference_diff as cr  # noqa: E402 (module in the same folder)

from analysis.common import files, keys  # noqa: E402 (repository root on path)

RESPONSE_PROTOCOL = "bounded_structured_16k_v1"

REFLECT_PROBABLY_WRONG = "canonical_reflect_required_exhausted_probably_wrong"
REFLECT_WARNING = "canonical_reflect_exhausted_warning"
REFLECT_CODES = (REFLECT_PROBABLY_WRONG, REFLECT_WARNING)
DEPENDENCY_CODE = "canonical_dependency_manual_review"

# Reason codes of needs_review operation results, by the component that emits them
# (file names relative to mv_law).
_MODEL_OUTPUT_CHECK = "model output check (application/canonical/payload.py)"
_RENAME = (
    "deterministic rename (matcher_graph/application_provenance/canonical_tx_runner.py)"
)
VALIDATION_CODE_ORIGIN = {
    "invalid_canonical_xml": _MODEL_OUTPUT_CHECK,
    "invalid_xml": _MODEL_OUTPUT_CHECK,
    "text_update_changed_children": _MODEL_OUTPUT_CHECK,
    "text_update_changed_title": _MODEL_OUTPUT_CHECK,
    "illegal_child_type": _MODEL_OUTPUT_CHECK,
    "alphabetic_num_identifier": _MODEL_OUTPUT_CHECK,
    "task_root_type_mismatch": _MODEL_OUTPUT_CHECK,
    "rename_target_collision": _RENAME,
    "rename_source_unresolved": _RENAME,
    "canonical_context_empty": (
        "prompt context selection (application/canonical/materializer.py)"
    ),
}

# Result statuses of an operation (canonical_tx_runner.py).
SUCCESSFUL_OP_STATUSES = frozenset(
    {"applied_verified", "applied_with_reflect_warnings"}
)
NON_FAILURE_OP_STATUSES = SUCCESSFUL_OP_STATUSES | {"applied_no_effect"}
TERMINAL_UNIT_STATUSES = frozenset(
    {"failed_rolled_back", "needs_review", "partial_applied", "exception_rolled_back"}
)

# The two message patterns of a limit failure: the output-token cap and the stage
# time limit.
_LIMIT_OUTPUT_RE = re.compile(
    r"structured response reached its effective one-shot output-token cap: "
    r"profile='(?P<profile>[^']*)' stage='(?P<stage>[^']*)' "
    r"endpoint='(?P<endpoint>[^']*)' "
    r"configured_output_tokens=(?P<configured>\d+) "
    r"effective_requested_output_tokens=(?P<effective>\d+)"
)
_LIMIT_TIME_RE = re.compile(
    r"structured generation reached its configured total stage service-time limit: "
    r"profile='(?P<profile>[^']*)' stage='(?P<stage>[^']*)' "
    r"endpoint='(?P<endpoint>[^']*)' "
    r"limit_seconds=(?P<limit>[0-9.]+) consumed_seconds=(?P<consumed>[0-9.]+)"
)

_WHITESPACE_RE = re.compile(r"\s+", flags=re.UNICODE)
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_EDIT_TOKEN_RE = re.compile(r"\([A-Za-z0-9]+\)|\w+|[^\w\s]", flags=re.UNICODE)
_TOC_SEPARATOR_RE = re.compile(r"\s*\|\s*")
_QUOTE_TABLE = str.maketrans(
    {
        "„": '"',
        "“": '"',
        "”": '"',
        "‟": '"',
        "«": '"',
        "»": '"',
        "‚": "'",
        "‘": "'",
        "’": "'",
        "‛": "'",
    }
)

JOINT_FIELDS = (
    "applied_unit_count",
    "target_set_exact_unit_count",
    "target_set_nonexact_unit_count",
    "target_set_indeterminate_unit_count",
    "kind_mismatch_unit_count",
    "text_not_applicable_unit_count",
    "text_indeterminate_unit_count",
    "text_comparable_unit_count",
    "whitespace_exact_unit_count",
    "raw_character_distance_0_unit_count",
    "raw_character_distance_1_unit_count",
    "raw_character_distance_2_unit_count",
    "raw_character_distance_gt2_unit_count",
    "whitespace_character_distance_0_unit_count",
    "whitespace_character_distance_1_unit_count",
    "whitespace_character_distance_2_unit_count",
    "whitespace_character_distance_gt2_unit_count",
    "token_distance_0_unit_count",
    "token_distance_1_unit_count",
    "token_distance_2_unit_count",
    "token_distance_gt2_unit_count",
)

# Count fields of the stored window metrics that are recomputed as an additional check
# of the rebuilt reference diff (both the "metrics" and the "evaluable_metrics" block).
SCOPED_FIELDS = (
    "gold_key_count",
    "predicted_eval_key_count",
    "actual_canonical_direct_key_count",
    "direct_key_overlap_count",
    "direct_key_missing_count",
    "direct_key_extra_count",
    "gold_missing_in_actual_count",
    "actual_outside_gold_direct_key_count",
    "change_kind_compared_count",
    "change_kind_match_count",
    "change_kind_mismatch_count",
    "added_match_count",
    "removed_match_count",
    "modified_directly_match_count",
    "own_text_eligible_count",
    "own_text_compared_count",
    "own_text_exact_match_count",
    "own_text_normalized_exact_match_count",
    "own_text_low_similarity_count",
    "own_text_empty_mismatch_count",
)
EDIT_BUCKETS = ("0", "1", "2", "3-5", "6-10", "11-25", "26-50", ">50")

EVALUABLE_STATUSES = {
    "applied",
    "applied_no_effect",
    "covered_by_other_path",
    "true_no_effect",
    "partial_applied",
}

# Change kinds a window trace may record for a key (path_local_diff).
TRACE_CHANGE_KINDS = (
    cr.ADDED,
    cr.REMOVED,
    cr.MODIFIED_DIRECTLY,
    cr.MODIFIED_INDIRECTLY,
    "no_change",
)

# Fields of a unit trace that the application report and the score report share.
COMPARED_TRACE_FIELDS = (
    "status",
    "status_reason",
    "plan_op_count",
    "applied_op_count",
    "op_failure_count",
    "path_local_diff",
    "error",
)
# Fields of a unit trace that replay_unit_status() recomputes.
REPLAYED_FIELDS = (
    "status",
    "status_reason",
    "error",
    "applied_op_count",
    "op_failure_count",
)

# Result of the joint metric for one unit (joint_outcome); empty for other units.
JOINT_KEYS = (
    "target_set",
    "kind_match",
    "text_class",
    "raw_char_distance",
    "whitespace_char_distance",
    "token_distance",
    "joint_class",
    "indeterminate_reason",
    "indeterminate_empty_pattern",
    "indeterminate_other_targets_text",
)

LIMIT_KEYS = (
    "limit_kind",
    "limit_stage",
    "limit_profile",
    "limit_endpoint",
)

TEXTS_NOTE = (
    "Own text is the text of the node itself without its child nodes. 'final tree' is "
    "the statute tree after all units of the window were processed, so a node shared "
    "with another unit shows the joint result."
)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def safe_name(value: str) -> str:
    """trace_io.safe_name()."""
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", value).strip("_") or "x"


def unit_file_stem(document_id: str | None, unit_id: str, separator: str = "__") -> str:
    """File name of a unit without extension, as the pipeline writes it."""
    return f"{safe_name(document_id or 'doc')}{separator}{safe_name(unit_id)}"


def normalize_text(text: str) -> str:
    """metrics._normalize_text(): whitespace runs collapsed to one space, ends cut."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def edit_tokens(text: str) -> list[str]:
    """Case-folded tokens of the token edit distance."""
    return [match.group(0).casefold() for match in _EDIT_TOKEN_RE.finditer(text)]


def levenshtein(left, right) -> int:
    """Levenshtein distance (unit costs) of two sequences, bit-parallel.

    Algorithm of Myers (1999) in the formulation of Hyyro (2003).
    """
    if left == right:
        return 0
    n = len(left)
    m = len(right)
    if n == 0:
        return m
    if m == 0:
        return n
    peq = {}
    for index, symbol in enumerate(left):
        peq[symbol] = peq.get(symbol, 0) | (1 << index)
    mask = (1 << n) - 1
    last = 1 << (n - 1)
    pv = mask
    mv = 0
    score = n
    for symbol in right:
        eq = peq.get(symbol, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & last:
            score += 1
        elif mh & last:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def levenshtein_reference(left, right) -> int:
    """Plain dynamic-programming Levenshtein distance; used only by the self-test."""
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        current = [i]
        for j, b in enumerate(right, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b))
            )
        previous = current
    return previous[-1]


def token_edit_distance(left: str, right: str) -> int:
    """Levenshtein distance of the two token sequences (edit_tokens)."""
    return levenshtein(edit_tokens(left), edit_tokens(right))


def token_f1(left: str, right: str) -> float | None:
    """F1 of the case-folded word tokens, rounded to three digits."""
    left_tokens = [match.group(0).casefold() for match in _TOKEN_RE.finditer(left)]
    right_tokens = [match.group(0).casefold() for match in _TOKEN_RE.finditer(right)]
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


def normalize_own_text_for_exact_match(key: str, text: str) -> str:
    """Own text with typographic quotes unified (and TOC separators removed)."""
    normalized = normalize_text(text).translate(_QUOTE_TABLE)
    if key.split("/")[-1].startswith("TOCEntry:"):
        normalized = _TOC_SEPARATOR_RE.sub(" ", normalized)
    return normalize_text(normalized)


def edit_bucket(value: int) -> str:
    """Bucket of a token edit distance (EDIT_BUCKETS)."""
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


def parse_limit(message: str | None) -> dict | None:
    """Limit kind, profile, stage and endpoint named in an error message, or None."""
    if not message:
        return None
    match = _LIMIT_OUTPUT_RE.search(message)
    if match:
        return {
            "kind": "output_cap",
            "profile": match.group("profile"),
            "stage": match.group("stage"),
            "endpoint": match.group("endpoint"),
            "configured_output_tokens": int(match.group("configured")),
            "effective_requested_output_tokens": int(match.group("effective")),
        }
    match = _LIMIT_TIME_RE.search(message)
    if match:
        return {
            "kind": "time",
            "profile": match.group("profile"),
            "stage": match.group("stage"),
            "endpoint": match.group("endpoint"),
            "limit_seconds": float(match.group("limit")),
            "consumed_seconds": float(match.group("consumed")),
        }
    return None


def limit_family(limit: dict | None) -> str:
    """Abstain family of a limit failure; "other" for a message of no known form."""
    if limit is None:
        return "other"
    return "limit_output_cap" if limit["kind"] == "output_cap" else "limit_time"


def first_error(record: dict) -> dict:
    """First error of an operation result, or an empty dict."""
    return record["errors"][0] if record["errors"] else {}


def record_limit(record: dict) -> dict | None:
    """Limit named by a rolled-back operation result, or None."""
    if record["result_status"] != "exception_rolled_back":
        return None
    return parse_limit(first_error(record).get("message"))


def direct_evidence_by_metric_key(changed_target_keys, target_evidence) -> dict:
    """metrics._direct_evidence_by_metric_key() with canonical_v1 keys."""
    out = {}
    for key in changed_target_keys:
        evidence = target_evidence.get(key)
        if evidence is None:
            continue
        if evidence.get("change_kind") in cr.DIRECT_CHANGE_KINDS:
            out.setdefault(cr.metric_key(key), evidence)
    return out


def missing_text(text: str | None) -> bool:
    """True for an own text that is absent or whitespace only."""
    return text is None or normalize_text(text) == ""


def _is_toc_path(path) -> bool:
    """True if a stored target path addresses the table of contents."""
    segments = (path or {}).get("segments") or []
    if not segments:
        return False
    return segments[0].get("type") == "TOC" or segments[-1].get("type") in {
        "TOCEntry",
        "TOCHeading",
    }


def is_toc_plan_op(op: dict) -> bool:
    """canonical_tx_runner._is_toc_op() on a stored plan operation."""
    if op.get("scope") == "toc":
        return True
    targets = list(op.get("affected_targets") or []) + list(
        op.get("result_targets") or []
    )
    if any(_is_toc_path(path) for path in targets):
        return True
    anchor = op.get("insert_anchor")
    return bool(anchor and _is_toc_path(anchor.get("target")))


# --------------------------------------------------------------------------
# Loading of the run records
# --------------------------------------------------------------------------


class Context:
    """Paths, run records and released data of the run (filled by load_context)."""


def load_context(args) -> Context:
    """Read the run contract, seal, provenance, profile, score and released data."""
    ctx = Context()
    ctx.app_dir = os.path.abspath(args.app_dir)
    ctx.application_dir = os.path.join(ctx.app_dir, "application")
    ctx.score_dir = os.path.abspath(args.score_dir)
    ctx.data_dir = os.path.abspath(args.data_dir)
    ctx.out_dir = os.path.abspath(args.out_dir)
    ctx.verify_hashes = not args.no_hash_check
    ctx.hash_checks = Counter()
    ctx.hash_failures = []

    application = ctx.application_dir
    ctx.run_contract_path = os.path.join(application, "run_contract.json")
    ctx.run_seal_path = os.path.join(application, "run_seal.json")
    ctx.score_summary_path = os.path.join(ctx.score_dir, "score_summary.json")
    ctx.score_completion_path = os.path.join(ctx.score_dir, "score_completion.json")

    ctx.run_contract = files.read_json(ctx.run_contract_path)
    ctx.run_seal = files.read_json(ctx.run_seal_path)
    response_protocol = ctx.run_contract.get("response_protocol")
    if response_protocol != RESPONSE_PROTOCOL:
        raise SystemExit(
            f"{ctx.run_contract_path}: response protocol {response_protocol!r}; "
            f"this script reads runs with {RESPONSE_PROTOCOL!r}"
        )
    # Information condition of the run: "blind" (every run except the given targets)
    # or "oracle_targets" (O: the released target keys are supplied). The blind-run
    # self-check expects no supplied keys only in a blind run.
    ctx.information_condition = ctx.run_contract.get("information_condition", "blind")
    ctx.plan_donor_application_dir = find_plan_donor(ctx.application_dir, ctx.app_dir)
    journal_dirs = [ctx.application_dir]
    if ctx.plan_donor_application_dir:
        journal_dirs.append(ctx.plan_donor_application_dir)
    # Units whose journaled plan reports a planning issue of severity "error"
    # (key: law-window, document, unit).
    ctx.plan_error_units = read_plan_error_units(journal_dirs)
    ctx.score_summary = files.read_json(ctx.score_summary_path)
    ctx.score_completion = files.read_json(ctx.score_completion_path)
    ctx.evaluation = files.read_json(os.path.join(ctx.data_dir, "evaluation.json"))
    ctx.manifest = files.read_json(os.path.join(ctx.data_dir, "manifest.json"))

    ctx.checkpoint_by_window = read_checkpoints(ctx)
    ctx.reviewed_keys = {
        (
            window["law"],
            window["from_date"],
            window["to_date"],
            unit["document_id"],
            unit["unit_id"],
        ): list(unit["expected_target_keys"])
        for window in ctx.evaluation["windows"]
        for unit in window["source_units"]
    }
    ctx.snapshot_sha = {item["path"]: item["sha256"] for item in ctx.manifest["items"]}
    ctx.tree_cache = {}
    return ctx


def find_plan_donor(application_dir: str, app_dir: str) -> str | None:
    """application/ folder of the run whose journaled plans this run replays, or None.

    A run with a plan donor (ablation P) asks no model for plans: its planning answers
    come from the journal of the sealed donor run named by its seal in
    application/run_notes.json. The donor is found among the sibling run folders by
    that SHA-256, and its journaled plans are read as well.
    """
    notes_path = os.path.join(application_dir, "run_notes.json")
    if not os.path.exists(notes_path):
        return None
    notes = files.read_json(notes_path)
    donor_seal = notes.get("donor_seal_sha256")
    if notes.get("schema_version") != "mv_law_plan_donor_use_v1" or not donor_seal:
        return None
    siblings = os.path.dirname(app_dir)
    pattern = os.path.join(siblings, "*", "application", "run_seal.json")
    for seal_path in sorted(glob.glob(pattern)):
        if files.sha256_file(seal_path) == donor_seal:
            return os.path.dirname(seal_path)
    print(
        f"warning: plan donor with seal {donor_seal} not found next to {app_dir}; "
        "plan issues of the donor not read"
    )
    return None


def read_plan_error_units(journal_dirs: list[str]) -> set[tuple[str, str, str]]:
    """Units whose journaled plan has a planning issue of severity "error"."""
    units = set()
    for journal_dir in journal_dirs:
        pattern = os.path.join(journal_dir, "responses", "*", "*", "*.json")
        for path in glob.glob(pattern):
            entry = files.read_json(path)
            request = entry.get("request") or {}
            if request.get("step_name") != "step1_plan":
                continue
            if entry.get("outcome") != "response":
                continue
            issues = (entry.get("response") or {}).get("planning_issues") or []
            if any(
                isinstance(issue, dict) and issue.get("severity") == "error"
                for issue in issues
            ):
                parts = str(request.get("logical_request_id", "")).split(":")
                if len(parts) >= 3:
                    units.add((parts[0], parts[1], parts[2]))
    return units


def read_checkpoints(ctx: Context) -> dict[tuple[str, str, str], str]:
    """Folder name of every window in the run, by (law, from date, to date)."""
    if "windows" in ctx.run_contract:
        return {
            (window["law"], window["from_date"], window["to_date"]): window[
                "checkpoint_key"
            ]
            for window in ctx.run_contract["windows"]
        }
    # Revised code: the windows and their folder names stand in window_assignments.json.
    assignments = files.read_json(
        os.path.join(ctx.application_dir, "window_assignments.json")
    )
    return {
        (window["law"], window["from_date"], window["to_date"]): window["window_key"]
        for window in assignments["assignments"]
    }


def _verify_listed_file(ctx, kind, root, relative_path, record, record_name):
    """Compare root/relative_path with the hash that record lists under artifact_sha256.

    Counts the result in ctx.hash_checks as "<kind>_ok", "<kind>_mismatch" or
    "<kind>_not_listed".
    """
    if not ctx.verify_hashes:
        return
    expected = record["artifact_sha256"].get(relative_path)
    path = os.path.join(root, relative_path)
    if expected is None:
        ctx.hash_checks[f"{kind}_not_listed"] += 1
        ctx.hash_failures.append(
            {"file": path, "problem": f"not listed in {record_name} artifact_sha256"}
        )
        return
    actual = files.sha256_file(path)
    if actual == expected:
        ctx.hash_checks[f"{kind}_ok"] += 1
    else:
        ctx.hash_checks[f"{kind}_mismatch"] += 1
        ctx.hash_failures.append(
            {
                "file": path,
                "problem": f"sha256 differs from {record_name}",
                "expected": expected,
                "actual": actual,
            }
        )


def verify_seal_file(ctx: Context, relative_path: str) -> None:
    """Compare a file below APP/application with the hash recorded in run_seal.json."""
    _verify_listed_file(
        ctx, "seal", ctx.application_dir, relative_path, ctx.run_seal, "run_seal.json"
    )


def verify_score_file(ctx: Context, relative_path: str) -> None:
    """Compare a file below SCORE with the hash in score_completion.json."""
    _verify_listed_file(
        ctx,
        "score",
        ctx.score_dir,
        relative_path,
        ctx.score_completion,
        "score_completion.json",
    )


def verify_application_report(ctx: Context, law: str, path: str) -> None:
    """Compare a statute's application report with run_seal.json."""
    if not ctx.verify_hashes:
        return
    expected = ctx.run_seal["application_report_sha256"].get(law)
    actual = files.sha256_file(path)
    if expected == actual:
        ctx.hash_checks["seal_ok"] += 1
    else:
        ctx.hash_checks["seal_mismatch"] += 1
        ctx.hash_failures.append(
            {
                "file": path,
                "problem": "sha256 differs from run_seal.json "
                "application_report_sha256",
            }
        )


def verify_snapshot(ctx: Context, relative: str, path: str) -> None:
    """Compare a released snapshot with the hash listed in data/manifest.json."""
    expected = ctx.snapshot_sha.get(relative)
    actual = files.sha256_file(path)
    if expected is None:
        ctx.hash_checks["snapshot_not_listed"] += 1
        ctx.hash_failures.append(
            {"file": path, "problem": "not listed in data/manifest.json"}
        )
    elif expected == actual:
        ctx.hash_checks["snapshot_ok"] += 1
    else:
        ctx.hash_checks["snapshot_mismatch"] += 1
        ctx.hash_failures.append(
            {"file": path, "problem": "sha256 differs from data/manifest.json"}
        )


def canonical_tree(ctx: Context, law: str, date: str):
    """Canonical tree of a released snapshot, its index by metric key, and its path."""
    cache_key = (law, date)
    if cache_key not in ctx.tree_cache:
        relative = f"snapshots/{law}/{date}.xml"
        path = os.path.join(ctx.data_dir, relative)
        if ctx.verify_hashes:
            verify_snapshot(ctx, relative, path)
        document = cr.from_xml_path(path, law, date)
        index = {}
        for node in document.iter_nodes():
            index.setdefault(cr.metric_key(node.key), node)
        ctx.tree_cache[cache_key] = (document, index, path)
    return ctx.tree_cache[cache_key]


# --------------------------------------------------------------------------
# Window traces: operation results per unit, replay of the unit status
# --------------------------------------------------------------------------


def read_window_trace(path: str) -> tuple[dict, list]:
    """Planned events by (document, unit) and the applied groups of a window trace."""
    planned = {}
    groups = []
    for event in files.read_jsonl(path):
        kind = event.get("event")
        if kind == "path_planned":
            planned[(event.get("document_id"), event.get("unit_id"))] = event
        elif kind == "canonical_tx_applied":
            groups.append(event)
    return planned, groups


def _no_op_outcome(status, reason, error):
    """Outcome of a unit for which no operation ran."""
    return {
        "status": status,
        "status_reason": reason,
        "error": error,
        "applied_op_count": 0,
        "op_failure_count": 0,
    }


def replay_unit_status(
    planning_failed,
    plan_op_count,
    op_results,
    *,
    planned_error=None,
    plan_has_error_issue=False,
):
    """_apply_canonical_results_to_path_traces() and _finalize_unresolved_path_traces().

    A planning answer that reached the output-token cap becomes needs_review with reason
    step1_output_cap. A plan whose own planning issues include one of severity "error"
    is not executed and becomes plan_failed (read from the journaled plan, because the
    trace does not record the issues).
    """
    if planning_failed and planned_error:
        limit = parse_limit(planned_error.get("message"))
        if limit is not None and limit["kind"] == "output_cap":
            if limit["stage"] == "step1_plan":
                # The report keeps the planned event's error as it is.
                return _no_op_outcome(
                    "needs_review", "step1_output_cap", dict(planned_error)
                )
    if not planning_failed and plan_has_error_issue and not op_results:
        return _no_op_outcome(
            "plan_failed",
            None,
            {
                "type": "NativeStep1PlanningIssue",
                "message": "Step1 plan contains errors.",
            },
        )
    if planning_failed:
        return _no_op_outcome(
            "planning_failed",
            None,
            {
                "type": "PlanningFailed",
                "message": "No native Step1 plan is available for application.",
            },
        )
    status = "planned"
    reason = None
    error = None
    applied = 0
    failed = 0
    for result in op_results:
        result_status = result["result_status"]
        errors = result["errors"]
        if result_status in SUCCESSFUL_OP_STATUSES:
            applied += 1
        if result_status not in NON_FAILURE_OP_STATUSES:
            failed += 1
        if result_status in SUCCESSFUL_OP_STATUSES:
            if status not in TERMINAL_UNIT_STATUSES:
                status = "applied"
        elif result_status == "needs_review":
            status = "needs_review"
        elif result_status == "exception_rolled_back":
            status = "exception_rolled_back"
        elif result_status == "not_applicable":
            status = "not_applicable"
        elif result_status == "applied_no_effect":
            if status not in {
                "applied",
                "failed_rolled_back",
                "needs_review",
                "partial_applied",
            }:
                status = "applied_no_effect"
        else:
            status = "partial_applied" if applied else "failed_rolled_back"
        if errors:
            first = errors[0]
            if reason is None:
                reason = str(first.get("code") or first.get("message") or result_status)
            error = {
                "type": "CanonicalTxOutcome",
                "message": result_status,
                "errors": errors,
            }
    if status == "planned":
        if plan_op_count <= 0:
            status = "true_no_effect"
            reason = "step1_no_ops"
        else:
            # expected_target_keys are empty in a blind run, so the "covered by other
            # path" branch cannot fire.
            status = "skipped_no_diff_error"
            reason = "planned_ops_without_materialized_diff"
            error = {
                "type": "CanonicalTxNoMaterializedDiff",
                "message": "Step1 planned operations, but no materialized canonical "
                "diff was attributed to this path.",
            }
    return {
        "status": status,
        "status_reason": reason,
        "error": error,
        "applied_op_count": applied,
        "op_failure_count": failed,
    }


def op_result_family(result_status: str, errors: list) -> str | None:
    """Family of one failing operation result; None for a result that is no failure."""
    if result_status == "exception_rolled_back":
        message = errors[0].get("message") if errors else ""
        return limit_family(parse_limit(message))
    if result_status == "needs_review":
        code = errors[0].get("code") if errors else None
        if code == DEPENDENCY_CODE:
            return "dependency_planner"
        if code in VALIDATION_CODE_ORIGIN:
            return "validation"
        return "other"
    if result_status in NON_FAILURE_OP_STATUSES:
        return None
    return "other"


# --------------------------------------------------------------------------
# Joint metric per applied unit
# --------------------------------------------------------------------------


def empty_joint() -> dict:
    """Joint result of a unit that was not applied: every field empty."""
    return dict.fromkeys(JOINT_KEYS, "")


def _indeterminate_target_set(out: dict, reason: str) -> dict:
    """Mark a joint result as target set indeterminate, with the reason."""
    out["target_set"] = "indeterminate"
    out["joint_class"] = "target_set_indeterminate"
    out["indeterminate_reason"] = reason
    return out


def trace_direct_keys(path_local_diff: dict) -> set[str] | None:
    """Metric keys the trace records as direct changes; None for an unknown kind."""
    direct = set()
    for key, raw_kind in path_local_diff.items():
        if raw_kind not in TRACE_CHANGE_KINDS:
            return None
        if raw_kind in cr.DIRECT_CHANGE_KINDS:
            direct.add(cr.metric_key(key))
    return direct


def text_target_pairs(expected_keys, predicted_evidence, reference_direct):
    """(predicted, reference) evidence of the added and modified reviewed nodes.

    None if a reviewed node lacks on one side or has another change kind there.
    """
    pairs = []
    for key in sorted(expected_keys):
        predicted_target = predicted_evidence.get(key)
        actual_target = reference_direct.get(key)
        if (
            predicted_target is None
            or actual_target is None
            or predicted_target.get("change_kind") != actual_target.get("change_kind")
        ):
            return None
        if actual_target.get("change_kind") in (cr.ADDED, cr.MODIFIED_DIRECTLY):
            pairs.append((predicted_target, actual_target))
    return pairs


def describe_indeterminate(target_pairs) -> tuple[str, str]:
    """Which side has an empty own text, and whether the other targets are equal.

    A description of an indeterminate unit beyond the stored rule.
    """
    both_empty = predicted_only = reference_only = 0
    other_exact = None
    for predicted_target, actual_target in target_pairs:
        predicted_text = predicted_target.get("after_own_text")
        actual_text = actual_target.get("after_own_text")
        predicted_missing = missing_text(predicted_text)
        actual_missing = missing_text(actual_text)
        if predicted_missing and actual_missing:
            both_empty += 1
        elif predicted_missing:
            predicted_only += 1
        elif actual_missing:
            reference_only += 1
        else:
            equal = normalize_text(predicted_text) == normalize_text(actual_text)
            other_exact = equal if other_exact is None else (other_exact and equal)
    pattern = (
        f"both_empty:{both_empty};predicted_empty_only:{predicted_only};"
        f"reference_empty_only:{reference_only}"
    )
    if other_exact is None:
        return pattern, "none"
    return pattern, "exact" if other_exact else "mismatch"


def joint_outcome(path_diff, path_local_diff, expected_keys_raw, reference_direct):
    """_compute_applied_unit_joint_metrics() for one applied unit.

    Returns a dict with the class of the unit and, if comparable, the three distances.
    """
    out = empty_joint()
    if path_diff is None:
        return _indeterminate_target_set(out, "missing prepared path artifact")
    predicted_evidence = direct_evidence_by_metric_key(
        path_diff["changed_target_keys"], path_diff["target_evidence"]
    )
    artifact_keys = set(predicted_evidence)
    trace_keys = trace_direct_keys(path_local_diff)
    if trace_keys is None or trace_keys != artifact_keys:
        return _indeterminate_target_set(out, "trace/artifact direct-set disagreement")
    expected_keys = {cr.metric_key(key) for key in expected_keys_raw}
    if not expected_keys:
        return _indeterminate_target_set(out, "empty expected target set")
    if artifact_keys != expected_keys:
        out["target_set"] = "nonexact"
        out["joint_class"] = "target_set_nonexact"
        return out
    out["target_set"] = "exact"
    target_pairs = text_target_pairs(
        expected_keys, predicted_evidence, reference_direct
    )
    if target_pairs is None:
        out["kind_match"] = 0
        out["joint_class"] = "kind_mismatch"
        return out
    out["kind_match"] = 1
    if not target_pairs:
        out["text_class"] = "not_applicable"
        out["joint_class"] = "text_not_applicable"
        return out
    raw_distances = []
    whitespace_distances = []
    token_distances = []
    for predicted_target, actual_target in target_pairs:
        predicted_text = predicted_target.get("after_own_text")
        actual_text = actual_target.get("after_own_text")
        if missing_text(predicted_text) or missing_text(actual_text):
            break
        raw_distances.append(levenshtein(predicted_text, actual_text))
        whitespace_distances.append(
            levenshtein(normalize_text(predicted_text), normalize_text(actual_text))
        )
        token_distances.append(token_edit_distance(predicted_text, actual_text))
    if len(raw_distances) != len(target_pairs):
        out["text_class"] = "indeterminate"
        out["joint_class"] = "text_indeterminate"
        out["indeterminate_reason"] = "missing or empty reference or predicted own text"
        pattern, other_targets = describe_indeterminate(target_pairs)
        out["indeterminate_empty_pattern"] = pattern
        out["indeterminate_other_targets_text"] = other_targets
        return out
    whitespace_max = max(whitespace_distances)
    out["raw_char_distance"] = max(raw_distances)
    out["whitespace_char_distance"] = whitespace_max
    out["token_distance"] = max(token_distances)
    if whitespace_max == 0:
        out["text_class"] = "exact"
        out["joint_class"] = "match_all_three"
    else:
        out["text_class"] = "mismatch"
        out["joint_class"] = "text_mismatch"
    return out


def joint_counters(joint_rows) -> dict[str, int]:
    """The 21 joint counters of a window from the joint results of its units."""
    counts = dict.fromkeys(JOINT_FIELDS, 0)
    for row in joint_rows:
        counts["applied_unit_count"] += 1
        if row["target_set"] == "indeterminate":
            counts["target_set_indeterminate_unit_count"] += 1
            continue
        if row["target_set"] == "nonexact":
            counts["target_set_nonexact_unit_count"] += 1
            continue
        counts["target_set_exact_unit_count"] += 1
        if row["kind_match"] == 0:
            counts["kind_mismatch_unit_count"] += 1
            continue
        if row["text_class"] == "not_applicable":
            counts["text_not_applicable_unit_count"] += 1
            continue
        if row["text_class"] == "indeterminate":
            counts["text_indeterminate_unit_count"] += 1
            continue
        counts["text_comparable_unit_count"] += 1
        if row["whitespace_char_distance"] == 0:
            counts["whitespace_exact_unit_count"] += 1
        for prefix, column in (
            ("raw_character", "raw_char_distance"),
            ("whitespace_character", "whitespace_char_distance"),
            ("token", "token_distance"),
        ):
            value = row[column]
            bucket = str(value) if value <= 2 else "gt2"
            counts[f"{prefix}_distance_{bucket}_unit_count"] += 1
    return counts


# --------------------------------------------------------------------------
# Stored window metrics recomputed as a check of the rebuilt reference diff
# --------------------------------------------------------------------------


def merge_predicted(path_diffs):
    """Changed keys and evidence of several unit diffs (the first evidence wins)."""
    changed_keys = []
    evidence = {}
    for diff in path_diffs:
        for key in diff["changed_target_keys"]:
            if key in evidence or key not in diff["target_evidence"]:
                continue
            changed_keys.append(key)
            evidence[key] = diff["target_evidence"][key]
    return changed_keys, evidence


def has_text_evidence(evidence_by_key) -> bool:
    """True if any evidence carries a text before or after the change."""
    for evidence in evidence_by_key.values():
        if (
            evidence.get("after_own_text") is not None
            or evidence.get("before_own_text") is not None
            or evidence.get("after_text") is not None
            or evidence.get("before_text") is not None
        ):
            return True
    return False


def scoped_metrics(
    predicted_keys, predicted_evidence, reference_direct, gold_keys, text_available
):
    """Count fields of metrics.compute_scoped_application_metrics() (canonical_v1)."""
    normalized_gold = {cr.metric_key(key) for key in gold_keys}
    predicted_direct = direct_evidence_by_metric_key(predicted_keys, predicted_evidence)
    predicted_set = set(predicted_direct)
    actual_set = set(reference_direct)
    overlap = normalized_gold & predicted_set
    out = dict.fromkeys(SCOPED_FIELDS, 0)
    out["gold_key_count"] = len(normalized_gold)
    out["predicted_eval_key_count"] = len(predicted_set)
    out["actual_canonical_direct_key_count"] = len(actual_set)
    out["direct_key_overlap_count"] = len(overlap)
    out["direct_key_missing_count"] = len(normalized_gold - predicted_set)
    out["direct_key_extra_count"] = len(predicted_set - normalized_gold)
    out["gold_missing_in_actual_count"] = len(normalized_gold - actual_set)
    out["actual_outside_gold_direct_key_count"] = len(actual_set - normalized_gold)
    buckets = dict.fromkeys(EDIT_BUCKETS, 0)
    for key in sorted(overlap & actual_set):
        predicted = predicted_direct.get(key)
        actual = reference_direct.get(key)
        if predicted is None or actual is None:
            continue
        out["change_kind_compared_count"] += 1
        if predicted.get("change_kind") != actual.get("change_kind"):
            continue
        out["change_kind_match_count"] += 1
        out[f"{predicted['change_kind']}_match_count"] += 1
        if not text_available:
            continue
        if actual.get("change_kind") not in (cr.ADDED, cr.MODIFIED_DIRECTLY):
            continue
        out["own_text_eligible_count"] += 1
        predicted_text = (
            predicted.get("after_own_text") if "after_own_text" in predicted else None
        )
        actual_text = actual.get("after_own_text")
        if missing_text(predicted_text) or missing_text(actual_text):
            if normalize_text(predicted_text or "") != normalize_text(
                actual_text or ""
            ):
                out["own_text_empty_mismatch_count"] += 1
            continue
        predicted_normalized = normalize_text(predicted_text)
        actual_normalized = normalize_text(actual_text)
        out["own_text_compared_count"] += 1
        if predicted_normalized == actual_normalized:
            out["own_text_exact_match_count"] += 1
        if normalize_own_text_for_exact_match(
            key, predicted_normalized
        ) == normalize_own_text_for_exact_match(key, actual_normalized):
            out["own_text_normalized_exact_match_count"] += 1
        distance = token_edit_distance(predicted_normalized, actual_normalized)
        buckets[edit_bucket(distance)] += 1
        f1 = token_f1(predicted_normalized, actual_normalized)
        if f1 is not None and f1 < 0.95:
            out["own_text_low_similarity_count"] += 1
    out["change_kind_mismatch_count"] = (
        out["change_kind_compared_count"] - out["change_kind_match_count"]
    )
    out["own_text_token_edit_distance_bucket_counts"] = buckets
    return out


# --------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------

UNIT_COLUMNS = (
    "law",
    "window",
    "window_checkpoint_key",
    "document_id",
    "unit_id",
    "status",
    "status_reason",
    "outcome_class",
    "reflection_code",
    "abstain_family",
    "first_failure_family",
    "first_failure_code",
    "failure_families_all",
    "failure_codes_all",
    "limit_kind",
    "limit_stage",
    "limit_profile",
    "limit_endpoint",
    "n_limit_failures",
    "n_plan_ops",
    "all_plan_ops_toc_scope",
    "n_op_results",
    "n_ops_applied",
    "n_ops_failed",
    "n_ops_model_written",
    "n_ops_reflector_reviewed",
    "n_reviewed_keys",
    "n_reviewed_keys_not_direct_in_reference",
    "n_predicted_keys",
    "n_missing_keys",
    "n_extra_keys",
    "target_set_exact",
    "kind_match",
    "text_class",
    "token_distance",
    "whitespace_char_distance",
    "raw_char_distance",
    "joint_class",
    "joint_indeterminate_reason",
    "indeterminate_empty_pattern",
    "indeterminate_other_targets_text",
    "shares_reviewed_key_with_other_unit_in_window",
    "shares_batch_with_other_unit",
    "op_recorded_unit_differs",
    "predicted_diff_file",
    "amendment_text_file",
)

NONMATCHING_COLUMNS = (
    "law",
    "window",
    "document_id",
    "unit_id",
    "outcome_class",
    "reflection_flag",
    "reflection_code",
    "nonmatch_class",
    "token_distance",
    "whitespace_char_distance",
    "raw_char_distance",
    "n_reviewed_keys",
    "n_predicted_keys",
    "n_missing_keys",
    "n_extra_keys",
    "shares_reviewed_key_with_other_unit_in_window",
    "n_keys_with_both_final_texts",
    "n_reviewed_keys_with_reference_text",
    "n_reviewed_keys_with_predicted_text",
    "both_texts_retrievable",
    "predicted_text_file",
    "predicted_window_diff_file",
    "reference_snapshot_file",
    "earlier_snapshot_file",
    "amendment_text_file",
    "texts_file",
)

LIMIT_COLUMNS = (
    "law",
    "window",
    "document_id",
    "unit_id",
    "unit_status",
    "level",
    "call_key",
    "op_id",
    "batch_unit_count",
    "limit_kind",
    "limit_stage",
    "limit_profile",
    "limit_endpoint",
    "configured_output_tokens",
    "effective_requested_output_tokens",
    "limit_seconds",
    "consumed_seconds",
)

OP_COLUMNS = (
    "law",
    "window",
    "document_id",
    "unit_id",
    "group_index",
    "position_in_group",
    "op_id",
    "batch_index",
    "batch_op_count",
    "batch_unit_count",
    "result_status",
    "error_code",
    "family",
    "limit_kind",
    "limit_stage",
    "limit_profile",
    "limit_endpoint",
    "recorded_unit_id",
    "model_written",
    "n_attempts",
    "n_reflect_reviews",
    "final_reflect_passed",
)

WINDOW_COLUMNS = (
    "law",
    "window",
    "window_checkpoint_key",
    "unit_count",
    "joint_counts_equal_stored",
    *(f"{side}_{field}" for field in JOINT_FIELDS for side in ("recomputed", "stored")),
)


class Recount:
    """Rows and findings collected over all windows (the result of build)."""

    def __init__(self):
        self.units = []
        self.op_rows = []
        self.limit_rows = []
        self.window_rows = []
        self.nonmatching = []
        self.problems = []
        self.replay_mismatches = []
        self.scoped_mismatches = []
        self.joint_mismatches = []
        # Calls recorded in the window traces.
        self.trace_call_counts = Counter()
        self.source_identity = Counter()
        self.expected_key_checks = Counter()
        self.app_expected_nonempty = 0
        self.released_nonempty = 0


class Window:
    """One window of a statute while its units are processed (see open_window)."""

    def __init__(self, law: str, score_window: dict):
        self.law = law
        self.record = score_window["window"]
        self.from_date = self.record["from_date"]
        self.to_date = self.record["to_date"]
        self.key = f"{self.from_date}__{self.to_date}"
        self.wkey = (law, self.from_date, self.to_date)
        self.checkpoint = None
        self.rel = None
        self.traces = self.app_traces = None
        self.planned_events = None
        self.results_by_unit = None  # operation results by planning unit
        self.batch_units = None  # planning units by (group index, batch index)
        self.reference_direct = self.reference_by_metric = None
        self.earlier_index = self.later_index = None
        self.earlier_path = self.later_path = None
        self.holders = None  # units by reviewed metric key
        self.diff_rel = self.diff_path = None
        self.predicted = None  # window predicted diff, read on first use
        self.path_diffs = []
        self.evaluable_diffs = []
        self.evaluable_gold = []
        self.all_gold = []
        self.joint_rows = []


def build(ctx: Context) -> Recount:
    """Process every window of every statute: rows, replays and checks."""
    out = Recount()
    for law in keys.LAWS:
        app_report, score_report, stored_window = read_law_reports(ctx, law)
        if len(app_report["windows"]) != len(score_report["windows"]):
            out.problems.append(
                f"{law}: window count differs between APP and SCORE reports"
            )
        for app_window, score_window in zip(
            app_report["windows"], score_report["windows"], strict=False
        ):
            window = open_window(ctx, law, app_window, score_window, out)
            if window is None:
                continue
            for trace, app_trace in zip(window.traces, window.app_traces, strict=False):
                process_unit(ctx, window, trace, app_trace, out)
            out.window_rows.append(
                check_window(window, stored_window.get(window.wkey), out)
            )
    return out


def read_law_reports(ctx: Context, law: str):
    """Application report, score report and stored window metrics of a statute."""
    app_report_path = os.path.join(
        ctx.application_dir, f"{law}/application_provenance_report.json"
    )
    verify_application_report(ctx, law, app_report_path)
    app_report = files.read_json(app_report_path)
    score_report_rel = f"enriched/{law}/application_provenance_report.json"
    by_window_rel = f"metrics/{law}/application_metrics_by_window.json"
    for name in (score_report_rel, by_window_rel):
        verify_score_file(ctx, name)
    score_report = files.read_json(os.path.join(ctx.score_dir, score_report_rel))
    by_window = files.read_json(os.path.join(ctx.score_dir, by_window_rel))
    stored_window = {(w["law"], w["from_date"], w["to_date"]): w for w in by_window}
    return app_report, score_report, stored_window


def open_window(ctx: Context, law: str, app_window, score_window, out: Recount):
    """Read the trace and rebuild the reference diff of a window.

    Returns None for a window that has no folder in the run.
    """
    window = Window(law, score_window)
    app_record = app_window["window"]
    if (
        app_record["law"],
        app_record["from_date"],
        app_record["to_date"],
    ) != window.wkey:
        out.problems.append(
            f"{law} {window.key}: APP and SCORE reports list different windows "
            "at the same position"
        )
    window.checkpoint = ctx.checkpoint_by_window.get(window.wkey)
    if window.checkpoint is None:
        out.problems.append(f"{law} {window.key}: window not in run_contract.json")
        return None

    window.rel = f"{law}/windows/{window.checkpoint}"
    trace_rel = f"{window.rel}/application_provenance_trace.jsonl"
    verify_seal_file(ctx, trace_rel)
    window.planned_events, group_events = read_window_trace(
        os.path.join(ctx.application_dir, trace_rel)
    )
    window.traces = score_window["path_traces"]
    window.app_traces = app_window["path_traces"]
    if len(window.traces) != len(window.app_traces):
        out.problems.append(
            f"{law} {window.key}: unit count differs between APP and SCORE reports"
        )
    owners = operation_owners(window, out)
    read_operation_results(window, group_events, owners, out)

    # Reference diff of the window, rebuilt from the released snapshots.
    earlier_doc, window.earlier_index, window.earlier_path = canonical_tree(
        ctx, law, window.from_date
    )
    later_doc, window.later_index, window.later_path = canonical_tree(
        ctx, law, window.to_date
    )
    reference_diff = cr.build_reference_diff(earlier_doc, later_doc)
    window.reference_direct = direct_evidence_by_metric_key(
        list(reference_diff), reference_diff
    )
    window.reference_by_metric = {}
    for key, evidence in reference_diff.items():
        window.reference_by_metric.setdefault(cr.metric_key(key), evidence)

    # Reviewed keys per unit and key sharing inside the window.
    window.holders = defaultdict(set)
    for trace in window.traces:
        unit = (trace["document_id"], trace["unit_id"])
        for key in trace["expected_target_keys"]:
            window.holders[cr.metric_key(key)].add(unit)

    diff_name = f"{safe_name(window.key)}.prepared_diff.json"
    window.diff_rel = f"{window.rel}/predicted_diffs/{diff_name}"
    window.diff_path = os.path.join(ctx.application_dir, window.diff_rel)
    return window


def operation_owners(window: Window, out: Recount) -> dict:
    """Unit whose plan holds each operation id, by (document, operation id).

    The rule of source_key_by_op_id; an operation id planned by two units is a problem.
    """
    owners = {}
    for trace in window.traces:
        unit = (trace["document_id"], trace["unit_id"])
        for op in trace["plan_ops"]:
            owner_key = (trace["document_id"], op["op_id"])
            if owner_key in owners and owners[owner_key] != unit:
                out.problems.append(
                    f"{window.law} {window.key}: operation id {op['op_id']} "
                    "planned by two units"
                )
            owners[owner_key] = unit
    return owners


def read_operation_results(window: Window, group_events, owners, out: Recount) -> None:
    """Operation results of a window by planning unit; calls recorded in the trace."""
    window.results_by_unit = defaultdict(list)
    window.batch_units = defaultdict(set)
    calls = out.trace_call_counts
    window_ops = []
    seen_attempt_sets = set()
    for event in group_events:
        group_key = event.get("group_key") or []
        group_doc = group_key[1] if len(group_key) > 1 else None
        group_index = event["group_index"]
        for position, materialization in enumerate(event["materializations"]):
            op_id = materialization["op_id"]
            owner = owners.get((group_doc, op_id)) or owners.get(
                (group_doc, op_id.split("::")[0])
            )
            debug = materialization.get("debug") or {}
            batch = debug.get("batch") or {}
            batch_index = batch.get("batch_index")
            recorded = materialization.get("source_identity") or {}
            attempts = debug.get("attempts")
            final_review = debug.get("reflect_review")
            record = {
                "group_index": group_index,
                "position": position,
                "op_id": op_id,
                "result_status": materialization["result_status"],
                "errors": materialization.get("errors") or [],
                "batch_index": batch_index,
                "batch_op_ids": list(batch.get("op_ids") or []),
                "owner": owner,
                "recorded_unit": (recorded.get("document_id"), recorded.get("unit_id")),
                "model_written": attempts is not None,
                "n_attempts": len(attempts) if attempts is not None else 0,
                "n_reflect_reviews": sum(
                    1 for a in (attempts or []) if a.get("reflect_review") is not None
                ),
                "final_reflect_passed": (
                    int(bool(final_review.get("passed")))
                    if isinstance(final_review, dict)
                    else ""
                ),
            }
            window_ops.append(record)
            if owner is None:
                out.problems.append(
                    f"{window.law} {window.key}: operation result {op_id} "
                    "has no planning unit"
                )
                continue
            window.results_by_unit[owner].append(record)
            window.batch_units[(group_index, batch_index)].add(owner)
            if attempts is None:
                continue
            # A batch records the same attempts for each of its operations: count once.
            attempts_json = files.dumps_json(
                attempts, sort_keys=True, ensure_ascii=False
            )
            fingerprint = files.sha256_bytes(attempts_json.encode("utf-8"))
            attempt_key = (group_index, batch_index, fingerprint)
            if attempt_key not in seen_attempt_sets:
                seen_attempt_sets.add(attempt_key)
                calls["rewrite_attempts_with_response"] += record["n_attempts"]
                calls["reflect_reviews_with_response"] += record["n_reflect_reviews"]
                calls["model_written_batches_with_recorded_attempts"] += 1
    exception_batches = {
        (r["group_index"], r["batch_index"])
        for r in window_ops
        if r["result_status"] == "exception_rolled_back"
    }
    planned = window.planned_events.values()
    calls["batches_ended_by_limit_exception"] += len(exception_batches)
    calls["plan_calls_with_plan"] += sum(
        1 for e in planned if e.get("status") == "planned"
    )
    calls["plan_calls_failed"] += sum(
        1 for e in planned if e.get("status") != "planned"
    )
    calls["windows"] += 1
    calls["units"] += len(window.traces)


def window_predicted(ctx: Context, window: Window) -> dict:
    """Predicted evidence of the whole window by metric key (read on first use)."""
    if window.predicted is None:
        verify_seal_file(ctx, window.diff_rel)
        raw_window = files.read_json(window.diff_path)
        window.predicted = {}
        for key in raw_window["changed_target_keys"]:
            evidence = raw_window["target_evidence"].get(key)
            if evidence is not None:
                window.predicted.setdefault(cr.metric_key(key), evidence)
    return window.predicted


# --------------------------------------------------------------------------
# One unit
# --------------------------------------------------------------------------


def planning_call_failed(planned_event: dict | None) -> bool:
    """True if the trace records a planning call of the unit that gave no plan."""
    return planned_event is not None and planned_event.get("status") != "planned"


def reviewed_key_identity(released, stored) -> str:
    """How the reviewed keys of a unit compare with the released evaluation.json."""
    if released is None:
        return "unit_not_in_released_evaluation"
    if released == list(stored):
        return "equal_to_released_evaluation"
    if set(released) == set(stored):
        return "same_set_other_order"
    return "different_from_released_evaluation"


def compare_unit_records(ctx: Context, window: Window, trace, app_trace, out) -> None:
    """Problems where the APP and SCORE records of a unit differ; reviewed keys."""
    law = window.law
    document_id, unit_id = trace["document_id"], trace["unit_id"]
    if (app_trace["document_id"], app_trace["unit_id"]) != (document_id, unit_id):
        out.problems.append(
            f"{law} {window.key}: unit order differs between APP and SCORE reports"
        )
    for field in COMPARED_TRACE_FIELDS:
        if app_trace.get(field) != trace.get(field):
            out.problems.append(
                f"{law} {window.key} {document_id} {unit_id}: field {field} differs "
                "between APP and SCORE reports"
            )
    if app_trace.get("expected_target_keys"):
        out.app_expected_nonempty += 1
    released = ctx.reviewed_keys.get(
        (law, window.from_date, window.to_date, document_id, unit_id)
    )
    if released:
        out.released_nonempty += 1
    identity = reviewed_key_identity(released, trace["expected_target_keys"])
    out.expected_key_checks[identity] += 1


def check_replay(ctx: Context, window: Window, trace, planned_event, op_results, out):
    """Replay the stored status from the operation results; record each difference.

    The replay also reads the planned event's error and the journaled plan's planning
    issues.
    """
    document_id, unit_id = trace["document_id"], trace["unit_id"]
    plan_key = (f"{window.law}-{window.key}", document_id, unit_id)
    replay = replay_unit_status(
        planning_failed=(
            planned_event is None or planned_event.get("status") != "planned"
        ),
        plan_op_count=trace["plan_op_count"],
        op_results=op_results,
        planned_error=(planned_event or {}).get("error"),
        plan_has_error_issue=plan_key in ctx.plan_error_units,
    )
    for field in REPLAYED_FIELDS:
        if replay[field] != trace.get(field):
            out.replay_mismatches.append(
                {
                    "law": window.law,
                    "window": window.key,
                    "document_id": document_id,
                    "unit_id": unit_id,
                    "field": field,
                    "stored": trace.get(field) if field != "error" else "(see report)",
                    "replayed": replay[field] if field != "error" else "(differs)",
                }
            )


def unit_failures(planned_event, op_results) -> list[dict]:
    """Failing steps of a unit in execution order: planning call, operation results."""
    failures = []
    if planning_call_failed(planned_event):
        plan_error = planned_event.get("error") or {}
        limit = parse_limit(plan_error.get("message"))
        failures.append(
            {
                "family": limit_family(limit) if limit else "no_plan",
                "code": "planning:" + (plan_error.get("type") or "failed"),
                "limit": limit,
            }
        )
    for record in op_results:
        family = op_result_family(record["result_status"], record["errors"])
        if family is None:
            continue
        failures.append(
            {
                "family": family,
                "code": first_error(record).get("code") or "",
                "limit": record_limit(record),
            }
        )
    return failures


def limit_columns(limit: dict | None) -> dict:
    """The four limit columns of a row; empty without a limit."""
    if limit is None:
        return dict.fromkeys(LIMIT_KEYS, "")
    return {
        "limit_kind": limit["kind"],
        "limit_stage": limit["stage"],
        "limit_profile": limit["profile"],
        "limit_endpoint": limit["endpoint"],
    }


def limit_row(window, trace, level, call_key, op_id, batch_unit_count, limit):
    """Row of <prefix>_limit_failures.csv."""
    return {
        "law": window.law,
        "window": window.key,
        "document_id": trace["document_id"],
        "unit_id": trace["unit_id"],
        "unit_status": trace["status"],
        "level": level,
        "call_key": call_key,
        "op_id": op_id,
        "batch_unit_count": batch_unit_count,
        **limit_columns(limit),
        "configured_output_tokens": limit.get("configured_output_tokens", ""),
        "effective_requested_output_tokens": limit.get(
            "effective_requested_output_tokens", ""
        ),
        "limit_seconds": limit.get("limit_seconds", ""),
        "consumed_seconds": limit.get("consumed_seconds", ""),
    }


def unit_limit_rows(window: Window, trace, planned_event, op_results):
    """Limit failures of one unit: the planning call, then the operation results."""
    rows = []
    if planning_call_failed(planned_event):
        limit = parse_limit((planned_event.get("error") or {}).get("message"))
        if limit is not None:
            call_key = (
                f"{window.law}|{window.key}|plan|{trace['document_id']}|"
                f"{trace['unit_id']}"
            )
            rows.append(
                limit_row(window, trace, "planning call", call_key, "", 1, limit)
            )
    for record in op_results:
        limit = record_limit(record)
        if limit is None:
            continue
        group_index, batch_index = record["group_index"], record["batch_index"]
        call_key = f"{window.law}|{window.key}|group-{group_index}|batch-{batch_index}"
        batch_unit_count = len(window.batch_units[(group_index, batch_index)])
        rows.append(
            limit_row(
                window,
                trace,
                "operation result",
                call_key,
                record["op_id"],
                batch_unit_count,
                limit,
            )
        )
    return rows


def reflect_warning_codes(op_results) -> set[str]:
    """Reflection warning codes of the unit's operations that were committed."""
    return {
        error["code"]
        for record in op_results
        if record["result_status"] == "applied_with_reflect_warnings"
        for error in record["errors"]
        if error.get("code") in REFLECT_CODES
    }


def reflection_code(warning_codes: set[str]) -> str:
    """The stronger of the reflection warning codes, or ""."""
    if REFLECT_PROBABLY_WRONG in warning_codes:
        return REFLECT_PROBABLY_WRONG
    if REFLECT_WARNING in warning_codes:
        return REFLECT_WARNING
    return ""


def abstain_family(status: str, status_reason: str, failures: list[dict]) -> str:
    """Taxonomy of the paper for a unit that was not applied."""
    if status == "exception_rolled_back":
        # The operation result that set the final status is the last failing one.
        deciding = [f for f in failures if f["family"] != "no_plan"]
        return deciding[-1]["family"] if deciding else "other"
    if status == "needs_review":
        return (
            "dependency_planner" if status_reason == DEPENDENCY_CODE else "validation"
        )
    if status == "planning_failed":
        return "no_plan"
    if status == "skipped_no_diff_error":
        return "no_change"
    return "other"


def first_failure(status: str, failures: list[dict]) -> tuple[str, str]:
    """Family and code of the first failing step of a unit."""
    if failures:
        return failures[0]["family"], failures[0]["code"]
    if status == "skipped_no_diff_error":
        return "no_change", "planned_ops_without_materialized_diff"
    return "", ""


def read_unit_diff(ctx: Context, window: Window, trace, out: Recount):
    """Path and content (None if absent) of the unit's stored predicted diff."""
    document_id, unit_id = trace["document_id"], trace["unit_id"]
    path_rel = (
        f"{window.rel}/predicted_path_diffs/{safe_name(window.key)}/"
        f"{unit_file_stem(document_id, unit_id)}.prepared_diff.json"
    )
    path_file = os.path.join(ctx.application_dir, path_rel)
    stored_rel = trace.get("predicted_diff_path") or ""
    if stored_rel:
        stored_path = os.path.join(ctx.application_dir, window.law, stored_rel)
        if os.path.normpath(stored_path) != os.path.normpath(path_file):
            out.problems.append(
                f"{window.law} {window.key} {document_id} {unit_id}: stored "
                f"predicted_diff_path points elsewhere: {stored_rel}"
            )
    if not os.path.exists(path_file):
        return path_file, None
    verify_seal_file(ctx, path_rel)
    path_diff = files.read_json(path_file)
    window.path_diffs.append(path_diff)
    if trace["status"] in EVALUABLE_STATUSES:
        window.evaluable_diffs.append(path_diff)
    return path_file, path_diff


def source_identity(source_path: str, tree_path: str) -> str:
    """How the amendment text stored by the run compares with the released one."""
    if not (os.path.exists(source_path) and os.path.exists(tree_path)):
        return "file_missing"
    run_text = Path(source_path).read_text(encoding="utf-8")
    released_text = Path(tree_path).read_text(encoding="utf-8")
    if run_text == released_text:
        return "identical"
    if run_text == released_text + "\n":
        return "identical_plus_final_newline"
    return "different"


def process_unit(ctx: Context, window: Window, trace, app_trace, out: Recount) -> None:
    """All rows of one unit: per-unit table, operation results, limits, texts."""
    law = window.law
    document_id, unit_id = trace["document_id"], trace["unit_id"]
    unit = (document_id, unit_id)
    compare_unit_records(ctx, window, trace, app_trace, out)

    status = trace["status"]
    status_reason = trace["status_reason"] or ""
    planned_event = window.planned_events.get(unit)
    op_results = window.results_by_unit.get(unit, [])
    check_replay(ctx, window, trace, planned_event, op_results, out)

    failures = unit_failures(planned_event, op_results)
    limit_failures = [f for f in failures if f["limit"] is not None]
    first_limit = limit_failures[0]["limit"] if limit_failures else None
    out.limit_rows.extend(unit_limit_rows(window, trace, planned_event, op_results))

    warning_codes = reflect_warning_codes(op_results)
    plan_ops = trace["plan_ops"]
    all_toc = int(bool(plan_ops) and all(is_toc_plan_op(op) for op in plan_ops))
    if status == "applied":
        flagged = status_reason in REFLECT_CODES
        if flagged != bool(warning_codes):
            out.problems.append(
                f"{law} {window.key} {document_id} {unit_id}: reflection flag differs "
                "between reason code and operation results"
            )
        outcome_class = "flagged" if flagged else "accepted"
        family = ""
    else:
        outcome_class = "abstained"
        family = abstain_family(status, status_reason, failures)
    first_family, first_code = first_failure(status, failures)

    # Predicted keys of the unit.
    path_file, path_diff = read_unit_diff(ctx, window, trace, out)
    if path_diff is None:
        predicted_direct = {}
    else:
        predicted_direct = direct_evidence_by_metric_key(
            path_diff["changed_target_keys"], path_diff["target_evidence"]
        )
    reviewed = {cr.metric_key(key) for key in trace["expected_target_keys"]}
    window.all_gold.extend(trace["expected_target_keys"])
    if status in EVALUABLE_STATUSES:
        window.evaluable_gold.extend(trace["expected_target_keys"])
    shares_key = int(any(len(window.holders[key]) > 1 for key in reviewed))
    shares_batch = ""
    if op_results:
        shares_batch = int(
            any(
                len(window.batch_units[(r["group_index"], r["batch_index"])]) > 1
                for r in op_results
            )
        )
    recorded_differs = int(any(r["recorded_unit"] != unit for r in op_results))

    joint = empty_joint()
    if status == "applied":
        joint = joint_outcome(
            path_diff,
            trace["path_local_diff"],
            trace["expected_target_keys"],
            window.reference_direct,
        )
        window.joint_rows.append(joint)

    source_rel = (
        f"{window.rel}/sources/{safe_name(window.key)}/"
        f"{unit_file_stem(document_id, unit_id, '_')}.md"
    )
    tree_path = os.path.join(
        ctx.data_dir,
        "amendment_trees",
        law,
        f"{unit_file_stem(document_id, unit_id)}.md",
    )
    identity = source_identity(os.path.join(ctx.application_dir, source_rel), tree_path)
    out.source_identity[identity] += 1

    target_set = joint["target_set"]
    unit_row = {
        "law": law,
        "window": window.key,
        "window_checkpoint_key": window.checkpoint,
        "document_id": document_id,
        "unit_id": unit_id,
        "status": status,
        "status_reason": status_reason,
        "outcome_class": outcome_class,
        "reflection_code": reflection_code(warning_codes)
        if status == "applied"
        else "",
        "abstain_family": family,
        "first_failure_family": first_family,
        "first_failure_code": first_code,
        "failure_families_all": ";".join(sorted({f["family"] for f in failures})),
        "failure_codes_all": ";".join(
            sorted({f["code"] for f in failures if f["code"]})
        ),
        **limit_columns(first_limit),
        "n_limit_failures": len(limit_failures),
        "n_plan_ops": trace["plan_op_count"],
        "all_plan_ops_toc_scope": all_toc,
        "n_op_results": len(op_results),
        "n_ops_applied": sum(
            1 for r in op_results if r["result_status"] in SUCCESSFUL_OP_STATUSES
        ),
        "n_ops_failed": sum(
            1
            for r in op_results
            if op_result_family(r["result_status"], r["errors"]) is not None
        ),
        "n_ops_model_written": sum(1 for r in op_results if r["model_written"]),
        "n_ops_reflector_reviewed": sum(
            1 for r in op_results if r["final_reflect_passed"] != ""
        ),
        "n_reviewed_keys": len(reviewed),
        "n_reviewed_keys_not_direct_in_reference": len(
            reviewed - set(window.reference_direct)
        ),
        "n_predicted_keys": len(predicted_direct),
        "n_missing_keys": len(reviewed - set(predicted_direct)),
        "n_extra_keys": len(set(predicted_direct) - reviewed),
        "target_set_exact": {"exact": 1, "nonexact": 0}.get(
            target_set, "indeterminate" if target_set else ""
        ),
        "kind_match": joint["kind_match"],
        "text_class": joint["text_class"],
        "token_distance": joint["token_distance"],
        "whitespace_char_distance": joint["whitespace_char_distance"],
        "raw_char_distance": joint["raw_char_distance"],
        "joint_class": joint["joint_class"],
        "joint_indeterminate_reason": joint["indeterminate_reason"],
        "indeterminate_empty_pattern": joint["indeterminate_empty_pattern"],
        "indeterminate_other_targets_text": joint["indeterminate_other_targets_text"],
        "shares_reviewed_key_with_other_unit_in_window": shares_key,
        "shares_batch_with_other_unit": shares_batch,
        "op_recorded_unit_differs": recorded_differs,
        "predicted_diff_file": path_file if path_diff is not None else "",
        "amendment_text_file": tree_path if os.path.exists(tree_path) else "",
    }
    out.units.append(unit_row)
    out.op_rows.extend(operation_rows(ctx, window, trace, op_results))

    # Side-by-side texts for applied units that do not match on all three criteria.
    if status == "applied" and joint["joint_class"] != "match_all_three":
        out.nonmatching.append(
            build_nonmatching(
                ctx,
                window,
                unit_row,
                joint,
                path_diff,
                path_file,
                predicted_direct,
                reviewed,
                tree_path,
            )
        )


def operation_rows(ctx: Context, window: Window, trace, op_results) -> list[dict]:
    """Rows of <prefix>_op_results.csv for the operation results of one unit."""
    rows = []
    for record in op_results:
        family = op_result_family(record["result_status"], record["errors"])
        batch = (record["group_index"], record["batch_index"])
        rows.append(
            {
                "law": window.law,
                "window": window.key,
                "document_id": trace["document_id"],
                "unit_id": trace["unit_id"],
                "group_index": record["group_index"],
                "position_in_group": record["position"],
                "op_id": record["op_id"],
                "batch_index": (
                    record["batch_index"] if record["batch_index"] is not None else ""
                ),
                "batch_op_count": len(record["batch_op_ids"]),
                "batch_unit_count": len(window.batch_units[batch]),
                "result_status": record["result_status"],
                "error_code": first_error(record).get("code") or "",
                "family": family or "",
                **limit_columns(record_limit(record)),
                "recorded_unit_id": record["recorded_unit"][1] or "",
                "model_written": int(record["model_written"]),
                "n_attempts": record["n_attempts"],
                "n_reflect_reviews": record["n_reflect_reviews"],
                "final_reflect_passed": record["final_reflect_passed"],
            }
        )
    return rows


def node_state(index: dict, key: str) -> dict | None:
    """Own text and title of a node of a snapshot, or None if it is absent."""
    node = index.get(key)
    if node is None:
        return None
    return {"own_text": node.direct_text(), "title": node.title}


def nonmatching_key_row(window: Window, key: str, reviewed, predicted_direct) -> dict:
    """Earlier, reference and predicted state of one node of a non-matching unit."""
    earlier = node_state(window.earlier_index, key)
    later = node_state(window.later_index, key)
    reference_evidence = window.reference_by_metric.get(key)
    if reference_evidence is not None:
        reference_kind = reference_evidence["change_kind"]
    elif later is not None:
        reference_kind = "unchanged"
    else:
        reference_kind = "absent"

    window_evidence = window.predicted.get(key)
    if window_evidence is not None:
        predicted_kind = window_evidence.get("change_kind")
        predicted_text = window_evidence.get("after_own_text")
        predicted_title = window_evidence.get("after_title")
        predicted_source = "window predicted diff"
    elif earlier is not None:
        predicted_kind = "unchanged"
        predicted_text = earlier["own_text"]
        predicted_title = earlier["title"]
        predicted_source = "earlier snapshot (node not changed by the pipeline)"
    else:
        predicted_kind = "absent"
        predicted_text = None
        predicted_title = None
        predicted_source = (
            "node neither in the earlier snapshot nor created by the pipeline"
        )
    unit_evidence = predicted_direct.get(key) or {}
    return {
        "key": key,
        "in_reviewed_target_set": key in reviewed,
        "in_predicted_target_set_of_unit": key in predicted_direct,
        "earlier_snapshot_own_text": earlier["own_text"]
        if earlier is not None
        else None,
        "earlier_snapshot_title": earlier["title"] if earlier is not None else None,
        "reference_change_kind": reference_kind,
        "reference_own_text": later["own_text"] if later is not None else None,
        "reference_title": later["title"] if later is not None else None,
        "predicted_change_kind_final_tree": predicted_kind,
        "predicted_own_text_final_tree": predicted_text,
        "predicted_title_final_tree": predicted_title,
        "predicted_text_source": predicted_source,
        "unit_artifact_change_kind": unit_evidence.get("change_kind"),
        "unit_artifact_after_own_text": unit_evidence.get("after_own_text"),
        "unit_artifact_before_own_text": unit_evidence.get("before_own_text"),
    }


def build_nonmatching(
    ctx: Context,
    window: Window,
    unit_row: dict,
    joint: dict,
    path_diff,
    path_file: str,
    predicted_direct: dict,
    reviewed: set[str],
    tree_path: str,
) -> dict:
    """Row of <prefix>_nonmatching_units.csv; writes the per-unit text file."""
    window_predicted(ctx, window)
    key_rows = [
        nonmatching_key_row(window, key, reviewed, predicted_direct)
        for key in sorted(reviewed | set(predicted_direct))
    ]
    both = reviewed_with_reference = reviewed_with_predicted = 0
    for row in key_rows:
        has_reference = not missing_text(row["reference_own_text"])
        has_predicted = not missing_text(row["predicted_own_text_final_tree"])
        if has_reference and has_predicted:
            both += 1
        if row["in_reviewed_target_set"] and has_reference:
            reviewed_with_reference += 1
        if row["in_reviewed_target_set"] and has_predicted:
            reviewed_with_predicted += 1

    law, document_id, unit_id = window.law, unit_row["document_id"], unit_row["unit_id"]
    amendment_text = None
    if os.path.exists(tree_path):
        amendment_text = Path(tree_path).read_text(encoding="utf-8")
    texts_dir = os.path.join(
        ctx.out_dir, "nonmatching_texts", law, safe_name(window.key)
    )
    os.makedirs(texts_dir, exist_ok=True)
    texts_file = os.path.join(texts_dir, f"{unit_file_stem(document_id, unit_id)}.json")
    predicted_file = path_file if path_diff is not None else None
    amendment_file = tree_path if amendment_text is not None else None
    payload = {
        "law": law,
        "window": window.key,
        "document_id": document_id,
        "unit_id": unit_id,
        "status": unit_row["status"],
        "outcome_class": unit_row["outcome_class"],
        "reflection_code": unit_row["reflection_code"],
        "nonmatch_class": joint["joint_class"],
        "token_distance": joint["token_distance"],
        "whitespace_char_distance": joint["whitespace_char_distance"],
        "amendment_unit_text": amendment_text,
        "amendment_text_file": amendment_file,
        "predicted_path_diff_file": predicted_file,
        "predicted_window_diff_file": window.diff_path,
        "earlier_snapshot_file": window.earlier_path,
        "reference_snapshot_file": window.later_path,
        "keys": key_rows,
        "note": TEXTS_NOTE,
    }
    files.write_json(
        texts_file, payload, indent=1, ensure_ascii=False, final_newline=True
    )
    retrievable = int(
        path_diff is not None
        and os.path.exists(window.later_path)
        and os.path.exists(window.diff_path)
    )
    return {
        "law": law,
        "window": window.key,
        "document_id": document_id,
        "unit_id": unit_id,
        "outcome_class": unit_row["outcome_class"],
        "reflection_flag": int(unit_row["outcome_class"] == "flagged"),
        "reflection_code": unit_row["reflection_code"],
        "nonmatch_class": joint["joint_class"],
        "token_distance": joint["token_distance"],
        "whitespace_char_distance": joint["whitespace_char_distance"],
        "raw_char_distance": joint["raw_char_distance"],
        "n_reviewed_keys": unit_row["n_reviewed_keys"],
        "n_predicted_keys": unit_row["n_predicted_keys"],
        "n_missing_keys": unit_row["n_missing_keys"],
        "n_extra_keys": unit_row["n_extra_keys"],
        "shares_reviewed_key_with_other_unit_in_window": unit_row[
            "shares_reviewed_key_with_other_unit_in_window"
        ],
        "n_keys_with_both_final_texts": both,
        "n_reviewed_keys_with_reference_text": reviewed_with_reference,
        "n_reviewed_keys_with_predicted_text": reviewed_with_predicted,
        "both_texts_retrievable": retrievable,
        "predicted_text_file": predicted_file or "",
        "predicted_window_diff_file": window.diff_path,
        "reference_snapshot_file": window.later_path,
        "earlier_snapshot_file": window.earlier_path,
        "amendment_text_file": amendment_file or "",
        "texts_file": texts_file,
    }


# --------------------------------------------------------------------------
# Per-window checks against the stored aggregates
# --------------------------------------------------------------------------


def check_window(window: Window, stored, out: Recount) -> dict:
    """Row of <prefix>_window_checks.csv; differences from the stored window metrics."""
    law = window.law
    recomputed_joint = joint_counters(window.joint_rows)
    row = {
        "law": law,
        "window": window.key,
        "window_checkpoint_key": window.checkpoint,
        "unit_count": len(window.traces),
    }
    if stored is None:
        out.problems.append(
            f"{law} {window.key}: window missing in application_metrics_by_window.json"
        )
        joint_ok = False
    else:
        joint_ok = True
        for field in JOINT_FIELDS:
            stored_value = stored["joint_metrics"][field]
            row[f"recomputed_{field}"] = recomputed_joint[field]
            row[f"stored_{field}"] = stored_value
            if stored_value != recomputed_joint[field]:
                joint_ok = False
                out.joint_mismatches.append(
                    {
                        "law": law,
                        "window": window.key,
                        "field": field,
                        "stored": stored_value,
                        "recomputed": recomputed_joint[field],
                    }
                )
        window_gold = check_scoped_metrics(window, stored, out)
        if set(window.all_gold) != set(window_gold):
            out.problems.append(
                f"{law} {window.key}: reviewed keys of the path traces and of the "
                "window source units differ"
            )
    row["joint_counts_equal_stored"] = int(joint_ok)
    return row


def check_scoped_metrics(window: Window, stored, out: Recount) -> list[str]:
    """Recompute the stored count fields of the blocks "metrics" (all units) and
    "evaluable_metrics" (evaluable units); returns the reviewed keys of the window."""
    source_units = window.record["source_units"]
    merged_keys, merged_evidence = merge_predicted(window.path_diffs)
    attribution = len(window.path_diffs) == len(source_units)
    text_available = attribution and has_text_evidence(merged_evidence)
    window_gold = [key for unit in source_units for key in unit["expected_target_keys"]]
    eval_keys, eval_evidence = merge_predicted(window.evaluable_diffs)
    evaluable_count = sum(1 for t in window.traces if t["status"] in EVALUABLE_STATUSES)
    eval_attribution = len(window.evaluable_diffs) == evaluable_count
    eval_text_available = eval_attribution and has_text_evidence(eval_evidence)
    blocks = (
        ("metrics", merged_keys, merged_evidence, window_gold, text_available),
        (
            "evaluable_metrics",
            eval_keys,
            eval_evidence,
            window.evaluable_gold,
            eval_text_available,
        ),
    )
    for block, predicted_keys, evidence, gold, available in blocks:

        def mismatch(field, stored_value, recomputed_value, block=block):
            return {
                "law": window.law,
                "window": window.key,
                "block": block,
                "field": field,
                "stored": stored_value,
                "recomputed": recomputed_value,
            }

        recomputed = scoped_metrics(
            predicted_keys, evidence, window.reference_direct, gold, available
        )
        stored_block = stored[block]
        stored_available = stored_block.get("text_metrics_available")
        if stored_available != available:
            out.scoped_mismatches.append(
                mismatch("text_metrics_available", stored_available, available)
            )
        for field in SCOPED_FIELDS:
            if stored_block.get(field) != recomputed[field]:
                out.scoped_mismatches.append(
                    mismatch(field, stored_block.get(field), recomputed[field])
                )
        stored_buckets = (
            stored_block.get("own_text_token_edit_distance_bucket_counts") or {}
        )
        buckets = recomputed["own_text_token_edit_distance_bucket_counts"]
        for bucket in EDIT_BUCKETS:
            if int(stored_buckets.get(bucket, 0)) != buckets[bucket]:
                out.scoped_mismatches.append(
                    mismatch(
                        f"own_text_token_edit_distance_bucket_counts[{bucket}]",
                        stored_buckets.get(bucket, 0),
                        buckets[bucket],
                    )
                )
    return window_gold


# --------------------------------------------------------------------------
# Self-check against the stored aggregates
# --------------------------------------------------------------------------

NOT_STORED = "not stored"


def stored_at(obj, *dotted_paths):
    """Value at the first dotted path that exists in obj; NOT_STORED if none does."""
    for dotted in dotted_paths:
        value = obj
        for part in dotted.split("."):
            if not (isinstance(value, dict) and part in value):
                break
            value = value[part]
        else:
            return value
    return NOT_STORED


def sorted_counts(value):
    """A stored dictionary of counts with sorted keys; any other value as it is."""
    return dict(sorted(value.items())) if isinstance(value, dict) else value


def check_row(name: str, stored, recomputed, source: str) -> dict:
    """One comparison; "equal" is None (null) for a count that is not stored."""
    equal = None if stored == NOT_STORED else stored == recomputed
    return {
        "check": name,
        "stored": stored,
        "recomputed": recomputed,
        "equal": equal,
        "stored_in": source,
    }


def self_check(ctx: Context, result: Recount) -> list[dict]:
    """Compare recomputed counts with the stored aggregates.

    A count that is not stored is reported with "equal": null and does not count as a
    failure.
    """
    return (
        status_checks(ctx, result)
        + joint_checks(ctx, result)
        + consistency_checks(ctx, result)
    )


def status_checks(ctx: Context, result: Recount) -> list[dict]:
    """Unit, window and status counts against score_summary.json."""
    summary, source = ctx.score_summary, ctx.score_summary_path
    units = result.units
    status_counts = dict(sorted(Counter(u["status"] for u in units).items()))
    checks = [
        check_row(
            "unit count",
            stored_at(summary, "unit_count"),
            len(units),
            f"{source} -> unit_count",
        ),
        check_row(
            "window count",
            stored_at(summary, "window_count"),
            len(result.window_rows),
            f"{source} -> window_count",
        ),
        check_row(
            "status counts, all statutes",
            sorted_counts(stored_at(summary, "application_status_counts")),
            status_counts,
            f"{source} -> application_status_counts",
        ),
    ]
    return checks


def joint_checks(ctx: Context, result: Recount) -> list[dict]:
    """The 21 joint counters, summed over all windows and per statute."""
    summary, source = ctx.score_summary, ctx.score_summary_path
    totals = dict.fromkeys(JOINT_FIELDS, 0)
    per_law = {law: dict.fromkeys(JOINT_FIELDS, 0) for law in keys.LAWS}
    for row in result.window_rows:
        for field in JOINT_FIELDS:
            value = row.get(f"recomputed_{field}", 0)
            totals[field] += value
            per_law[row["law"]][field] += value
    checks = []
    for field in JOINT_FIELDS:
        per_law_stored = [
            stored_at(summary, f"laws.{law}.joint_{field}") for law in keys.LAWS
        ]
        stored = NOT_STORED
        if all(v != NOT_STORED for v in per_law_stored):
            stored = sum(per_law_stored)
        checks.append(
            check_row(
                f"joint_{field}, all statutes",
                stored,
                totals[field],
                f"{source} -> sum of laws.<law>.joint_{field}",
            )
        )
    for law in keys.LAWS:
        for field in JOINT_FIELDS:
            stored = stored_at(summary, f"laws.{law}.joint_{field}")
            checks.append(
                check_row(
                    f"joint_{field}, {law}",
                    stored,
                    per_law[law][field],
                    f"{source} -> laws.{law}.joint_{field}",
                )
            )
    return checks


def consistency_checks(ctx: Context, result: Recount) -> list[dict]:
    """Checks of the recount itself: windows, replays, records, inputs, hashes."""
    units = result.units
    app_reports = os.path.join(
        ctx.application_dir, "<law>/application_provenance_report.json"
    )
    window_metrics = os.path.join(
        ctx.score_dir, "metrics/<law>/application_metrics_by_window.json"
    )
    evaluation = os.path.join(ctx.data_dir, "evaluation.json")
    manifest = os.path.join(ctx.data_dir, "manifest.json")
    windows_equal = sum(r["joint_counts_equal_stored"] for r in result.window_rows)
    replay_units = {
        (m["law"], m["window"], m["document_id"], m["unit_id"])
        for m in result.replay_mismatches
    }
    checks = [
        check_row(
            "windows whose 21 joint counts equal the stored ones",
            len(result.window_rows),
            windows_equal,
            f"{window_metrics} -> [].joint_metrics",
        ),
        check_row(
            "units whose replayed status, reason code, error and operation counts "
            "equal the stored ones",
            len(units),
            len(units) - len(replay_units),
            f"{app_reports} -> windows[].path_traces[]",
        ),
        check_row(
            "stored window metrics that differ from the recomputed ones (20 count "
            "fields and 8 distance buckets, two blocks per window)",
            0,
            len(result.scoped_mismatches),
            f"{window_metrics} -> [].metrics, [].evaluable_metrics",
        ),
    ]
    if ctx.information_condition == "blind":
        checks.append(
            check_row(
                "units with non-empty expected_target_keys in the application reports "
                "(blind run)",
                0,
                result.app_expected_nonempty,
                app_reports,
            )
        )
    else:
        checks.append(
            check_row(
                "units with non-empty expected_target_keys in the application reports "
                f"({ctx.information_condition} run: the released keys are supplied, "
                "so as many as units with non-empty released keys)",
                result.released_nonempty,
                result.app_expected_nonempty,
                f"{app_reports} | {evaluation}",
            )
        )
    checks += [
        check_row(
            "units whose reviewed keys in the scoring report equal the released "
            "evaluation.json",
            len(units),
            result.expected_key_checks.get("equal_to_released_evaluation", 0),
            evaluation,
        ),
        check_row(
            "inconsistencies between records",
            0,
            len(result.problems),
            "(cross-checks inside the script)",
        ),
        check_row(
            "files whose SHA-256 differs from the recorded one",
            0,
            len(ctx.hash_failures),
            f"{ctx.run_seal_path}, {ctx.score_completion_path}, {manifest}",
        ),
    ]
    return checks


def run_selftest() -> int:
    """Check the bit-parallel Levenshtein distance against plain dynamic programming.

    Returns the number of the 6,001 cases (3,000 random string pairs, as characters and
    as tokens, and one long fixed pair) where the two distances differ.
    """
    state = 20261110

    def rand():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return state >> 33

    alphabet = "abcäß §.()1"
    failures = 0
    for _ in range(3000):
        a = "".join(alphabet[rand() % len(alphabet)] for _ in range(rand() % 40))
        b = "".join(alphabet[rand() % len(alphabet)] for _ in range(rand() % 40))
        if levenshtein(a, b) != levenshtein_reference(a, b):
            failures += 1
        ta, tb = edit_tokens(a), edit_tokens(b)
        if levenshtein(ta, tb) != levenshtein_reference(ta, tb):
            failures += 1
    long_a = "Der Verein kann die Mitgliederversammlung einberufen. " * 40
    long_b = long_a.replace("kann", "darf", 3) + " Ende"
    if levenshtein(long_a, long_b) != levenshtein_reference(long_a, long_b):
        failures += 1
    return failures


# --------------------------------------------------------------------------
# Command line and outputs
# --------------------------------------------------------------------------


def parse_args(argv):
    """Command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build the per-unit result table of an application run."
    )
    parser.add_argument("--app-dir", required=True)
    parser.add_argument("--score-dir", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--no-hash-check",
        action="store_true",
        help="skip the SHA-256 comparison of the files read",
    )
    parser.add_argument(
        "--prefix",
        default="run",
        help="prefix of the output files, e.g. rules or qwen_seed0",
    )
    return parser.parse_args(argv)


def remove_old_texts(out_dir: str) -> None:
    """Delete the text files of a previous call, so that the folder holds the current
    set only."""
    texts_root = os.path.join(out_dir, "nonmatching_texts")
    if os.path.isdir(texts_root):
        for folder, _subfolders, names in os.walk(texts_root):
            for name in names:
                if name.endswith(".json"):
                    os.remove(os.path.join(folder, name))


def output_paths(out_dir: str, prefix: str) -> dict[str, str]:
    """Output files by role, in the order in which they are reported."""
    names = {
        "units": "units.csv",
        "nonmatching": "nonmatching_units.csv",
        "ops": "op_results.csv",
        "limits": "limit_failures.csv",
        "windows": "window_checks.csv",
        "check": "self_check.json",
    }
    return {
        role: os.path.join(out_dir, f"{prefix}_{name}") for role, name in names.items()
    }


def write_table(path: str, columns, rows) -> None:
    """CSV with LF line ends; keys of a row outside the columns are ignored."""
    files.write_csv(
        path, rows, columns, lineterminator=files.CSV_LF, extrasaction="ignore"
    )


def check_report(ctx: Context, result: Recount, checks, outputs) -> dict:
    """Content of the self-check report, with the identity of every input."""
    application = os.path.join(ctx.data_dir, "application.json")
    evaluation = os.path.join(ctx.data_dir, "evaluation.json")
    return {
        "script": os.path.abspath(__file__),
        "app_dir": ctx.app_dir,
        "score_dir": ctx.score_dir,
        "data_dir": ctx.data_dir,
        "out_dir": ctx.out_dir,
        "python": sys.version.split()[0],
        "all_checks_passed": all(check["equal"] is not False for check in checks),
        "checks": checks,
        "joint_mismatches": result.joint_mismatches,
        "replay_mismatches": result.replay_mismatches,
        "scoped_metric_mismatches": result.scoped_mismatches,
        "problems": result.problems,
        "hash_checks": dict(sorted(ctx.hash_checks.items())),
        "hash_failures": ctx.hash_failures,
        "source_text_identity": dict(sorted(result.source_identity.items())),
        "reviewed_key_identity": dict(sorted(result.expected_key_checks.items())),
        "trace_call_counts": dict(sorted(result.trace_call_counts.items())),
        "input_sha256": {
            ctx.run_contract_path: files.sha256_file(ctx.run_contract_path),
            ctx.run_seal_path: files.sha256_file(ctx.run_seal_path),
            ctx.score_summary_path: files.sha256_file(ctx.score_summary_path),
            application: files.sha256_file(application),
            evaluation: files.sha256_file(evaluation),
        },
        "run_manifest_sha256": ctx.run_contract.get("manifest_sha256"),
        "outputs": {
            outputs["units"]: len(result.units),
            outputs["nonmatching"]: len(result.nonmatching),
            outputs["ops"]: len(result.op_rows),
            outputs["limits"]: len(result.limit_rows),
            outputs["windows"]: len(result.window_rows),
        },
    }


def main(argv=None):
    """Build all tables of the run; returns the exit status."""
    args = parse_args(argv)
    selftest_failures = run_selftest()
    ctx = load_context(args)
    os.makedirs(ctx.out_dir, exist_ok=True)
    remove_old_texts(ctx.out_dir)
    verify_score_file(ctx, "score_summary.json")
    result = build(ctx)
    checks = self_check(ctx, result)
    checks.append(
        check_row(
            "Levenshtein self-test failures (6,001 random and fixed cases against "
            "plain dynamic programming)",
            0,
            selftest_failures,
            "(self-test inside the script)",
        )
    )

    outputs = output_paths(ctx.out_dir, args.prefix)
    write_table(outputs["units"], UNIT_COLUMNS, result.units)
    write_table(outputs["nonmatching"], NONMATCHING_COLUMNS, result.nonmatching)
    write_table(outputs["ops"], OP_COLUMNS, result.op_rows)
    write_table(outputs["limits"], LIMIT_COLUMNS, result.limit_rows)
    write_table(outputs["windows"], WINDOW_COLUMNS, result.window_rows)
    report = check_report(ctx, result, checks, outputs)
    files.write_json(
        outputs["check"], report, indent=1, ensure_ascii=False, final_newline=True
    )

    print(
        f"units: {len(result.units)}  operation results: {len(result.op_rows)}  "
        f"windows: {len(result.window_rows)}"
    )
    print(
        "applied units without a match on all three criteria: "
        f"{len(result.nonmatching)}"
    )
    failed = [check for check in checks if check["equal"] is False]
    print(f"self-checks: {len(checks) - len(failed)} of {len(checks)} passed")
    for check in failed:
        print(
            f"  FAILED: {check['check']}: stored {check['stored']!r}, "
            f"recomputed {check['recomputed']!r}"
        )
    for path in outputs.values():
        print(f"wrote {path}")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
