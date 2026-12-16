"""Numbers of Sections 5.2 and 5.3, Tables 1 and 3, and Appendix B.

Each function returns a flat dictionary ``{name of the number: value as printed}``.
The names follow the paper: Table 1 (reported runs across all 1,862 units) and Table 3
(failing stages and first failed criteria). The main run of Section 5.2 is
``qwen_seed0``; every other row of Table 1 is compared with it.
"""

from __future__ import annotations

from collections import Counter

from analysis.common import files, stats
from analysis.paper import runs as r

WRONG_FORMAT = "canonical_materialization_invalid_model_output"
OUTCOME_RUNS = (
    "qwen_seed0",
    "qwen_seed1",
    "qwen_seed2",
    "gemma4",
    "no_planner",
    "given_targets_enforced",
)


def percent(share: float) -> str:
    return f"{100 * share:.1f}"


def points(value: float) -> str:
    """Signed percentage points, without a negative zero."""
    text = f"{100 * value:+.1f}"
    return text.replace("-0.0", "0.0").replace("+0.0", "0.0")


def bounds(low: float, high: float) -> str:
    return "[" + ", ".join(points(x).lstrip("+") for x in (low, high)) + "]"


def load() -> dict[str, r.Run]:
    names = (*r.TITLES, *r.SUPPLEMENTAL)
    return {name: r.Run(name) for name in names}


def _rates(run: r.Run) -> dict[str, str]:
    low, high = run.interval(r.matches)
    return {
        "applied": percent(run.share(r.applied)),
        "units applied": str(run.count(r.applied)),
        "matched": percent(run.share(r.matches)),
        "matched, interval": f"[{percent(low)}, {percent(high)}]",
        "units matched": str(run.count(r.matches)),
    }


def systems(all_runs: dict[str, r.Run]) -> dict[str, str]:
    """Table 1: application and exact-match rates, differences to the main run."""
    out: dict[str, str] = {}
    reference = all_runs[r.MAIN]
    for name in r.TITLES:
        run = all_runs[name]
        out |= {f"{name}: {key}": value for key, value in _rates(run).items()}
        if name != r.MAIN:
            value, low, high = r.difference(run, reference, r.matches)
            out[f"{name}: difference to the pipeline"] = (
                f"{points(value)} {bounds(low, high)}"
            )
    return out


def outcomes(all_runs: dict[str, r.Run]) -> dict[str, str]:
    """Table 3: failing stages of unapplied units and first failed criteria."""
    out: dict[str, str] = {}
    for name in OUTCOME_RUNS:
        run = all_runs[name]
        for row, number in sorted(r.first_failure(run).items()):
            out[f"{name}: {row}"] = str(number)
        out[f"{name}: not applied"] = str(len(run) - run.count(r.applied))
        out[f"{name}: applied, no match"] = str(run.count(r.applied_without_match))
        out[f"{name}: text not comparable"] = str(
            run.count(
                lambda row: (
                    r.applied(row)
                    and row["joint_class"]
                    in ("text_indeterminate", "text_not_applicable")
                )
            )
        )
    out["given_targets_enforced: rolled back for outside-target edits"] = str(
        all_runs["given_targets_enforced"].count(
            lambda row: (
                not r.applied(row)
                and "changed_node_outside_given_targets" in row["status_reason"]
            )
        )
    )
    return out


def _target_causes(run_name: str) -> dict[str, str]:
    rows = [
        row
        for row in files.read_csv(r.RESULTS / "wrong_target_set_causes.csv")
        if row["run"] == run_name
    ]
    causes = Counter(row["cause"] for row in rows)
    also_missing = sum(
        row["cause"] == "extra credited" and int(row["missing_keys"]) > 0
        for row in rows
    )
    return {
        f"{run_name}: wrong target set, batch changed outside node": str(
            causes["outside transaction targets"]
        ),
        f"{run_name}: wrong target set, extra peer nodes credited": str(
            causes["extra credited"]
        ),
        f"{run_name}: wrong target set, extra peer nodes also missing own": str(
            also_missing
        ),
        f"{run_name}: wrong target set, missing own target only": str(
            causes["missing reviewed"]
        ),
    }


def main_run(all_runs: dict[str, r.Run]) -> dict[str, str]:
    """Section 5.2 and the paragraph on the main run in Appendix B."""
    run = all_runs[r.MAIN]
    units = len(run)
    used, hit = run.count(r.applied), run.count(r.matches)
    stopped = run.count(r.stopped_at_cap)
    ended = r.first_failure(run)
    rolled = run.count(lambda row: row["status"] == "exception_rolled_back")
    unchanged = run.count(lambda row: row["status"] == "skipped_no_diff_error")
    if ended["other"] != rolled + unchanged:
        raise ValueError("an unapplied unit of the main run has no row in Section 5.2")
    incomp = run.count(
        lambda row: (
            r.applied(row)
            and row["joint_class"] in ("text_indeterminate", "text_not_applicable")
        )
    )
    out = {
        "units applied": str(used),
        "applied": percent(used / units),
        "units not applied": str(units - used),
        "not applied": percent((units - used) / units),
        "stopped at an output cap": str(stopped),
        "applied without the units stopped at a cap": percent(used / (units - stopped)),
        "failed during validation": str(ended["validation"]),
        "withheld by the dependency planner": str(ended["dependency planner"]),
        "plan refused": str(ended["plan refused"]),
        "rolled back": str(rolled),
        "rolled back after a reply in the wrong format": str(
            run.count(
                lambda row: (
                    row["status"] == "exception_rolled_back"
                    and row["status_reason"] == WRONG_FORMAT
                )
            )
        ),
        "no change": str(unchanged),
        "units matched": str(hit),
        "matched, of applied units": percent(hit / used),
        "matched, of all units": percent(hit / units),
        "applied without a match": str(used - hit),
        "non-exact target set": str(ended["target set"]),
        "change kind differs": str(ended["change kind"]),
        "wrong or incomparable text": str(ended["text"]),
        "wrong text": str(ended["text"] - incomp),
        "no own text to compare": str(incomp),
        "applied with a warning": str(run.count(_warned)),
        "applied with a warning, matched": str(
            run.count(lambda row: _warned(row) and r.matches(row))
        ),
    }
    out |= _target_causes(r.MAIN)
    calls = files.read_csv(r.RESULTS / "calls.csv")
    capped = Counter(row["step"] for row in calls if row["ending"] == "token cap")
    done = [int(x["output_tokens"]) for x in calls if x["ending"] == "finished"]
    out["model calls"] = f"{len(calls):,}"
    ended_as = Counter(row["ending"] for row in calls)
    out["model calls that finished"] = f"{ended_as['finished']:,}"
    out["model calls that ended with a server error"] = str(ended_as["server error"])
    out["model calls at a cap"] = str(sum(capped.values()))
    for step in ("planning", "rewriting", "reflection"):
        out[f"model calls at a cap in {step}"] = str(capped[step])
    out["longest finished reply"] = f"{max(done):,}"
    accepted = [int(x["output_tokens"]) for x in calls if x["accepted"] == "1"]
    out["longest accepted reply"] = f"{max(accepted):,}"
    out |= _refusals(r.MAIN)
    out |= _withheld(run)
    return out


def _warned(row: r.Row) -> bool:
    return r.applied(row) and row["outcome_class"] == "flagged"


def _refusals(name: str) -> dict[str, str]:
    reasons = Counter(
        row["reason"]
        for row in files.read_csv(r.RESULTS / "plan_refusals.csv")
        if row["run"] == name
    )
    target = sum(n for reason, n in reasons.items() if reason.endswith("target"))
    return {
        f"{name}: plans refused": str(sum(reasons.values())),
        f"{name}: plans with an unsupported target": str(target),
        f"{name}: plans that cite a line outside the request": str(
            reasons["source line outside the request"]
        ),
        f"{name}: replies not in the plan format": str(
            reasons["reply not in the plan format"]
        ),
    }


def _withheld(run: r.Run) -> dict[str, str]:
    found: dict[tuple[str, ...], set[str]] = {}
    for row in files.read_csv(r.RESULTS / "planner_withheld_operations.csv"):
        if row["run"] == run.name:
            key = (row["law"], row["window"], row["document_id"], row["unit_id"])
            found.setdefault(key, set()).add(row["target_found"])
    mine = [
        key
        for key, row in run.units.items()
        if not r.applied(row) and row["abstain_family"] == "dependency_planner"
    ]
    return {
        f"{run.name}: units withheld by the dependency planner": str(len(mine)),
        f"{run.name}: of these without a node for the target": str(
            sum(found[key] == {"no"} for key in mine)
        ),
    }


def _bootstrap_flag_diff(
    rows_a: dict[tuple[str, str, str, str], dict[str, str]],
    rows_b: dict[tuple[str, str, str, str], dict[str, str]],
    col: str,
) -> tuple[float, float, float]:
    windows = sorted({k[:2] for k in rows_a})
    size = {w: 0 for w in windows}
    diff_w = {w: 0 for w in windows}
    for k in rows_a:
        w = k[:2]
        size[w] += 1
        diff_w[w] += int(rows_b[k][col] == "1") - int(rows_a[k][col] == "1")
    strata = {w: w[0] for w in windows}

    def statistic(sample: list[tuple[str, str]]) -> float:
        return sum(diff_w[w] for w in sample) / sum(size[w] for w in sample)

    low, high = stats.cluster_bootstrap_interval(
        size, statistic, r.REPLICATES, r.SEED + 1, strata
    )
    pt = (
        sum(int(v[col] == "1") for v in rows_a.values())
        - sum(int(v[col] == "1") for v in rows_b.values())
    ) / len(rows_a)
    return pt, -high, -low


def comparisons(all_runs: dict[str, r.Run]) -> dict[str, str]:
    """Single numbers of Section 5.3 and of Appendix B."""
    out: dict[str, str] = {}
    main = all_runs[r.MAIN]
    planner = all_runs["no_planner"]
    value, low, high = r.difference(planner, main, r.applied_without_match)
    out["no_planner: units matched fewer"] = str(
        main.count(r.matches) - planner.count(r.matches)
    )
    out["no_planner: applied without match, more units"] = str(
        planner.count(r.applied_without_match) - main.count(r.applied_without_match)
    )
    out["no_planner: applied without match, difference"] = (
        f"{points(value)} {bounds(low, high)}"
    )
    out |= _withheld(planner)
    seeds = [all_runs[name] for name in ("qwen_seed0", "qwen_seed1", "qwen_seed2")]
    shares = [run.share(r.matches) for run in seeds]
    out["three seeds: exact-match range"] = (
        f"{percent(min(shares))} to {percent(max(shares))}"
    )
    out |= _target_causes("given_targets_enforced")

    # Direct-editing comparison (published prompt and JSON prompt)
    prior = all_runs["prior_prompt"]
    out["prior_prompt: units not applied"] = str(len(prior) - prior.count(r.applied))
    out["prior_prompt: applied without match"] = str(
        prior.count(r.applied_without_match)
    )
    prior_calls = files.read_csv(r.RESULTS / "calls_prior_prompt.csv")
    prior_fin = [x for x in prior_calls if x["ending"] == "finished"]
    prior_over16k = [x for x in prior_fin if int(x["output_tokens"]) > 16384]
    out["prior_prompt: finished replies over 16,384 tokens"] = str(len(prior_over16k))
    out["prior_prompt: longest finished reply"] = (
        f"{max(int(x['output_tokens']) for x in prior_fin):,}"
    )

    json_de = all_runs["direct_editing"]
    out["direct_editing (JSON prompt): units matched"] = str(json_de.count(r.matches))
    out["direct_editing (JSON prompt): matched"] = percent(json_de.share(r.matches))

    # Target-scoping diagnostics (peer-tolerant and own-targets-only)
    diag_by_run: dict[str, dict[tuple[str, str, str, str], dict[str, str]]] = {
        "qwen_seed0": {},
        "prior_prompt": {},
    }
    for row in files.read_csv(r.RESULTS / "target_diagnostics.csv"):
        key = (row["law"], row["window"], row["document_id"], row["unit_id"])
        diag_by_run[row["run"]][key] = row

    q_diag = diag_by_run["qwen_seed0"]
    p_diag = diag_by_run["prior_prompt"]
    for col, label in (
        ("peer_tolerant_matched", "discounting peer-target writes"),
        ("own_targets_matched", "own targets alone"),
    ):
        q_n = sum(v[col] == "1" for v in q_diag.values())
        p_n = sum(v[col] == "1" for v in p_diag.values())
        pt, lo, hi = _bootstrap_flag_diff(q_diag, p_diag, col)
        out[f"qwen_seed0: {label}"] = f"{q_n} ({percent(q_n / len(q_diag))}%)"
        out[f"prior_prompt: {label}"] = f"{p_n} ({percent(p_n / len(p_diag))}%)"
        out[f"qwen_seed0 minus prior_prompt: {label}"] = (
            f"{points(pt)} {bounds(lo, hi)}"
        )
    pure_peer_extra = sum(
        v["applied"] == "1"
        and v["exact_match"] == "0"
        and v["peer_tolerant_matched"] == "1"
        for v in p_diag.values()
    )
    out["prior_prompt: mismatches solely from peer-target writes"] = str(
        pure_peer_extra
    )

    # Final-window outside changes where reference had no direct change
    outside_totals: Counter[str] = Counter()
    omitted_totals: Counter[str] = Counter()
    for row in files.read_csv(r.RESULTS / "window_outside_changes.csv"):
        outside_totals[row["run"]] += int(row["outside_no_reference_direct_change"])
        omitted_totals[row["run"]] += int(row["omitted_descendants_uncredited"])
    out["qwen_seed0: final-window outside nodes without direct reference change"] = str(
        outside_totals["qwen_seed0"]
    )
    out["qwen_seed0: of these, uncredited omitted descendants"] = str(
        omitted_totals["qwen_seed0"]
    )
    out["prior_prompt: final-window outside nodes without direct reference change"] = (
        str(outside_totals["prior_prompt"])
    )

    # Reported GPU application hours (Appendix B)
    for row in files.read_csv(r.RESULTS / "compute.csv"):
        run_key = row["runs"]
        if run_key in (
            "given_targets_enforced",
            "limits_max",
            "prior_prompt",
            "no_planner_seed1",
            "no_planner_seed2",
        ):
            out[f"compute ({run_key}): H200 hours"] = (
                f"{float(row['device_hours']):.2f}"
            )
        elif run_key == "gemma4":
            out["compute (gemma4): A40 hours"] = f"{float(row['device_hours']):.1f}"
    return out


def numbers() -> dict[str, dict[str, str]]:
    all_runs = load()
    return {
        "Section 5.2": main_run(all_runs),
        "Table 1": systems(all_runs),
        "Table 3": outcomes(all_runs),
        "Section 5.3 and Appendix B": comparisons(all_runs),
    }
