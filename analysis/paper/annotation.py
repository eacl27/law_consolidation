"""Numbers of the double-annotation study (Sections 3.2 and 5.4, Table 5, Appendix C).

Input: ``results/annotation/paired_ratings.csv`` (900 cases across Tasks 1--3,
1,800 individual ratings forming 900 pairs). Computes pre-adjudication raw agreement,
unweighted Cohen's kappa, and stratum breakdowns in ``reference/paper_numbers.json``.
"""

from __future__ import annotations

from collections import Counter

from analysis.common import files
from analysis.paper import runs as r


def _kappa(pairs: list[tuple[str, str]]) -> tuple[int, int, float | None]:
    n = len(pairs)
    agree = sum(a == b for a, b in pairs)
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return n, agree, None
    po = agree / n
    return n, agree, (po - pe) / (1.0 - pe)


def _fmt_table5(pairs: list[tuple[str, str]]) -> str:
    n, agree, k = _kappa(pairs)
    pct = f"{100 * agree / n:.1f}" if agree < n else "100"
    k_str = "--" if k is None else f"{k:.3f}"
    return f"n={n}, agree={agree} ({pct}%), kappa={k_str}"


def _parse_kv(field: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in field.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def numbers() -> dict[str, dict[str, str]]:
    rows = files.read_csv(r.RESULTS / "annotation" / "paired_ratings.csv")
    t1 = [x for x in rows if x["task"] == "task1_text_and_dates"]
    t2 = [x for x in rows if x["task"] == "task2_links"]
    t3 = [x for x in rows if x["task"] == "task3_legal_assessment"]

    table5 = {
        "1. Instruction wording": _fmt_table5(
            [(x["rater1_primary"], x["rater2_primary"]) for x in t1]
        ),
        "1. Effective date": _fmt_table5(
            [(x["rater1_secondary"], x["rater2_secondary"]) for x in t1]
        ),
        "2. Target node": _fmt_table5(
            [(x["rater1_primary"], x["rater2_primary"]) for x in t2]
        ),
        "2. LotI implementation": _fmt_table5(
            [
                (x["rater1_secondary"], x["rater2_secondary"])
                for x in t2
                if x["rater1_primary"] == "yes" and x["rater2_primary"] == "yes"
            ]
        ),
        "3. Four-way verdict (by source)": _fmt_table5(
            [
                (
                    x["rater1_primary"].split("|")[0],
                    x["rater2_primary"].split("|")[0],
                )
                for x in t3
            ]
        ),
        "3. Four-way verdict (masked A/B/both/neither)": _fmt_table5(
            [
                (
                    x["rater1_primary"].split("masked=")[1],
                    x["rater2_primary"].split("masked=")[1],
                )
                for x in t3
            ]
        ),
    }

    # Appendix C: Task 1 details
    t1_corr = [x for x in t1 if x["stratum"] == "correct"]
    key_ok_word = [x for x in t1 if x["key_primary"] == "yes"]
    short_all = [x for x in t1 if x["display_flag"].startswith("shortened_ending")]
    full_all = [x for x in t1 if x["display_flag"].startswith("full_ending")]
    joint_rej = [
        x for x in t1 if x["rater1_secondary"] == "no" and x["rater2_secondary"] == "no"
    ]

    def final_date(row: dict[str, str], who: str) -> str:
        shown = row["key_date"].split("|")[0]
        return shown if row[f"{who}_secondary"] == "yes" else row[f"{who}_extra"]

    def both_either(rows_sub: list[dict[str, str]], col: str, val: str) -> str:
        c1 = f"rater1_{col}"
        c2 = f"rater2_{col}"
        b = sum(x[c1] == val and x[c2] == val for x in rows_sub)
        e = sum(x[c1] == val or x[c2] == val for x in rows_sub)
        return f"{b} / {e}"

    short_ok = [
        x for x in key_ok_word if x["display_flag"].startswith("shortened_ending")
    ]
    full_ok = [x for x in key_ok_word if x["display_flag"].startswith("full_ending")]
    short_q = sum(x["rater2_primary"] == "no" for x in short_ok)
    full_q = sum(x["rater2_primary"] == "no" for x in full_ok)
    same_sup = sum(x["rater1_extra"] == x["rater2_extra"] for x in joint_rej)
    same_fin = sum(final_date(x, "rater1") == final_date(x, "rater2") for x in t1)

    app_c: dict[str, str] = {
        "Task 1: retroactive units": str(
            sum("retroactive" in x["display_flag"] for x in t1)
        ),
        "Task 1: reviewed-correct dates endorsed (both / at least one)": (
            both_either(t1_corr, "secondary", "yes")
        ),
        "Task 1: reviewed-correct wordings endorsed (both / at least one)": (
            both_either(t1_corr, "primary", "yes")
        ),
        "Task 1: key-correct wordings questioned on shortened vs full endings": (
            f"{short_q}/{len(short_ok)} vs {full_q}/{len(full_ok)}"
        ),
        "Task 1: wording agreement on shortened endings": _fmt_table5(
            [(x["rater1_primary"], x["rater2_primary"]) for x in short_all]
        ),
        "Task 1: wording agreement on full endings": _fmt_table5(
            [(x["rater1_primary"], x["rater2_primary"]) for x in full_all]
        ),
        "Task 1: joint date rejections with matching supplied date": (
            f"{same_sup}/{len(joint_rej)}"
        ),
        "Task 1: final dates agreed across all 300 cases": f"{same_fin}/300",
    }

    # Appendix C: Task 2 details
    t2_pos = [x for x in t2 if x["stratum"] == "positive"]
    t2_neg = [x for x in t2 if x["stratum"] == "negative"]
    t2_aud = [x for x in t2 if x["stratum"].startswith("audit:")]
    aud_both = sum(
        x["rater1_primary"] == x["key_primary"] == x["rater2_primary"] for x in t2_aud
    )
    aud_either = sum(
        x["rater1_primary"] == x["key_primary"]
        or x["rater2_primary"] == x["key_primary"]
        for x in t2_aud
    )
    app_c["Task 2: reviewed-correct links confirmed (both / at least one)"] = (
        both_either(t2_pos, "primary", "yes")
    )
    app_c["Task 2: deliberate non-links rejected (both / at least one)"] = both_either(
        t2_neg, "primary", "no"
    )
    app_c["Task 2: target-error cases matching key (both / at least one)"] = (
        f"{aud_both} / {aud_either}"
    )

    # Section 5.4 and Appendix C: Task 3 details
    t3_exact = [x for x in t3 if x["stratum"].startswith("match:")]
    t3_mism = [x for x in t3 if not x["stratum"].startswith("match:")]
    t3_ident = [x for x in t3_mism if x["display_flag"] == "identical_display"]
    t3_diff = [x for x in t3_mism if x["display_flag"] == "differing_display"]

    def src(row: dict[str, str], who: str) -> str:
        return row[f"{who}_primary"].split("|")[0]

    def pipe_ok(row: dict[str, str], who: str) -> bool:
        return src(row, who) in ("both", "pipeline")

    def loti_ok(row: dict[str, str], who: str) -> bool:
        return src(row, who) in ("both", "loti")

    def err_cls(row: dict[str, str], who: str, which: str) -> str:
        return _parse_kv(row[f"{who}_secondary"]).get(which, "")

    def xref_flag(row: dict[str, str], who: str, which: str) -> int:
        return int(_parse_kv(row[f"{who}_extra"]).get(f"{which}_xref", "0"))

    def msk(row: dict[str, str], who: str) -> str:
        return row[f"{who}_primary"].split("masked=")[1]

    ex_both = sum(pipe_ok(x, "rater1") and pipe_ok(x, "rater2") for x in t3_exact)
    id_both = sum(pipe_ok(x, "rater1") and pipe_ok(x, "rater2") for x in t3_ident)
    app_c["Task 3: exact matches accepted by both"] = f"{ex_both}/{len(t3_exact)}"
    app_c["Task 3: identical-display mismatches accepted by both"] = (
        f"{id_both}/{len(t3_ident)}"
    )
    app_c["Task 3: mismatch verdict agreement (by source)"] = _fmt_table5(
        [(src(x, "rater1"), src(x, "rater2")) for x in t3_mism]
    )
    app_c["Task 3: mismatch verdict agreement (masked)"] = _fmt_table5(
        [(msk(x, "rater1"), msk(x, "rater2")) for x in t3_mism]
    )
    app_c["Task 3: differing-display verdict agreement (by source)"] = _fmt_table5(
        [(src(x, "rater1"), src(x, "rater2")) for x in t3_diff]
    )
    app_c["Task 3: differing-display verdict agreement (masked)"] = _fmt_table5(
        [(msk(x, "rater1"), msk(x, "rater2")) for x in t3_diff]
    )
    both_acc_mism = sum(pipe_ok(x, "rater1") and pipe_ok(x, "rater2") for x in t3_mism)
    either_acc_mism = sum(pipe_ok(x, "rater1") or pipe_ok(x, "rater2") for x in t3_mism)
    app_c["Task 3: pipeline accepted among 150 mismatches (both -- at least one)"] = (
        f"{both_acc_mism}--{either_acc_mism}/150"
    )

    jr_pipe = [
        x for x in t3_mism if not pipe_ok(x, "rater1") and not pipe_ok(x, "rater2")
    ]
    jr_loti = [
        x for x in t3_mism if not loti_ok(x, "rater1") and not loti_ok(x, "rater2")
    ]
    app_c["Task 3: jointly rejected pipeline passages, error-class agreement"] = (
        _fmt_table5(
            [
                (err_cls(x, "rater1", "pipeline"), err_cls(x, "rater2", "pipeline"))
                for x in jr_pipe
            ]
        )
    )
    both_subst = sum(
        err_cls(x, "rater1", "pipeline")
        == "substantive"
        == err_cls(x, "rater2", "pipeline")
        for x in t3_mism
    )
    either_subst = sum(
        err_cls(x, "rater1", "pipeline") == "substantive"
        or err_cls(x, "rater2", "pipeline") == "substantive"
        for x in t3_mism
    )
    subst_key = (
        "Task 3: substantive pipeline errors among 150 mismatches "
        "(both -- at least one)"
    )
    app_c[subst_key] = f"{both_subst}--{either_subst}/150"
    splits = [x for x in t3 if src(x, "rater1") != src(x, "rater2")]
    nons_splits = sum(
        {
            err_cls(x, who, "pipeline")
            for who in ("rater1", "rater2")
            if not pipe_ok(x, who)
        }
        == {"non_substantive"}
        for x in splits
    )
    app_c[
        "Task 3: verdict splits where rejecting rater classed pipeline non-substantive"
    ] = f"{nons_splits}/{len(splits)}"
    xref_r1 = sum(xref_flag(x, "rater1", "pipeline") for x in jr_pipe) + sum(
        xref_flag(x, "rater1", "loti") for x in jr_loti
    )
    xref_r2 = sum(xref_flag(x, "rater2", "pipeline") for x in jr_pipe) + sum(
        xref_flag(x, "rater2", "loti") for x in jr_loti
    )
    app_c["Task 3: cross-reference flags across 64 jointly rejected passages"] = (
        f"{max(xref_r1, xref_r2)} vs {min(xref_r1, xref_r2)}"
    )

    return {
        "Table 5": table5,
        "Sections 3.2 and 5.4, and Appendix C": app_c,
    }
