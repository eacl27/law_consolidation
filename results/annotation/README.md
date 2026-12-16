# Double-annotation ratings (Table 5, Sections 3.2 and 5.4, Appendix C)

`paired_ratings.csv` holds the 900 cases rated using separate accounts by two legally trained
co-authors (300 cases per task, 1,800 individual ratings forming 900 pairs; timestamps, account
identifiers and free-text comments are omitted). `analysis/paper/annotation.py` recomputes the
agreement rates, Cohen's kappa values and stratum breakdowns in `reference/paper_numbers.json`
via `python3 -m analysis.paper`.

| Task value | Rows | Columns |
|---|---|---|
| `task1_text_and_dates` | 300 | `stratum` (`correct`, `real`, `synthetic`); `display_flag` (`shortened_ending` or `full_ending`, plus `;retroactive` where reference precedes publication); `key_primary` (wording correct), `key_secondary` (shown date correct), `key_date` (`shown_date|reference_date`); `rater*_primary` (wording), `rater*_secondary` (date), `rater*_extra` (supplied ISO date on date rejection) |
| `task2_links` | 300 | `stratum` (`positive`, `negative`, or `audit:<subtype>`); `key_primary` (expected target link); `rater*_primary` (target link), `rater*_secondary` (LotI implementation when target is accepted) |
| `task3_legal_assessment` | 300 | `stratum` (`match:match_all_three` or `<mismatch_stratum>:<joint_class>`); `display_flag` (`identical_display` or `differing_display`); `key_primary` (which masked side A or B held the pipeline); `rater*_primary` (`<source_verdict>|masked=<A/B/both/neither>`), `rater*_secondary` (`pipeline=<substantive/non_substantive>;loti=<...>`), `rater*_extra` (cross-reference error flags) |

`guidelines_de.md` contains the verbatim German rules displayed in the annotation interface for all three tasks.
