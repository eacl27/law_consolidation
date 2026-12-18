# Changelog

## 2.1.1

Double-annotation ratings update
- Updates `results/annotation/paired_ratings.csv` and `reference/paper_numbers.json` with the finalized 900-case (1,800-rating) paired human-annotation table after resolving an interface display misunderstanding on shortened instruction previews and optional cross-reference flags (Table 5, Section 3.2, and Appendix C; `python3 -m analysis.paper --check` verifies all 408 values with 0 differences).

## 2.1.0

Node-level direct-editing baseline, seed repeats, validation-revision control, and Table 3 stage split
- Single-step node-level canonical direct-editing baseline (`mv_law/baselines/node_direct_edit.py`, German prompts in `mv_law/application/canonical/prompts/*_node_direct_edit.de.j2`, `configs/node_direct_editing.toml`), seed repeats (`configs/node_direct_editing_seed1.toml`, `configs/node_direct_editing_seed2.toml`), and validation-revision control allowing up to two revisions after deterministic test-copy validation failure (`configs/node_direct_editing_val_retry.toml`).
- Per-unit outcome tables (`results/units/node_direct_editing{,_seed1,_seed2,_val_retry}.csv`), call tables (`results/calls_node_direct_editing*.csv`), A40 GPU application hours (`results/compute.csv`), final-window outside-target change counts (`results/window_outside_changes.csv`), and all six Table 3 runs in `results/planner_withheld_operations.csv` separating target-lookup stops from dependency-planning stops.
- `python3 -m analysis.paper --check` now recomputes and verifies 408 paper values in `reference/paper_numbers.json` (including verification-warning mismatch rates in Section 5.2, the Table 3 target-lookup vs. dependency-planning split, and all direct-editing runs in Tables 1 and 4, Section 5.3, and Appendix B).

## 2.0.0

Experiments and baselines
- Self-hosted OpenAI-compatible inference runtime (`mv_law/repro/local_runtime.py`, `configs/local_endpoint.yaml`) with server launch scripts (`experiments/serve_qwen.sh`, `experiments/serve_gemma.sh`).
- `mv-law apply` runs and seals the application stage independently of `mv-law score`, with separate hash closures for application and scoring.
- Deterministic rule-based baseline (`configs/rules.toml`), direct editing with the published existing-section prompt of Prior et al. (2025) (`configs/prior_prompt.toml`, `docs/prior_prompt.md`), JSON direct-editing baseline (`configs/direct_editing.toml`), dependency-planner ablation across seeds 0--2 (`configs/no_planner*.toml`), reviewed-target ablation with batch-scope enforcement (`configs/given_targets_enforced.toml`), largest context-allowed token-limit run (`configs/limits_max.toml`), Qwen seed repeats (`configs/qwen_seed1.toml`, `configs/qwen_seed2.toml`), and Gemma 4 26B-A4B (`configs/gemma4.toml`).

Timing and double annotation
- `analysis/timing/unit_timing.py` derives the per-unit timeliness table (`results/timing/unit_timing.csv`) directly from the archived snapshot build stamps, the pinned QuantLaw crawl log, and all 55 verified Federal Law Gazette effective-date corrections (`analysis/timing/inputs/date_corrections.json`), including the 16 Income Tax Act omnibus items confirmed by both human annotators and 2 postponed Criminal Code items.
- `results/timing/extracted_units.csv` records all 2,515 reviewed amendment units (1,862 linked cohort units and 653 unlinked units across all Section 4 categories).
- `results/annotation/paired_ratings.csv` and `analysis/paper/annotation.py` release and verify the complete 900-case (1,800-rating) double-annotation study across Tasks 1--3 (Table 5, Sections 3.2 and 5.4, Appendix C).

Paper number verification
- `python3 -m analysis.paper --check` recomputes the 328 values in `reference/paper_numbers.json` from `results/` using the Python standard library alone and verifies zero drift.

## 1.0.0

First anonymous release.
