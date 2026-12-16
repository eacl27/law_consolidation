# Changelog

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
