# The Law in Force, Not Yet Online: code and data

[![CI](https://github.com/eacl27/law_consolidation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eacl27/law_consolidation/actions/workflows/ci.yml)

This anonymous repository accompanies the paper *The Law in Force, Not Yet Online: A Staged Evaluation of German Legislative Consolidation*. It holds:

- the reviewed inputs: 1,862 linked amendment units across four German federal statutes, their links to observed statute-window changes and their verified effective dates (`data/`, `analysis/timing/inputs/`);
- the staged LLM consolidation pipeline, its rule-based and direct-editing baselines, and its unit-level scorer (`mv_law/`, `configs/`);
- per-unit result tables for every reported run, paired double-annotation ratings across 900 cases (1,800 individual ratings forming 900 pairs), and deterministic standard-library scripts that recompute the 408 values in `reference/paper_numbers.json` (`results/`, `analysis/`);
- server launch scripts and exact commands for running the experiments (`experiments/`).

## Check the numbers of the paper

Nothing here needs a GPU, model weights or a network connection after installation.

```bash
python3 -m analysis.paper --check     # recompute the 408 values in reference/paper_numbers.json (about 30 seconds)
python3 -m analysis.paper             # print all numbers by paper section and table
python3 analysis/timing/unit_timing.py --out-dir runs/timing   # regenerate the per-unit timing table
```

`python3 -m analysis.paper` uses the Python 3.10+ standard library only. The full offline check installs the locked environment with [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (Python 3.12), verifies every input checksum, runs the test suite, audits release anonymity and checks all paper numbers:

```bash
./scripts/reproduce.sh offline runs/offline
```

| Paper section / table | Source tables | Command |
|---|---|---|
| Section 4, Figure 4 (corpus and unlinked units) | `results/timing/extracted_units.csv` | `python3 -m analysis.paper` |
| Section 5.1, Figure 5, Table 2, Appendix A (timing) | `results/timing/unit_timing.csv`, `results/timing/checks_per_year.csv` | `python3 -m analysis.paper`; figure: `python3 -m analysis.paper.figure_timeliness timeliness.pdf` |
| Section 5.2 (main pipeline run: Qwen, seed 0) | `results/units/qwen_seed0.csv`, `results/calls.csv`, `results/plan_refusals.csv`, `results/wrong_target_set_causes.csv` | `python3 -m analysis.paper` |
| Section 5.3, Table 1 (baselines, ablations, seeds, Gemma 4) | `results/units/*.csv`, `results/calls_node_direct_editing*.csv`, `results/target_diagnostics.csv`, `results/window_outside_changes.csv` | `python3 -m analysis.paper` |
| Appendix B, Table 3 (failing stages and mismatch criteria) | `results/units/*.csv`, `results/planner_withheld_operations.csv` | `python3 -m analysis.paper` |
| Appendix B, Table 4 (no-planner and direct-editing seed repeats) | `results/units/no_planner_seed*.csv`, `results/units/node_direct_editing_seed*.csv`, `results/units/qwen_seed*.csv` | `python3 -m analysis.paper` |
| Appendix B (largest context-allowed token limit) | `results/units/limits_max.csv`, `results/calls_limits_max.csv` | `python3 -m analysis.paper` |
| Sections 3.2 and 5.4, Table 5, Appendix C (double annotation) | `results/annotation/paired_ratings.csv` | `python3 -m analysis.paper` |

`reference/paper_numbers.json` lists every recomputed number under its section or table heading. `results/README.md` documents all result files and columns.

## Layout

| Folder | Content |
|---|---|
| `mv_law/` | staged pipeline (planning, dependency planner, rewriting, verification, validation, rollback, scoring) and baselines (`mv_law/baselines/`) |
| `configs/` | one configuration file per experimental condition |
| `data/` | inputs: amendment units, amendment texts, 178 statute snapshots, links and dates (withheld from blind runs), SHA-256 checksums |
| `experiments/` | server launch scripts, commands and GPU hours for every run |
| `results/` | per-unit outcome tables (`results/units/`), call and target diagnostics, timing tables (`results/timing/`), and anonymized paired human-annotation ratings (`results/annotation/`) |
| `analysis/` | `paper/` (paper numbers), `timing/` (timing derivation), `units/` (per-unit table extractor), `common/` (CSV/JSON helpers, cluster bootstrap) |
| `reference/` | expected paper numbers (`paper_numbers.json`) and v1.0.0 lag claims (`paper_claims.json`) |
| `scripts/` | offline verification runner and fail-closed release audit |
| `tests/` | unit, protocol and paper-number verification tests |
| `docs/DATASHEET.md` | dataset datasheet |
| `docs/prior_prompt.md` | unit-level evaluation adapter for the published existing-section prompt of Prior et al. (NLLP 2025) |

## Run the pipeline

Running LLM conditions requires an OpenAI-compatible server (`experiments/README.md`). In short:

```bash
export MV_LAW_LOCAL_ENDPOINTS_FILE=experiments/endpoints.example.json MV_LAW_LOCAL_API_KEY=none
uv run --frozen mv-law apply --config configs/qwen_seed0.toml --output runs/qwen_seed0 --confirm-full-run
uv run --frozen mv-law score --config configs/qwen_seed0.toml --output runs/qwen_seed0
python3 analysis/units/build_unit_table.py --app-dir runs/qwen_seed0 --score-dir runs/qwen_seed0/score \
    --out-dir runs/units --prefix qwen_seed0
```

`configs/rules.toml` requires no LLM server and reproduces the deterministic rule-based baseline (`13.3%` exact match) in about 10 minutes. `configs/node_direct_editing.toml` runs single-step node-level direct editing (`33.4%` exact match; `_seed1.toml`, `_seed2.toml`, and `_val_retry.toml` run seeds 1–2 and validation revisions). `configs/prior_prompt.toml` runs supplemental section editing with the verbatim existing-section consolidation prompt of Prior et al. (2025) (`docs/prior_prompt.md`).

**Blind runs.** During application, each statute window sees only the earlier snapshot, the amendment unit texts and structural signals extracted from them. Later snapshots, reviewed links and evaluation manifests are opened only after application outputs are sealed and hashed. `configs/given_targets_enforced.toml` (and `configs/given_targets.toml`) are explicitly flagged as `oracle_targets` in their run contracts, seals and scores.

## Licences

Code: Apache 2.0 (`LICENSE`). Annotations, manifests and result tables: CC BY 4.0 (`DATA_LICENSE.md`). Official German federal legal texts (`THIRD_PARTY_NOTICES.md`) and the pinned QuantLaw crawl log (`analysis/timing/inputs/quantlaw/`) carry their respective terms.

Release `v1.0.0` accompanies an earlier draft of the paper (`mv-law lag`, `scripts/verify_claims.py` and `reference/paper_claims.json` verify the v1.0.0 lag summary).
