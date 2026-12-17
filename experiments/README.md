# How the runs were made

All runs evaluate the same 1,862 linked amendment units across 149 statute windows. Units classified as not applied count as non-matches in overall exact-match rates.

## Servers

Qwen3.6-35B-A3B in FP8 precision via vLLM 0.19.0 on two H200 GPUs (one server per GPU), disallowing whitespace between JSON tokens (`disable_any_whitespace`):

```bash
experiments/serve_qwen.sh 0 8001 /path/to/Qwen3.6-35B-A3B-FP8
experiments/serve_qwen.sh 1 8002 /path/to/Qwen3.6-35B-A3B-FP8
```

Gemma 4 26B-A4B via vLLM 0.32.0 on two A40 GPUs with tensor parallelism and the same JSON constraint:

```bash
experiments/serve_gemma.sh 0,1 8003 /path/to/gemma-4-26B-A4B-it
```

Pipeline runs sample at temperature 0.6, top-p 0.95, top-k 20 with reasoning off (seed 0 unless noted), allowing 16,384 output tokens for plan generation and rewriting and 4,096 for verification, with no time limit.

## Reported runs (Tables 1, 3 and 4)

| Table 1 / 4 condition | Configuration | Result table in `results/units/` | Hardware |
|---|---|---|---|
| Pipeline, main run (Qwen, seed 0) | `configs/qwen_seed0.toml` | `qwen_seed0.csv` | two H200 |
| seed 1, seed 2 | `configs/qwen_seed1.toml`, `configs/qwen_seed2.toml` | `qwen_seed1.csv`, `qwen_seed2.csv` | two H200 |
| Gemma 4 instead of Qwen | `configs/gemma4.toml` | `gemma4.csv` | two A40 |
| no dependency planner (seed 0) | `configs/no_planner.toml` | `no_planner.csv` | two H200 |
| no dependency planner (seeds 1 and 2; Table 4) | `configs/no_planner_seed1.toml`, `configs/no_planner_seed2.toml` | `no_planner_seed1.csv`, `no_planner_seed2.csv` | two H200 |
| with reviewed targets | `configs/given_targets_enforced.toml` | `given_targets_enforced.csv` | two H200 |
| largest token limit | `configs/limits_max.toml` | `limits_max.csv` | two H200 |
| Direct editing (seed 0; Table 1) | `configs/node_direct_editing.toml` | `node_direct_editing.csv` | two A40 |
| Direct editing (seeds 1 and 2; Table 4) | `configs/node_direct_editing_seed1.toml`, `configs/node_direct_editing_seed2.toml` | `node_direct_editing_seed1.csv`, `node_direct_editing_seed2.csv` | two A40 |
| Direct editing (with validation revisions; Section 5.3, Appendix B) | `configs/node_direct_editing_val_retry.toml` | `node_direct_editing_val_retry.csv` | two A40 |
| Rule-based baseline | `configs/rules.toml` | `rules.csv` | CPU only |

```bash
uv run --frozen mv-law apply --config <configuration> --output runs/<name> --confirm-full-run
uv run --frozen mv-law score --config <configuration> --output runs/<name>
python3 analysis/units/build_unit_table.py --app-dir runs/<name> --score-dir runs/<name>/score \
    --out-dir runs/units --prefix <name>
```

### Reviewed targets (`configs/given_targets_enforced.toml`)

Plan prompts and target lookup receive the unit's reviewed target paths (`information_condition = "oracle_targets"`), and `given_targets_check = "enforce"` rejects any rewrite touching a node outside the execution batch's combined reviewed targets (allowing up to two revision attempts before rolling back the batch with reason `changed_node_outside_given_targets`). `configs/given_targets.toml` supplies the same target paths without enforcing the batch restriction.

### Largest token limit (`configs/limits_max.toml`)

Each call receives the remainder of the 262,144-token context window after a conservative UTF-8 byte bound on the prompt and schema plus a 4,096-token safety margin (30,598 to 248,160 output tokens across calls in the run), and node texts above 24,000 characters are permitted (`context_clamp_output_tokens`). To preserve the exact SHA-256 checksums recorded in the sealed run contracts, `configs/limits_max.toml`, `configs/prior_prompt.toml`, and `configs/prior_prompt_endpoint.yaml` retain their pre-run header comments.

### Direct editing (`configs/node_direct_editing*.toml`) and supplemental section baselines (`configs/prior_prompt.toml`, `configs/direct_editing.toml`)

`configs/node_direct_editing.toml` (and `_seed1.toml`, `_seed2.toml`) passes each eligible amendment unit's text and the canonical XML nodes of its named candidate sections to Qwen in one initial request (`mv_law/baselines/node_direct_edit.py`, with format retries for malformed replies), omitting plan generation, dependency planning, the verification call, and validation revisions while reusing deterministic XML validation and the three unit-level scoring criteria (`experiments/serve_qwen.sh <gpu> <port> <weights> a40`). `configs/node_direct_editing_val_retry.toml` adds up to two revision requests after deterministic validation failure on the test copy (`mv_law/baselines/node_direct_edit.py` retains its sealed protocol docstring to preserve the SHA-256 recorded in `run_contract.json`). Supplemental whole-section runs `configs/prior_prompt.toml` (`docs/prior_prompt.md`) and `configs/direct_editing.toml` are also retained in `results/units/`.

## Compute

`results/compute.csv` lists GPU application hours (excluding setup and offline scoring): `1.99` H200 hours for `given_targets_enforced`, `3.82` for `limits_max`, `5.33` across three resumed intervals for `prior_prompt`, `2.01` and `2.30` for `no_planner_seed1` and `no_planner_seed2`, `3.0`, `3.6`, and `2.8` A40 hours for `node_direct_editing` at seeds 0, 1, and 2 (`3.6` with validation revisions), `4.2` A40 hours for `gemma4`, and `14.0` H200 hours combined for the initial six Qwen runs.
