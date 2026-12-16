# Runs without the whitespace constraint (not reported in the paper)

Seven runs with this package and the configurations of the reported runs, on servers that allow whitespace between the
JSON tokens of a reply (`ALLOW_WHITESPACE=1 experiments/serve_qwen.sh ...`). The whitespace constraint was chosen for
the Qwen runs of Table 1 after these runs. All cover the same 1,862 units, with the caps of the reported runs (16,384 output
tokens per planning or rewriting call, 4,096 per reflection call) and no time limit. The paper does not report them; no result
of the paper rests on them.

| Run | Table | Configuration | Reported run of the same configuration | Hardware |
|---|---|---|---|---|
| 1 | `units/run01_qwen_seed0.csv` | `configs/qwen_seed0.toml` | `../units/qwen_seed0.csv` | two H200 |
| 2 | `units/run02_qwen_seed1.csv` | `configs/qwen_seed1.toml` | `../units/qwen_seed1.csv` | two H200 |
| 3 | `units/run03_qwen_seed2.csv` | `configs/qwen_seed2.toml` | `../units/qwen_seed2.csv` | two H200 |
| 4 | `units/run04_qwen_seed0_a40.csv` | `configs/qwen_seed0.toml` | `../units/qwen_seed0.csv` | two A40 |
| 5 | `units/run05_no_planner.csv` | `configs/no_planner.toml` | `../units/no_planner.csv` | two H200 |
| 6 | `units/run06_given_targets.csv` | `configs/given_targets.toml` | `../units/given_targets.csv` | two H200 |
| 7 | `units/run07_direct_editing.csv` | `configs/direct_editing.toml` | `../units/direct_editing.csv` | two H200 |

`experiments/README.md` says how the runs were made, `../README.md` describes the columns.
