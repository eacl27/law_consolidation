# MV-Law blind application reproduction

This anonymous reviewer package reproduces the paper's amendment-application,
legacy scoring, and temporal-lag experiments from the retained reviewed inputs.
It contains no generated application output, score, paper result, API key,
server address, or private deployment configuration.

The application phase is blind: it receives only the earlier law snapshot,
the amendment tree, and source-side path signals. The later snapshot and gold
target keys are opened only after the complete application output has been
sealed and verified. Scoring deliberately preserves the historical
`legacy_v6_batch_attribution` protocol, including its known transaction-batch
target-attribution limitation. It must not be interpreted as a corrected
target-level metric.

## Requirements

- Linux or macOS
- Python 3.12
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- a reviewer-supplied DeepInfra API token for live model calls
- enough local disk for the 305 MB input bundle plus generated run artifacts

No GPU is required locally. DeepInfra performs inference over HTTPS. The
shipped default locks Qwen 3.6 35B A3B to the exact revision recorded in
`configs/deepinfra.yaml`; it uses a 16,384-token one-shot limit for planning
and apply/rewrite, and 4,096 tokens for reflection. Responses are never
continued or silently truncated, and output limits are never escalated.

## Install and verify

Use either a Git clone or the published source archive for a complete
reproduction checkout. From Git:

```bash
git clone REPOSITORY_URL mv_law_reviewer
cd mv_law_reviewer
uv sync --frozen
uv run mv-law data verify
uv run pytest -q
```

The source archive contains the same locked environment, reviewed inputs,
tests, release audit, and container recipe:

```bash
tar -xf mv_law_reviewer-1.0.0.tar.gz
cd mv_law_reviewer-1.0.0
uv sync --frozen
uv run mv-law data verify
uv run pytest -q
```

The wheel is intentionally code-only. It is suitable for installing the CLI
as a Python package, but it omits the reviewed data, configurations, tests,
release tooling, and container recipe and therefore is not by itself a full
reproduction distribution.

`data verify` checks every retained input against the committed inventory and
checksums. It reports 149 application windows, 1,862 amendment units, 1,870
lag cases, 1,862 amendment trees, and 178 distinct snapshots.

## Credential handling

Commands that make paid calls ask for the token with a hidden terminal prompt.
For unattended execution, set `DEEPINFRA_TOKEN` in the process environment.
There is intentionally no `--api-key` flag and no credential-file option.

```bash
read -rsp "DeepInfra token: " DEEPINFRA_TOKEN && echo
export DEEPINFRA_TOKEN
```

Do not put the token in TOML, YAML, shell history, a Docker image, or the run
directory. Provider lock files and telemetry contain no credential material.

## Preflight and paid smoke test

First check current DeepInfra metadata and make one very small structured call:

```bash
uv run mv-law doctor --config configs/reviewer.toml --live
```

Then run the smallest retained window end to end, including sealing, legacy
scoring, and lag evaluation:

```bash
uv run mv-law smoke \
  --config configs/reviewer.toml \
  --output runs/smoke
```

Both commands incur provider charges. The CLI prints the exact selected model
revision before generation. Consult DeepInfra's current pricing page and use
the token telemetry under the run directory for cost accounting; prices are
not hard-coded because provider pricing can change.

## Full reproduction

After the smoke run succeeds:

```bash
uv run mv-law reproduce \
  --config configs/reviewer.toml \
  --output runs/full \
  --confirm-full-run
```

The command performs these ordered gates:

1. verify the blind input closure without opening evaluation material;
2. verify and freeze the exact provider revision;
3. deterministically assign whole windows to model aliases;
4. apply all windows with durable response journals and window checkpoints;
5. seal and hash the complete blind output;
6. open the withheld evaluation inputs and run legacy scoring;
7. reproduce the temporal-lag analysis.

If the process or network stops, rerun the identical command. Completed
windows are verified and reused. The content-addressed journal durably records
successful validated structured responses and terminal bounded
structured-response errors; both outcomes are replayed, so a failed window
does not pay again for those completed logical calls. Transport,
configuration, and cancellation failures are not journaled and remain
retryable. A changed config, provider lock, assignment, prompt, protocol file,
input hash, or concurrency contract fails closed and requires a fresh output
directory.

Only one process may use a given output directory at a time. A concurrent
invocation targeting that directory is rejected before generation; separate
output directories may be run independently.

Inspect progress at any time:

```bash
uv run mv-law status --output runs/full
```

Run later phases explicitly when needed:

```bash
uv run mv-law score --config configs/reviewer.toml --output runs/full
uv run mv-law lag   --config configs/reviewer.toml --output runs/full
```

Scoring and lag refuse to open withheld inputs until the application seal and
its current code/dependency contract verify. Their completion markers bind the
implementation, application seal, and run contract. Repeating either command
verifies and returns the existing artifacts.

## Parallel and mixed-model execution

`jobs` controls concurrent whole windows. Each provider profile also has a
strict `max_parallel_requests` admission limit. Start conservatively with the
shipped four-call profile; use `deepinfra_qwen_serial` for a low-rate-limit
account or `deepinfra_qwen_parallel_8` only when the account supports it.

For a mixed-model experiment:

1. copy `configs/reviewer-mixed.example.toml`;
2. add a complete DeepInfra profile for each model to a copied provider YAML;
3. pin each model and version explicitly, including context/output limits and
   observed capabilities;
4. add one `[[models]]` entry per profile and choose weights;
5. run `doctor --live`, then `smoke`, before the full run.

The scheduler measures only blind input sizes, places heavy windows first, and
balances weighted model loads deterministically. One window is pinned to one
model for its entire lifetime, including retries and resume. Per-model scores
are reported alongside the aggregate, so mixed execution is explicit rather
than pooled invisibly.

In each provider profile, top-level `max_output_tokens` is the experiment's
fixed 16,384-token request cap. Nested
`deepinfra_model_spec.max_output_tokens` records the provider-advertised model
capability, which may be larger but must not be smaller. Optional fields such
as `reasoning_effort` and `top_k` should be included only when that model's
verified OpenAI-compatible schema supports them.

## Outputs and scientific boundaries

The output root contains:

```text
application/               blind artifacts, journals, locks, checkpoints, seal
application/window_assignments.json
application/run_contract.json
application/telemetry/<model-alias>.jsonl
application/telemetry/<model-alias>.health.json
application/telemetry/<model-alias>.token_usage.json
score/                     legacy-v6 metrics and completion marker
lag/                       temporal-lag rows, summary, completion marker
```

Generated results are ignored by Git. The repository publishes inputs and
reproduction code only. Put smoke tests and other small paid experiments under
`runs/`; their journals, telemetry, and results remain untracked and must not
be force-added to a release commit. The application code is Apache-2.0
licensed. Original annotations and manifests are CC BY 4.0; official law
snapshots retain their source terms and are described in
`THIRD_PARTY_NOTICES.md`.

## Container

Build without secrets:

```bash
docker build -t mv-law-reviewer .
docker run --rm mv-law-reviewer --help
```

For a live run, pass the token only at container start and mount an output
directory:

```bash
mkdir -p runs
docker run --rm -it \
  --user "$(id -u):$(id -g)" \
  -e DEEPINFRA_TOKEN \
  -v "$PWD/runs:/app/runs" \
  mv-law-reviewer smoke --config configs/reviewer.toml --output runs/smoke
```

## Development and release audit

```bash
uv run ruff check \
  mv_law/repro mv_law/llm/deepinfra.py mv_law/llm/provider.py \
  scripts/release_audit.py tests/test_reviewer_*.py \
  tests/test_deepinfra_provider.py tests/test_provider_runtime.py \
  tests/test_release_audit.py
uv run ruff check --select E9,F63,F7,F82 mv_law tests scripts
uv run pytest -q
uv run python scripts/release_audit.py --content-only
uv build
```

`--content-only` is the reviewer-clone check: it audits the published files
without rejecting the clone's normal `origin` remote. Release maintainers run
the stricter command without that flag in the unpublished staging checkout;
it additionally requires exactly one local branch named `main` and no
configured remotes.

The release audit examines Git-tracked content, so run it from a Git checkout;
strict maintainer mode also examines publication topology. Source-archive
reviewers can run the complete offline test suite and data verifier shown
above; they do not need the publication audit.

Live API tests are never part of CI. A successful offline suite proves the
packaging, data closure, deterministic scheduler, provider request contract,
checkpoint/replay behavior, blind seal, scoring boundary, and lag logic. It
does not prove that a reviewer account currently has sufficient quota or that
a full paid run will complete without external service interruptions.
