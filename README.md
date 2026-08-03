# MV-Law reviewer reproduction

[![CI](https://github.com/eacl27/law_consolidation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eacl27/law_consolidation/actions/workflows/ci.yml)

This anonymous artifact contains the code and reviewed inputs for two distinct
experiments:

1. an exact, deterministic, zero-cost reproduction of the paper's temporal
   documentary-visibility table; and
2. a fresh blind amendment-application run over the paper's 149-window,
   1,862-unit application cohort.

The second track is a replication under one homogeneous, pinned Qwen profile.
It is **not** a byte-for-byte reproduction of the paper's historical
mixed-protocol application run: the historical generated outputs and complete
mixed run contract are not bundled. The repository therefore does not claim
that a new paid run must match the reported application metrics.

## What this artifact supports

| Paper component | Bundled evidence | Reviewer command | Status |
|---|---|---|---|
| Reviewed application input closure | Manifests, 1,862 trees, 178 snapshots, checksums | `mv-law data verify` | Exact offline verification |
| Temporal documentary-visibility table | Reviewed dates plus six-bin derivation | `scripts/reproduce.sh offline` | Exact offline reproduction and fail-closed claim check |
| Historical amendment-application table | Numerical reference only | Inspect `reference/paper_claims.json` | Not independently reproducible from bundled outputs |
| Fresh blind amendment application | Code, prompts, config, checkpoints, scoring | `scripts/reproduce.sh full` | Paid, stochastic replication |
| Gazette acquisition, extraction, linking, and review construction | Not bundled | None | Out of scope |

Generated application outputs, model responses, score artifacts, credentials,
and private deployment details are intentionally absent. This is a
source-preserved application capsule, not the upstream data-construction
pipeline or a frozen archive of the original model run.

## Fast reviewer path

Requirements are Bash, Python 3.12, and
[`uv`](https://docs.astral.sh/uv/getting-started/installation/). Linux is tested
in CI; no local GPU is required:

```bash
git clone https://github.com/eacl27/law_consolidation.git mv_law_reviewer
cd mv_law_reviewer
./scripts/reproduce.sh offline runs/offline
```

The offline command installs exactly from `uv.lock`, verifies every input,
runs all non-live tests and lint gates, audits tracked release content when Git
metadata is present, regenerates the temporal result, and checks it against the
committed paper-claim manifest. It makes no network model calls and needs no
API token.

The [versioned `v1.0.0` release](https://github.com/eacl27/law_consolidation/releases/tag/v1.0.0)
attaches the complete source archive, code-only wheel, and `SHA256SUMS`. After
downloading the source archive and checksum file:

```bash
sha256sum --ignore-missing -c SHA256SUMS
tar -xf mv_law_reviewer-1.0.0.tar.gz
cd mv_law_reviewer-1.0.0
./scripts/reproduce.sh offline runs/offline
```

The wheel is code-only and is not a complete reproduction distribution.

## Data and cohort

The paper's broader reviewed set contained 2,515 candidate amendment units.
Of these, 1,875 were linked to documentary snapshot windows. The application
cohort excludes five multi-window cases and eight BGB table-of-contents-only
cases, leaving exactly 1,862 units in 149 windows. This repository begins at
that reviewed application cohort; it does not recreate the preceding
acquisition, extraction, linkage, or human-review decisions.

| Law | Windows | Units | Window-end range | Normalized gold target keys |
|---|---:|---:|---|---:|
| BGB | 43 | 265 | 2019-07-02–2025-07-23 | 2,007 |
| StGB | 29 | 279 | 2019-06-10–2024-11-13 | 517 |
| EStG | 56 | 951 | 2019-06-13–2025-07-19 | 1,539 |
| HGB | 21 | 367 | 2019-07-18–2025-01-01 | 1,108 |
| **Total** | **149** | **1,862** | — | **5,171** |

The retained closure contains 1,862 amendment-tree Markdown files and 178
distinct XML snapshots: 149 earlier snapshots, 149 later snapshots, and 120
files shared across those roles. Its 2,043 inventoried files occupy
303,990,583 bytes. `data/SHA256SUMS`, `data/manifest.json`, fixed metadata
hashes in the verifier, and exact identity equality across application,
evaluation, and lag manifests all fail closed on drift.

## Blind application protocol

For each documentary window, application sees only:

- the earlier XML snapshot;
- reviewed amendment-tree text; and
- source-side structural/path signals in `data/application.json`.

The application process and its model prompts cannot read later snapshots,
gold target keys, lag annotations, or evaluation metadata. After all selected
windows finish, the application output is sealed and hashed. Only then do the
scoring and pipeline-bound lag stages open the withheld inputs.

`mv-law data verify` is a whole-bundle integrity check and necessarily opens
all manifests before a run. Thus the **execution boundary is blind**; possession
or integrity verification of the complete reviewer bundle is not itself a
cryptographic embargo on a human reviewer.

The run contract hashes the application manifest closure, assignments,
provider locks, prompts, runtime code, dependency lock, protocols, and
concurrency settings. Any change fails closed. Successful structured responses
and terminal bounded structured-response outcomes are journaled for exact
replay. Window checkpoints are verified before reuse, and only one process may
write a given output directory.

## Fresh live experimental setting

The shipped live configuration is deliberately explicit:

| Setting | Value |
|---|---|
| Provider | DeepInfra, OpenAI-compatible managed HTTPS |
| API model ID | `Qwen/Qwen3.6-35B-A3B` |
| Model revision | `61a5771f218894aaacf97551e24a25b866750fc2` |
| Quantization / context | FP8 / 262,144 tokens |
| Planning and rewrite cap | 16,384 output tokens each |
| Reflection cap | 4,096 output tokens |
| Decoding | temperature 0.6, top-p 0.95, top-k 20, seed 0 |
| Reasoning mode | `none` |
| Stage timeout | 600 seconds |
| Retry bounds | two structured repairs and two transport retries |
| Concurrency | eight windows, two plan paths per window, at most four provider calls |
| Repetitions | one run; no variance or confidence interval is defined |
| Scoring | `legacy_v6_batch_attribution` |

Planning, canonical rewrite, and reflection use the committed German prompt
templates under `mv_law/application/`. DeepInfra metadata is checked against
the exact revision before generation; deployment failover and silent output-cap
escalation are disabled.

Seed 0 does not guarantee byte-identical responses: temperature is nonzero and
the managed backend, exact accelerator, serving stack, and scheduling are
outside this artifact's control. The provider advertises FP8, but the exact
runtime hardware is not observable through this package.

## Historical application result: reference, not a claim check

The paper's reported application result combined 133 original-profile windows,
15 windows that reused original plans with a 600-second materialization limit,
and one window with 600-second limits for both stages. That mixed contract and
its generated outputs are not present here. The recorded status table is:

| Law | Applied | Exception rollback | Needs review | Planning failed | No-diff error | Total |
|---|---:|---:|---:|---:|---:|---:|
| BGB | 190 | 20 | 44 | 6 | 5 | 265 |
| StGB | 176 | 39 | 52 | 12 | 0 | 279 |
| EStG | 720 | 122 | 102 | 7 | 0 | 951 |
| HGB | 273 | 40 | 46 | 2 | 6 | 367 |
| **Total** | **1,359** | **221** | **244** | **27** | **11** | **1,862** |

The paper additionally reports 1,666 recovered normalized direct target keys
out of 5,171 gold keys, with 164 extra predicted keys: 91.0% precision, 32.2%
recall, and 47.6% F1. Exact target sets were recovered for 1,160 of 1,359
applied units; 935 of 1,128 eligible applied units jointly matched target set,
amendment kind, and local text.

These values are stored in `reference/paper_claims.json` as
`reference_not_verifiable_from_bundled_outputs`. They are not a success
threshold for the homogeneous live rerun. The CLI's `complete: true` means all
operational stages finished and verified; it does not mean that application
quality matched the paper or any minimum threshold.

The legacy scorer is retained to expose the historical protocol, including its
known transaction-batch target-attribution limitation. Direct-key precision is
`recovered / (recovered + extras)` and recall is `recovered / gold`; all keys
are normalized per window. `applied` is an operational outcome, not a judgment
of legal correctness.

## Exact temporal result

For each non-retrospective unit, documentary visibility lag is
`d = later_snapshot_date - gold_effective_date`. Cases whose gold effective
date precedes Gazette publication are excluded as retrospective. Negative `d`
means the retained later snapshot still predates the effective date.

| Law | Input | Retrospective excluded | `d < 0` | `d = 0` | 1–7 | 8–30 | 31–180 | >180 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BGB | 265 | 1 | 1 | 223 | 36 | 1 | 3 | 0 |
| StGB | 279 | 0 | 21 | 178 | 57 | 21 | 2 | 0 |
| EStG | 951 | 87 | 16 | 334 | 273 | 218 | 22 | 1 |
| HGB | 367 | 1 | 2 | 242 | 90 | 23 | 9 | 0 |
| **Total** | **1,862** | **89** | **40** | **977** | **456** | **263** | **36** | **1** |

The six bins sum to 1,773 comparable units. Reproduce only this experiment with:

```bash
uv sync --frozen
uv run --frozen mv-law data verify
uv run --frozen mv-law lag --standalone \
  --config configs/reviewer.toml \
  --output runs/lag-only
uv run --frozen python scripts/verify_claims.py \
  --reference reference/paper_claims.json \
  --lag-output runs/lag-only/lag
```

The claim verifier first validates the completion marker, implementation
binding, CSV, and artifact hashes. It then exits nonzero on any supported
temporal-claim mismatch and explicitly leaves the historical application
claims unverified.

## Paid smoke and full run

Paid commands acquire a reviewer-supplied token through a hidden terminal
prompt. For unattended execution, set it only in the process environment:

```bash
read -rsp "DeepInfra token: " DEEPINFRA_TOKEN && echo
export DEEPINFRA_TOKEN
./scripts/reproduce.sh smoke runs/smoke
```

The smoke mode runs a live metadata/schema doctor and the smallest retained
window through application, sealing, scoring, and lag. It tests connectivity
and protocol execution, not model quality. A maintainer-side smoke on
2026-08-01 processed one two-unit StGB window in about 61 seconds using eight
calls and 38,653 tokens; both units ended `needs_review` and direct-key recall
was 0/3. That unbundled observation is an infrastructure indication, not an
expected scientific result.

No complete 149-window run under the shipped homogeneous profile has been
validated, so this artifact cannot responsibly state a full wall-time, request
count, token total, or cost. Provider pricing and quota are external and can
change. Review current DeepInfra pricing before authorizing the run; telemetry
under the output directory records actual calls and tokens.

The full wrapper requires a second explicit authorization guard and performs a
live doctor plus a separate smoke before starting all windows:

```bash
export MV_LAW_CONFIRM_FULL_RUN=YES
./scripts/reproduce.sh full runs/full
```

Equivalent direct command:

```bash
uv run --frozen mv-law reproduce \
  --config configs/reviewer.toml \
  --output runs/full \
  --confirm-full-run
```

If the process or network stops, rerun the identical command. Verified response
journals and completed windows are reused; transport and cancellation failures
remain retryable. A changed contract requires a fresh output directory.

Inspect progress without making provider calls:

```bash
uv run --frozen mv-law status --output runs/full
```

Run sealed downstream phases separately when necessary:

```bash
uv run --frozen mv-law score --config configs/reviewer.toml --output runs/full
uv run --frozen mv-law lag   --config configs/reviewer.toml --output runs/full
```

Without `--standalone`, lag and scoring refuse to open withheld inputs until
the application seal and current code/dependency contract verify.

## Output layout

```text
application/                            blind run, journals, checkpoints, seal
application/window_assignments.json     deterministic model/window assignment
application/run_contract.json           hashed experimental contract
application/telemetry/                  per-model calls, health, token usage
score/                                  legacy-v6 metrics and completion marker
lag/                                    CSV rows, six-bin summary, completion marker
```

Generated outputs are ignored by Git. Do not force-add credentials, journals,
telemetry, model responses, or run results to a release commit.

## Container

Build without secrets:

```bash
docker build -t mv-law-reviewer .
docker run --rm mv-law-reviewer --help
```

The Dockerfile pins `uv` to 0.9.0 and Python to the 3.12 image series, but its
base-image tags are not digest-pinned. CI rebuilds and tests their current
resolution; the container is therefore portable, not bit-for-bit immutable.

For a paid smoke, pass the token only at container start and mount output:

```bash
mkdir -p runs
docker run --rm -it \
  --user "$(id -u):$(id -g)" \
  -e DEEPINFRA_TOKEN \
  -v "$PWD/runs:/app/runs" \
  mv-law-reviewer smoke --config configs/reviewer.toml --output runs/smoke
```

## Licensing, provenance, and release limits

Application code is Apache-2.0. Original annotations and manifests are offered
under CC BY 4.0 field-by-field as described in `DATA_LICENSE.md`. XML snapshots,
Markdown amendment trees, and source-context fields in `data/application.json`
contain official German legal text from *Gesetze im Internet* and the
*Bundesgesetzblatt*; `THIRD_PARTY_NOTICES.md` records their provenance and the
narrow reuse bases for that bundled text. *Gesetze im Internet* expressly makes
German-language norms in all offered formats available for free use and reuse,
while section 5(1) UrhG excludes laws and ordinances from copyright protection.
The repository does not apply CC BY 4.0 to or purport to relicense official
text; the source notice also identifies material outside these bases.

Model use is governed by the reviewer's DeepInfra account, provider terms, and
the applicable Qwen model terms. No model weights or model-repository files are
bundled. The legal snapshots are documentary research inputs, not authoritative
current law, and neither operational application status nor target-key
agreement establishes legal correctness.

## Development and publication audit

```bash
uv run --frozen pytest -q -m "not live"
uv run --frozen ruff check \
  scripts tests/test_release_audit.py mv_law/repro \
  mv_law/llm/deepinfra.py mv_law/llm/provider.py
uv run --frozen ruff check --select E9,F63,F7,F82 mv_law tests scripts
uv run --frozen python scripts/release_audit.py --content-only
uv run --frozen python -m build
```

`--content-only` audits published tracked files and works in a reviewer clone
with a normal `origin`. Before publication, maintainers run the stricter audit
without that flag; it additionally requires exactly one local branch named
`main` and no configured remote. CI deliberately makes no paid API calls.

The source distribution contains code, locked dependencies, configs, reviewed
inputs, tests, reference claims, scripts, notices, and the container recipe.
The tagged GitHub release records the published commit, source archive, and
checksums. GitHub Actions independently exercises the checkout, extracted
source distribution, and container without making paid API calls.
