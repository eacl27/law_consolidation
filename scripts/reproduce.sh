#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf '%s\n' \
    "Usage: $0 offline [OUTPUT]" \
    "       $0 smoke  [OUTPUT]" \
    "       $0 full   [OUTPUT]" \
    "" \
    "offline: zero-cost integrity, tests, lint, numbers of the paper" \
    "smoke:   paid provider preflight plus the smallest retained window" \
    "full:    paid preflight, smoke, and all 149 retained windows" \
    "" \
    "The full mode also requires MV_LAW_CONFIRM_FULL_RUN=YES."
}

if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
  usage
  exit 0
fi
if (( $# > 2 )); then
  usage >&2
  exit 2
fi

mode=${1:-offline}
output=${2:-runs/${mode}}
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repository_root=$(CDPATH= cd -- "${script_dir}/.." && pwd)
cd "${repository_root}"

if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' "ERROR: uv is required: https://docs.astral.sh/uv/" >&2
  exit 2
fi

uv sync --frozen
uv run --frozen mv-law data verify

verify_claims() {
  uv run --frozen python scripts/verify_claims.py \
    --reference reference/paper_claims.json \
    --lag-output "$1/lag"
}

case "${mode}" in
  offline)
    uv run --frozen pytest -q -m "not live"
    uv run --frozen ruff check \
      scripts tests/test_release_audit.py tests/analysis analysis mv_law/repro \
      mv_law/llm/deepinfra.py mv_law/llm/provider.py
    uv run --frozen ruff check --select E9,F63,F7,F82 mv_law tests scripts experiments
    if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      uv run --frozen python scripts/release_audit.py --content-only
    fi
    uv run --frozen python -m analysis.paper --check
    # Timing table of release v1.0.0.
    uv run --frozen mv-law lag --standalone \
      --config configs/reviewer.toml \
      --output "${output}"
    verify_claims "${output}"
    ;;
  smoke)
    uv run --frozen mv-law doctor \
      --config configs/reviewer.toml \
      --output "${output}.doctor" \
      --live
    uv run --frozen mv-law smoke \
      --config configs/reviewer.toml \
      --output "${output}"
    uv run --frozen mv-law status --output "${output}"
    verify_claims "${output}"
    ;;
  full)
    if [[ ${MV_LAW_CONFIRM_FULL_RUN:-} != "YES" ]]; then
      printf '%s\n' \
        "ERROR: set MV_LAW_CONFIRM_FULL_RUN=YES to authorize the paid full run." \
        >&2
      exit 2
    fi
    uv run --frozen mv-law doctor \
      --config configs/reviewer.toml \
      --output "${output}.doctor" \
      --live
    uv run --frozen mv-law smoke \
      --config configs/reviewer.toml \
      --output "${output}.smoke"
    uv run --frozen mv-law reproduce \
      --config configs/reviewer.toml \
      --output "${output}" \
      --confirm-full-run
    uv run --frozen mv-law status --output "${output}"
    verify_claims "${output}"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
