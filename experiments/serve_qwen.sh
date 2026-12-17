#!/usr/bin/env bash
# Start one vLLM server for Qwen3.6-35B-A3B-FP8 (revision 95a723d0) on one GPU.
# Usage: serve_qwen.sh <gpu index> <port> <folder with the weights> [a40]
# The server disallows whitespace between the JSON tokens of an answer, as in every run that the paper reports.
# ALLOW_WHITESPACE=1 gives the server of the runs in results/whitespace_allowed, which the paper does not report.
# The runs used vLLM 0.19.0 on H200 GPUs with FP8 computed natively and CUDA graphs.
# With "a40" the script uses the flags of the run on A40 GPUs, run 4 of results/whitespace_allowed (no CUDA graphs, at most two sequences).
set -euo pipefail
gpu=${1:?gpu index}; port=${2:?port}; weights=${3:?folder with the weights}; kind=${4:-h200}
flags=(--served-model-name Qwen/Qwen3.6-35B-A3B-FP8 --host 127.0.0.1 --port "${port}"
       --tensor-parallel-size 1 --pipeline-parallel-size 1 --max-model-len 262144 --max-num-batched-tokens 8192
       --enable-chunked-prefill --enable-prefix-caching --dtype bfloat16 --kv-cache-dtype auto --quantization fp8
       --reasoning-parser qwen3 --language-model-only --trust-remote-code --generation-config vllm)
if [[ "${kind}" == a40 ]]; then
  flags+=(--gpu-memory-utilization 0.95 --enforce-eager --max-num-seqs "${MAX_NUM_SEQS:-2}")
else
  # 16 sequences in the reported runs.
  flags+=(--gpu-memory-utilization 0.90 --max-num-seqs "${MAX_NUM_SEQS:-16}")
fi
if [[ "${ALLOW_WHITESPACE:-0}" != 1 ]]; then
  flags+=(--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}')
fi
CUDA_VISIBLE_DEVICES="${gpu}" exec vllm serve "${weights}" "${flags[@]}"
