#!/usr/bin/env bash
# Start one vLLM server for Gemma 4 26B-A4B (revision 4d7ae498) on two GPUs with tensor parallelism.
# Usage: serve_gemma.sh <gpu list, e.g. 0,1> <port> <folder with the weights>
# The run used vLLM 0.32.0 on two A40 GPUs. The server disallows whitespace between the JSON tokens of an answer.
set -euo pipefail
gpus=${1:?gpu list}; port=${2:?port}; weights=${3:?folder with the weights}
CUDA_VISIBLE_DEVICES="${gpus}" exec vllm serve "${weights}" \
  --served-model-name google/gemma-4-26B-A4B-it --host 127.0.0.1 --port "${port}" \
  --tensor-parallel-size 2 --pipeline-parallel-size 1 --max-model-len 262144 --max-num-seqs 8 \
  --max-num-batched-tokens 8192 --enable-chunked-prefill --enable-prefix-caching \
  --gpu-memory-utilization 0.92 --dtype bfloat16 --kv-cache-dtype auto \
  --reasoning-parser gemma4 --language-model-only --generation-config vllm \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}' --attention-backend TRITON_ATTN
