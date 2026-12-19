#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Opt 12: Amazon Ergo 1P1D Disaggregated Serving — Decode Consumer Node (trn2.48xlarge).
# Uses kv_consumer role, VLLM_NEURON_SKIP_PREFILL_WARMUP=1, DCP=8, BF16 KV (--kv-cache-dtype auto),
# decode_context_length_buckets, and optional N-gram speculation (P99 ITL == P50 ITL).
set -euo pipefail

: "${ERGO_MODEL_PATH:?Set ERGO_MODEL_PATH to the local Amazon-FMR/Ergo checkpoint directory}"
NVME_ROOT="${NVME_ROOT:-/mnt/nvme}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${NVME_ROOT}/vllm_cache_consumer}"
export VLLM_NEURON_ERGO_SHARD_CACHE="${VLLM_NEURON_ERGO_SHARD_CACHE:-${NVME_ROOT}/ergo_shards}"
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
export VLLM_NEURON_SKIP_PREFILL_WARMUP=1
export VLLM_NEURON_ERGO_TKG_DGE=hw2
export VLLM_NEURON_ERGO_FUSED_EPILOGUE=1
export VLLM_NEURON_ERGO_FUSED_ROUTER=1
export VLLM_NEURON_ERGO_TAIL_KERNEL=1
export VLLM_NEURON_ERGO_BF16_EMBED=1
export VLLM_NEURON_ERGO_PROBABILISTIC_REJECTION_SAMPLER=1

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8200}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
ENABLE_NGRAM_SPEC="${ENABLE_NGRAM_SPEC:-1}"
mkdir -p "${VLLM_CACHE_ROOT}" "${VLLM_NEURON_ERGO_SHARD_CACHE}"

KV_TRANSFER_CFG='{"kv_connector": "NeuronNixlConnector", "kv_role": "kv_consumer"}'
NEURON_CFG='{
  "neuron_config": {
    "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
    "decode_context_length_buckets": [8192, 32768, 65536, 131072],
    "on_device_sampling_config": {"all_greedy": false, "max_top_k": 256}
  }
}'

EXTRA_ARGS=()
if [[ "${ENABLE_NGRAM_SPEC}" == "1" ]]; then
    EXTRA_ARGS+=(--speculative-config '{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 4, "prompt_lookup_min": 2}')
fi

exec vllm serve "${ERGO_MODEL_PATH}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tensor-parallel-size 64 \
    --decode-context-parallel-size 8 \
    --block-size 32 \
    --cp-kv-cache-interleave-size 32 \
    --kv-cache-dtype auto \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --dtype bfloat16 \
    --kv-transfer-config "${KV_TRANSFER_CFG}" \
    --additional-config "${NEURON_CFG}" \
    "${EXTRA_ARGS[@]}"
