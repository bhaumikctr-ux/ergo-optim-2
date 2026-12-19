#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Opt 12: Amazon Ergo 1P1D Disaggregated Serving — Prefill Producer Node (trn2.48xlarge).
# Uses kv_producer role, apply_prefill_dcp=true, large prefill chunks, and
# VLLM_NEURON_SKIP_DECODE_WARMUP=1. Transfers hybrid (16 DCP-sharded global +
# 48 replicated SWA) KV caches to consumer via NeuronNixlConnector.
set -euo pipefail

: "${ERGO_MODEL_PATH:?Set ERGO_MODEL_PATH to the local Amazon-FMR/Ergo checkpoint directory}"
NVME_ROOT="${NVME_ROOT:-/mnt/nvme}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${NVME_ROOT}/vllm_cache_producer}"
export VLLM_NEURON_ERGO_SHARD_CACHE="${VLLM_NEURON_ERGO_SHARD_CACHE:-${NVME_ROOT}/ergo_shards}"
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
export VLLM_NEURON_SKIP_DECODE_WARMUP=1
export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="${VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK:-auto}"
export VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER=1
export VLLM_NEURON_ERGO_KV_GROUP_PREFILL=1
export VLLM_NEURON_ERGO_A2A_MAX_MB=16
export VLLM_NEURON_ERGO_BF16_EMBED=1

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8100}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
mkdir -p "${VLLM_CACHE_ROOT}" "${VLLM_NEURON_ERGO_SHARD_CACHE}"

KV_TRANSFER_CFG='{"kv_connector": "NeuronNixlConnector", "kv_role": "kv_producer"}'
NEURON_CFG='{
  "neuron_config": {
    "num_batched_tokens_bucket_ratio": 1.25,
    "kv_segment_size_buckets": [4096, 8192],
    "apply_prefill_dcp": true
  }
}'

exec vllm serve "${ERGO_MODEL_PATH}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tensor-parallel-size 64 \
    --decode-context-parallel-size 8 \
    --block-size 32 \
    --cp-kv-cache-interleave-size 32 \
    --kv-cache-dtype auto \
    --enable-prefix-caching \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs 16 \
    --max-num-batched-tokens 8192 \
    --dtype bfloat16 \
    --kv-transfer-config "${KV_TRANSFER_CFG}" \
    --additional-config "${NEURON_CFG}"
