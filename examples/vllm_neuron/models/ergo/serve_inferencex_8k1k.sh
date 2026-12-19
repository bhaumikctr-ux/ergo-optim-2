#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Profile 2: InferenceX 8K/1K (c1..c32) P90 Latency & tokens/$ Launch Recipe on trn2.48xlarge.
# Uses NVMe RAID0 for compile + 64-rank FP8 shard cache, r=1.25 prefill buckets,
# q=0.10 P90 stall-budget decode-interleave, ctl/hw2 + K3 + K2 + K1 + block-128 CTE.
set -euo pipefail

: "${ERGO_MODEL_PATH:?Set ERGO_MODEL_PATH to the local Amazon-FMR/Ergo checkpoint directory}"
NVME_ROOT="${NVME_ROOT:-/mnt/nvme}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${NVME_ROOT}/vllm_cache}"
export VLLM_NEURON_ERGO_SHARD_CACHE="${VLLM_NEURON_ERGO_SHARD_CACHE:-${NVME_ROOT}/ergo_shards}"
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
LOG_DIR="${LOG_DIR:-${NVME_ROOT}/logs/inferencex_8k1k}"
mkdir -p "${VLLM_CACHE_ROOT}" "${VLLM_NEURON_ERGO_SHARD_CACHE}" "${LOG_DIR}"

# Top-6 Ergo optimizations (all have =0 kill-switches for A/B benchmarking)
export VLLM_NEURON_ERGO_TKG_DGE="${VLLM_NEURON_ERGO_TKG_DGE:-hw2}"
export VLLM_NEURON_ERGO_TKG_NBUF="${VLLM_NEURON_ERGO_TKG_NBUF:-6}"
export VLLM_NEURON_ERGO_DENSE4_MIN_T="${VLLM_NEURON_ERGO_DENSE4_MIN_T:-33}"
export VLLM_NEURON_ERGO_DENSE4_UP_FP8="${VLLM_NEURON_ERGO_DENSE4_UP_FP8:-0}"
export VLLM_NEURON_ERGO_FUSED_EPILOGUE="${VLLM_NEURON_ERGO_FUSED_EPILOGUE:-1}"
export VLLM_NEURON_ERGO_FUSED_ROUTER="${VLLM_NEURON_ERGO_FUSED_ROUTER:-1}"
export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="${VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK:-auto}"
export VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER="${VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER:-1}"
export VLLM_NEURON_ERGO_KV_GROUP_PREFILL="${VLLM_NEURON_ERGO_KV_GROUP_PREFILL:-1}"
export VLLM_NEURON_ERGO_PREFILL_A2A="${VLLM_NEURON_ERGO_PREFILL_A2A:-0}"
export VLLM_NEURON_ERGO_A2A_MAX_MB="${VLLM_NEURON_ERGO_A2A_MAX_MB:-16}"

# True per-core HBM telemetry via neuron-monitor
if [[ -x /opt/aws/neuron/bin/neuron-monitor ]]; then
    /opt/aws/neuron/bin/neuron-monitor -c /opt/aws/neuron/bin/neuron-monitor-default.conf \
        > "${LOG_DIR}/neuron_monitor.jsonl" 2>&1 &
    MON_PID=$!
    trap 'kill ${MON_PID} 2>/dev/null || true' EXIT
fi

NEURON_CFG='{
  "neuron_config": {
    "num_seqs_buckets": [1, 2, 4, 8, 12, 16, 24, 32],
    "num_batched_tokens_bucket_ratio": 1.25,
    "kv_segment_size_buckets": [2048, 4096, 8192],
    "prefill_stall_target_quantile": 0.10,
    "prefill_max_chunk_tokens_under_decode": 2048,
    "enable_srpt_prefill": true,
    "srpt_max_deferrals": 16,
    "enable_equal_tail_chunking": true,
    "on_device_sampling_config": {"all_greedy": false, "max_top_k": 256}
  }
}'

exec vllm serve "${ERGO_MODEL_PATH}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tensor-parallel-size 64 \
    --max-model-len 16384 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --block-size 32 \
    --kv-cache-dtype auto \
    --enable-prefix-caching \
    --dtype bfloat16 \
    --additional-config "${NEURON_CFG}"
