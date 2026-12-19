#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Profile 3: AgentX Long-Context (256K-1M) Launch Recipe on a single trn2.48xlarge.
# Combines TP=64, DCP=8, BF16 KV (--kv-cache-dtype auto), hybrid Global+SWA prefix caching,
# decode_context_length_buckets, stall-budget interleave, and optional N-gram spec decode.
set -euo pipefail

: "${ERGO_MODEL_PATH:?Set ERGO_MODEL_PATH to the local Amazon-FMR/Ergo checkpoint directory}"
NVME_ROOT="${NVME_ROOT:-/mnt/nvme}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${NVME_ROOT}/vllm_cache}"
export VLLM_NEURON_ERGO_SHARD_CACHE="${VLLM_NEURON_ERGO_SHARD_CACHE:-${NVME_ROOT}/ergo_shards}"
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"   # 262144, 524288, or 1048576
ENABLE_NGRAM_SPEC="${ENABLE_NGRAM_SPEC:-0}"
LOG_DIR="${LOG_DIR:-${NVME_ROOT}/logs/agentx_${MAX_MODEL_LEN}}"
mkdir -p "${VLLM_CACHE_ROOT}" "${VLLM_NEURON_ERGO_SHARD_CACHE}" "${LOG_DIR}"

export VLLM_NEURON_ERGO_TKG_DGE="${VLLM_NEURON_ERGO_TKG_DGE:-hw2}"
export VLLM_NEURON_ERGO_TKG_NBUF="${VLLM_NEURON_ERGO_TKG_NBUF:-6}"
export VLLM_NEURON_ERGO_DENSE4_MIN_T="${VLLM_NEURON_ERGO_DENSE4_MIN_T:-33}"
export VLLM_NEURON_ERGO_FUSED_EPILOGUE="${VLLM_NEURON_ERGO_FUSED_EPILOGUE:-1}"
export VLLM_NEURON_ERGO_FUSED_ROUTER="${VLLM_NEURON_ERGO_FUSED_ROUTER:-1}"
export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="${VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK:-auto}"
export VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER="${VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER:-1}"
export VLLM_NEURON_ERGO_KV_GROUP_PREFILL="${VLLM_NEURON_ERGO_KV_GROUP_PREFILL:-1}"
export VLLM_NEURON_ERGO_A2A_MAX_MB="${VLLM_NEURON_ERGO_A2A_MAX_MB:-16}"
export VLLM_NEURON_ERGO_PROBABILISTIC_REJECTION_SAMPLER="${VLLM_NEURON_ERGO_PROBABILISTIC_REJECTION_SAMPLER:-1}"

# True per-core HBM telemetry via neuron-monitor
if [[ -x /opt/aws/neuron/bin/neuron-monitor ]]; then
    /opt/aws/neuron/bin/neuron-monitor -c /opt/aws/neuron/bin/neuron-monitor-default.conf \
        > "${LOG_DIR}/neuron_monitor.jsonl" 2>&1 &
    MON_PID=$!
    trap 'kill ${MON_PID} 2>/dev/null || true' EXIT
fi

# Decode context-length buckets (strictly < MAX_MODEL_LEN, multiples of 128)
if [[ "${MAX_MODEL_LEN}" -ge 524288 ]]; then
    CTX_BUCKETS="[8192, 32768, 65536, 131072, 262144]"
else
    CTX_BUCKETS="[8192, 32768, 65536, 131072]"
fi

NEURON_CFG="{
  \"neuron_config\": {
    \"num_seqs_buckets\": [1, 2, 4, 8, 16, 32],
    \"num_batched_tokens_bucket_ratio\": 1.25,
    \"kv_segment_size_buckets\": [4096, 8192],
    \"decode_context_length_buckets\": ${CTX_BUCKETS},
    \"prefill_stall_target_quantile\": 0.10,
    \"prefill_max_chunk_tokens_under_decode\": 4096,
    \"enable_srpt_prefill\": true,
    \"enable_equal_tail_chunking\": true,
    \"on_device_sampling_config\": {\"all_greedy\": false, \"max_top_k\": 256}
  }
}"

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
    --enable-prefix-caching \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --dtype bfloat16 \
    --additional-config "${NEURON_CFG}" \
    "${EXTRA_ARGS[@]}"
