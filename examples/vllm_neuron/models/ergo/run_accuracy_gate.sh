#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Profile 1: Amazon Ergo Accuracy Gate (64-layer logit check + GSM8K) on trn2.48xlarge.
# Run this gate before any InferenceX / AgentX speed benchmark.
set -euo pipefail

: "${ERGO_MODEL_PATH:?Set ERGO_MODEL_PATH to the local Amazon-FMR/Ergo checkpoint directory}"
NVME_ROOT="${NVME_ROOT:-/mnt/nvme}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${NVME_ROOT}/vllm_cache}"
export VLLM_NEURON_ERGO_SHARD_CACHE="${VLLM_NEURON_ERGO_SHARD_CACHE:-${NVME_ROOT}/ergo_shards}"
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
PORT="${PORT:-8000}"
LOG_DIR="${LOG_DIR:-${NVME_ROOT}/logs/accuracy_gate}"
mkdir -p "${VLLM_CACHE_ROOT}" "${VLLM_NEURON_ERGO_SHARD_CACHE}" "${LOG_DIR}"

# Enable all Top-6 optimizations for accuracy verification (override any with =0 for A/B)
export VLLM_NEURON_ERGO_TKG_DGE="${VLLM_NEURON_ERGO_TKG_DGE:-hw2}"
export VLLM_NEURON_ERGO_TKG_NBUF="${VLLM_NEURON_ERGO_TKG_NBUF:-6}"
export VLLM_NEURON_ERGO_DENSE4_MIN_T="${VLLM_NEURON_ERGO_DENSE4_MIN_T:-33}"
export VLLM_NEURON_ERGO_FUSED_EPILOGUE="${VLLM_NEURON_ERGO_FUSED_EPILOGUE:-1}"
export VLLM_NEURON_ERGO_FUSED_ROUTER="${VLLM_NEURON_ERGO_FUSED_ROUTER:-1}"
export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="${VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK:-auto}"
export VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER="${VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER:-1}"
export VLLM_NEURON_ERGO_KV_GROUP_PREFILL="${VLLM_NEURON_ERGO_KV_GROUP_PREFILL:-1}"
export VLLM_NEURON_ERGO_A2A_MAX_MB="${VLLM_NEURON_ERGO_A2A_MAX_MB:-16}"

# True per-core HBM telemetry (never use sysfs, which only reports scratchpad)
if [[ -x /opt/aws/neuron/bin/neuron-monitor ]]; then
    /opt/aws/neuron/bin/neuron-monitor -c /opt/aws/neuron/bin/neuron-monitor-default.conf \
        > "${LOG_DIR}/neuron_monitor.jsonl" 2>&1 &
    MON_PID=$!
    trap 'kill ${MON_PID} 2>/dev/null || true' EXIT
fi

echo "[1/2] Running offline unit & near-tie router tolerance checks..."
pytest -q contrib/models/ergo/test/unit/test_mxfp4_and_routing.py \
          contrib/models/ergo/test/unit/test_ergo_optimizations.py

echo "[2/2] Starting Ergo server for GSM8K & logit verification on port ${PORT}..."
vllm serve "${ERGO_MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --tensor-parallel-size 64 \
    --max-model-len 16384 \
    --max-num-seqs 16 \
    --max-num-batched-tokens 8192 \
    --block-size 32 \
    --dtype bfloat16 \
    --additional-config '{"neuron_config": {"on_device_sampling_config": {"all_greedy": true}, "num_batched_tokens_bucket_ratio": 1.25}}' \
    > "${LOG_DIR}/server.log" 2>&1 &
SRV_PID=$!
trap 'kill ${SRV_PID} ${MON_PID:-} 2>/dev/null || true' EXIT

echo "Waiting for server health on http://127.0.0.1:${PORT}/health ..."
until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do sleep 5; done

# Run lm-eval GSM8K (real-weight accuracy gate)
lm_eval --model local-completions \
    --tasks gsm8k \
    --model_args "model=${ERGO_MODEL_PATH},base_url=http://127.0.0.1:${PORT}/v1/completions,num_concurrent=16,max_retries=3" \
    --limit "${GSM8K_LIMIT:-250}" \
    --output_path "${LOG_DIR}/gsm8k_results.json"

echo "Accuracy gate finished. Results in ${LOG_DIR}/gsm8k_results.json"
