#!/usr/bin/env bash
# Qwen3-ASR-1.7B as two TP4 replicas on one Trainium2 chip pair, behind a round-robin proxy on one port.
# Engine code and per-replica settings are stock vllm-neuron; only the layout differs from one TP8 server.
# Results: benchmarks/results/2026-11-28-qwen3-asr-1.7b-two-tp4-replicas.md
#
# Usage: serve.sh <MODEL_DIR> [PORT=8000]
#   FIRST_CORE  first logical NeuronCore of the pair (default 0; replicas use FIRST_CORE+0..3 and +4..7)
#   CPUS_R0 / CPUS_R1  host CPU ranges for taskset (defaults to 0-11 and 12-23 when FIRST_CORE=0, >=24 CPUs,
#                      and taskset exist; pass explicit disjoint ranges for non-zero FIRST_CORE / concurrent
#                      launches, or CPUS_R0="" CPUS_R1="" to disable pinning)
#   PROXY_HOST  bind address for rr_proxy.py (default 127.0.0.1, local-only; set 0.0.0.0 for remote access)
# The replicas listen on PORT+1000 and PORT+2000. Stop with Ctrl-C or SIGTERM.
set -euo pipefail
MODEL_DIR=$1; PORT=${2:-8000}; FIRST_CORE=${FIRST_CORE:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_LIBTORCH_COMPILATION_TIMEOUT=1800 NEURON_SKIP_EFA_AFFINITY=1

if [ "$FIRST_CORE" -eq 0 ] && [ -z "${CPUS_R0+x}" ] && [ -z "${CPUS_R1+x}" ] && command -v taskset >/dev/null 2>&1; then
  if [ "$(nproc 2>/dev/null || echo 0)" -ge 24 ]; then
    CPUS_R0=0-11
    CPUS_R1=12-23
  fi
fi

CFG='{
  "neuron_config": {
    "quantization": "bf16",
    "num_batched_tokens_buckets": [128, 256, 512, 1024],
    "num_seqs_buckets": [1, 2, 4, 8, 16],
    "on_device_sampling_config": {"all_greedy": true}
  },
  "encoder_neuron_config": {
    "num_encoder_input_buckets": [4],
    "encoder_attention_block_size": 128,
    "encoder_cache_num_blocks": 64,
    "dp_size": 4
  }
}'

pids=()
trap 'kill "${pids[@]}" 2>/dev/null; wait' EXIT INT TERM

replica() {  # <index> <port> <cpus>
  local first=$((FIRST_CORE + $1 * 4)) pin=()
  [ -n "$3" ] && pin=(taskset -c "$3")
  NEURON_VISIBLE_DEVICES="$first-$((first + 3))" ${pin[@]+"${pin[@]}"} vllm serve "$MODEL_DIR" \
    --served-model-name qwen3-asr-1.7b --dtype bfloat16 \
    --tensor-parallel-size 4 --max-model-len 1024 \
    --max-num-seqs 16 --max-num-batched-tokens 1024 \
    --limit-mm-per-prompt '{"audio": 1}' --no-enable-prefix-caching --mm-processor-cache-gb 0 \
    --port "$2" --additional-config "$CFG" &
  pids+=($!)
}

replica 0 $((PORT + 1000)) "${CPUS_R0:-}"
replica 1 $((PORT + 2000)) "${CPUS_R1:-}"
python3 "$HERE/rr_proxy.py" "$PORT" $((PORT + 1000)) $((PORT + 2000)) & pids+=($!)
# If any replica or the proxy exits, stop everything rather than serve from one replica.
while :; do
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || { echo "process $p exited; stopping" >&2; exit 1; }; done
  sleep 1
done
