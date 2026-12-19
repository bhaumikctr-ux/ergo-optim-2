# Amazon Ergo on `trn2.48xlarge` — Turnkey Launch & Benchmark Recipes

Three production profiles for `Amazon-FMR/Ergo` (`ErgoForCausalLM`, `TP=64`, `LNC=2`):

1. **`run_accuracy_gate.sh`**: Runs offline unit tests + near-tie router checks, launches the 64-layer server, and runs GSM8K via `lm_eval` before any speed benchmark.
2. **`serve_inferencex_8k1k.sh`**: Tuned for `InferenceX 8K/1K` (`c1..c32`) with `r=1.25` geometric prefill buckets, `q=0.10` P90 stall-budget decode interleave (`m=9` decodes/chunk, capped to `2048` tokens/chunk under decode), SRPT + aging, equal-tail chunking, `ctl`/`hw2`, K3 mid-`T` Dense-4, K2 fused epilogue, K1 fused prologue/router, block-128 MoE CTE, local-shard router, and 1-per-8 KV-group prefill.
3. **`serve_agentx_longctx.sh`**: Tuned for `AgentX` (`256K`–`1M` context) with `TP=64`, `DCP=8`, `--block-size 32`, `--cp-kv-cache-interleave-size 32`, `--kv-cache-dtype auto` (BF16 KV), `--enable-prefix-caching`, `decode_context_length_buckets`, and optional zero-HBM N-gram speculative decoding (`ENABLE_NGRAM_SPEC=1`).

## Operational Notes

- **No hardcoded AWS IDs / buckets / credentials**: export `ERGO_MODEL_PATH` and optional `NVME_ROOT` (defaults to `/mnt/nvme` RAID0 for both `VLLM_CACHE_ROOT` and `VLLM_NEURON_ERGO_SHARD_CACHE`).
- **True per-core HBM telemetry**: all recipes spawn `/opt/aws/neuron/bin/neuron-monitor` into `${LOG_DIR}/neuron_monitor.jsonl` (never `sysfs`).
- **A/B Kill-Switches**: every optimization can be disabled individually via env vars (`=0` / `=256` / `=torch`), e.g. `VLLM_NEURON_ERGO_FUSED_EPILOGUE=0`, `VLLM_NEURON_ERGO_FUSED_ROUTER=0`, `VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK=256`, `VLLM_NEURON_ERGO_LOCAL_SHARD_ROUTER=0`, `VLLM_NEURON_ERGO_KV_GROUP_PREFILL=0`, `VLLM_NEURON_ERGO_PREFILL_A2A=0`, `VLLM_NEURON_ERGO_PROBABILISTIC_REJECTION_SAMPLER=0`.
