# Amazon Ergo: Trainium2 AgentX baseline (`c1–c32`)

- **Instance:** `trn2.48xlarge` (16 chips, 64 logical NeuronCores at LNC=2), Neuron SDK 2.33, vLLM 0.29.0, `VLLM_NEURON_ERGO_TKG_MODE=ctl`, 2026-12-05.
- **Engine:** our working `vllm-neuron` fork at `ef0e8a8` (not public): the Ergo code proposed in issue #7, now [`contrib/models/ergo/`](../../contrib/models/ergo/). Earlier versions of this file named `76c8ca7`, a later local commit; the server ran `ef0e8a8`.
- **Model:** `Amazon-FMR/Ergo` @ `746d7568105afa62f08e88f7632cef007897e1be` (MXFP4 routed experts converted to per-row FP8 at load and cached as per-rank shards; BF16 KV cache, `gpu_memory_utilization=0.86`, `3,162,620` tokens; real lossless output without speculation; standalone greedy parity verified in `HolboxAI/covex-trnrt` PR #4 @ `587f3a6`).
- **Client and data:** `agentx-harness 1.0.12` (`taskset -c 144-191`) on `semianalysis_cc_traces_weka_062126` with `--max-context-length 524288` and `POST /reset_prefix_cache` between concurrencies; scored with [`benchmarks/agentx/score.py`](../agentx/score.py) (`--chips 16`). Sanitized per-request records are in [`2026-12-05-ergo-agentx-baseline/`](2026-12-05-ergo-agentx-baseline/) and [`2026-12-05-ergo-agentx-baseline.json`](2026-12-05-ergo-agentx-baseline.json).
- **Server arguments:** `vllm serve /nvme/ergo --tokenizer /nvme/ergo-tok --served-model-name ergo --tensor-parallel-size 64 --decode-context-parallel-size 8 --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 --enable-chunked-prefill --enable-prefix-caching --kv-cache-dtype auto --gpu-memory-utilization 0.86 --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [1, 8, 16, 32], "decode_context_length_buckets": [65536, 262144], "kv_cache_overcommit": true}}' --port 8000`.

## Results

| Concurrency | Window (`s`) | **P90 `tok/s/u`** | ITL p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | E2E p50 / p90 (`s`) | Output `tok/s/chip` | Total `tok/s/chip` | Profiling OK / Err | Warmup OK / Err |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c1 | 3,606.0 | **13.967** | 30.31 / 71.598 | 1.51 / 4.08 | 11.45 / 74.81 | 1.685 | 366.0 | 141 / 1 | 0 / 11 |
| c4 | 3,534.3 | **11.475** | 73.29 / 87.144 | 1.86 / 5.75 | 23.03 / 210.66 | 2.898 | 599.1 | 179 / 0 | 19 / 25 |
| c8 | 3,595.5 | **4.336** | 166.87 / 230.627 | 1.49 / 5.49 | 37.86 / 213.53 | 3.349 | 716.6 | 385 / 0 | 46 / 42 |
| c16 | 3,552.4 | **0.965** | 351.46 / 1,036.497 | 8.52 / 63.32 | 109.54 / 538.72 | 1.476 | 367.6 | 209 / 0 | 69 / 110 |
| *c24 (incomplete)* | *238.2* | *5.690* | *121.02 / 175.736* | *5.70 / 37.83* | *42.68 / 120.89* | *1.964* | *663.2* | 33 / 0 | 100 / 167 |
| *c32 (incomplete)* | *241.1* | *1.901* | *419.63 / 525.999* | *94.66 / 160.81* | *173.44 / 206.45* | *0.300* | *116.4* | 8 / 0 | 117 / 238 |

## Limits

- `c24` (`238.2 s`) and `c32` (`241.1 s`) did not complete a 1-hour (`>= 3,500 s`) profiling window. Their uncapped warmups were long (`85m` and `3h17m`), but the windows ended early because of a scheduler livelock with `kv_cache_overcommit`: once the KV cache was full, a prompt that could not get blocks made every step schedule nothing (`c24`: 33 requests in the first 4 minutes, then 52 minutes with nothing scheduled). Full 1-hour reruns with the fix are in [`2026-12-06-ergo-agentx-c24-c32.md`](2026-12-06-ergo-agentx-c24-c32.md).
- `c1` had 1 profiling error (`InvalidInferenceResultError` on `profiling_index=0`, `381,374` input tokens); `c4, c8, c16` completed full 1-hour windows with `0` profiling errors.
