# Amazon Ergo: decode batch buckets 2 and 4 (AgentX `c1`, `c4`)

- **Change:** the serving recipe only. `num_seqs_buckets` goes from `[1, 8, 16, 32]` to `[1, 2, 4, 8, 16, 32]` in
  [`contrib/models/ergo/README.md`](../../contrib/models/ergo/README.md). A decode step runs in the smallest graph
  that holds its running requests, so 2 requests now use a batch-2 graph and 3 or 4 use a batch-4 graph, instead of
  batch 8. No engine code changes.
- **Engine:** this repo's `main` at `96f0d9e` with `contrib/models/ergo` installed (`pip install -e`); vllm-neuron
  0.29.0.1.2.0, vLLM 0.29.0, neuronx-cc 2.28.7631.0, nki 0.7.0, torch 2.13.0; Neuron DLAMI `ami-0a26df1b2cb2612ec`
  (SDK 2.33.1).
- **Instance:** `trn2.48xlarge` (16 chips, 64 logical NeuronCores at LNC=2), `TP=64, DCP=8`.
- **Model:** `Amazon-FMR/Ergo` @ `746d7568105afa62f08e88f7632cef007897e1be` (MXFP4 routed experts converted to
  per-row FP8 at load; BF16 KV cache, `gpu_memory_utilization=0.86`, KV pool 3,162,620 tokens).
- **Client and data:** `agentx-harness 1.0.12` (`taskset -c 144-191`) on `semianalysis_cc_traces_weka_062126` with
  `--max-context-length 524288`, the harness's default warmup (as on 2026-12-05), and `POST /reset_prefix_cache`
  before each point. Scored with [`benchmarks/agentx/score.py`](../agentx/score.py) (`--chips 16`), which reproduces
  the numbers below from the sanitized records in [`2026-12-10-ergo-decode-buckets/`](2026-12-10-ergo-decode-buckets/).
- **Server arguments:** `vllm serve /nvme/ergo --tokenizer /nvme/ergo-tok --served-model-name ergo --tensor-parallel-size 64 --decode-context-parallel-size 8 --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 --enable-chunked-prefill --enable-prefix-caching --kv-cache-dtype auto --gpu-memory-utilization 0.86 --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [1, 2, 4, 8, 16, 32], "decode_context_length_buckets": [65536, 262144], "kv_cache_overcommit": true}}' --port 8000`.
- **Baseline:** the published 2026-12-05 points ([`2026-12-05-ergo-agentx-baseline.md`](2026-12-05-ergo-agentx-baseline.md)),
  with the same arguments except `num_seqs_buckets`. This is **not a same-instance A/B**. The baseline ran on another
  box of the same type and AMI, on the fork `ef0e8a8` that became `contrib/models/ergo`. The KV pool, dataset, harness
  and warmup are the same. Requests that ran alone have the same step time in both runs (below), so the code
  difference does not touch the path this change affects.

## Results

| Point | Build | Window (`s`) | **P90 `tok/s/u`** | ITL p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | E2E p50 / p90 (`s`) | Output `tok/s/chip` | Total `tok/s/chip` | Profiling OK / Err | Warmup OK / Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c1 | 2026-12-05, `[1, 8, 16, 32]` | 3,606.0 | 13.967 | 30.31 / 71.598 | 1.51 / 4.08 | 11.45 / 74.81 | 1.685 | 366.0 | 141 / 1 | 0 / 11 |
| c1 | this PR, `[1, 2, 4, 8, 16, 32]` | 3,603.3 | **19.871** | 30.67 / 50.324 | 1.36 / 3.91 | 8.28 / 60.89 | 1.729 | 387.7 | 160 / 1 | 0 / 11 |
| c4 | 2026-12-05, `[1, 8, 16, 32]` | 3,534.3 | 11.475 | 73.29 / 87.144 | 1.86 / 5.75 | 23.03 / 210.66 | 2.898 | 599.1 | 179 / 0 | 19 / 25 |
| c4 | this PR, `[1, 2, 4, 8, 16, 32]` | 3,595.3 | **12.764** | 53.17 / 78.344 | 1.86 / 6.54 | 17.28 / 209.52 | 3.202 | 637.6 | 195 / 1 | 18 / 26 |

- **P90 interactivity: `c1` +42.3 %, `c4` +11.2 %.** For scale, resampling the 2026-12-05 requests (5,000
  bootstrap resamples, 90 % band) moves P90 by ±3 % at `c1` and −5 / +7 % at `c4`.
- **Total tokens per dollar** (millions, *derived*, SemiAnalysis TCO `$0.58/chip-hr`): `c1` 2.272 → 2.406, `c4`
  3.719 → 3.957 (+6 % each). At AWS Capacity Block `$2.235/chip-hr`: 0.590 → 0.625 and 0.965 → 1.027. Not tested for
  significance: total tokens are ~99.5 % input tokens and depend on which requests fit in the hour (the faster
  runs served 19 and 16 more requests).

## Why it helps

At `c1` the main agent's subagents run beside it, so 28 % (2026-12-05) to 34 % (this run) of requests share decode
steps with another request. Per-request ITL, split by whether the request overlapped another one (reproducible from
the sanitized records):

| `c1` requests | 2026-12-05 n | ITL p50 / p90 | This PR n | ITL p50 / p90 |
|---|---:|---:|---:|---:|
| Alone (batch-1 graph both runs) | 101 | 29.8 / 30.5 ms | 105 | 30.1 / 30.8 ms |
| Overlapping another request | 40 | 70.1 / 89.3 ms | 55 | 43.9 / 66.4 ms |

Step time by how many requests were decoding at once. This is the median gap between streamed chunks, leaving out
gaps during another request's prefill. It comes from the harness's per-chunk timings in the raw records, which the
sanitized files leave out:

| Decoding at once | `c1` 2026-12-05 | `c1` this PR | `c4` 2026-12-05 | `c4` this PR |
|---|---:|---:|---:|---:|
| 1 | 30.2 ms | 30.7 ms | 30.5 ms | 30.6 ms |
| 2 | 64.4 ms (batch 8) | **38.4 ms** (batch 2) | 68.9 ms | **39.5 ms** |
| 3 | 66.7 ms (batch 8) | **50.0 ms** (batch 4) | 70.6 ms | **52.0 ms** |
| 4 | 68.0 ms (batch 8) | **51.3 ms** (batch 4) | 72.6 ms | **53.8 ms** |
| 5–8 | – | – | 74.0–77.7 ms (batch 8) | 74.4–78.2 ms (batch 8) |

- Each slot of a decode graph costs about 4–7 ms of step time whether a request fills it or not. Each extra real
  request in the same graph adds only about 1–2 ms.
- At `c1`, 73 % of the multi-request steps had 3–4 requests, so P90 moved mostly through the batch-4 graph.
- At `c4`, the slowest tenth of requests spend their steps with 5–8 requests decoding. Those still run in the batch-8
  graph, so P90 gains less than the median (ITL p50 −27 %).

## Accuracy

- **GSM8K** (reasoning off, all 1,319, same suite as the Ergo README): 1,238 (93.86 %) with the 2026-12-09 recipe,
  **1,240 (94.01 %)** with this one. 0 questions lost and 2 gained; 1,202 answers have identical text. GSM8K runs
  mostly at batch 16–32, so it checks that nothing else moved.
- **Small batches**, the graphs this change adds: 32 GSM8K prompts, first one at a time, then 2 at a time, then 4
  at a time.
  - The one-at-a-time answers are identical to 2026-12-09 on 32 / 32.
  - The batch-2 and batch-4 answers each match the one-at-a-time text on 11 / 32. The batch-32 graph matched on
    12 / 32 on 2026-12-09, so this is the usual greedy float drift. There were no errors.
  - Correct answers: 24 one at a time, 22 at batch 2, 21 at batch 4. The 2026-12-09 batch-32 run had 22.

## Costs and limits

- **Cold start:** 4,704 s instead of 3,471 s (+1,233 s). The extra time is compiling 4 more decode graphs: 2 batch
  sizes × 2 context buckets. The KV pool is unchanged at 3,162,620 tokens, so the graphs cost no HBM. Compile-cache
  warm starts still compile for most of their time; the warm cost of these graphs was not measured.
- **TTFT is higher at `c4`:**
  - TTFT p90 is 5.75 → 6.54 s (+14 %). On the 179 requests both runs served, p90 is 5.75 → 6.41 s and p50 is
    1.86 → 1.90 s.
  - At `c1`, on the 141 shared requests, TTFT p50 is 1.51 → 1.59 s and p90 is unchanged.
  - The cause is not established. The change only touches decode steps. One guess: faster decodes bring the next
    turns sooner, so more prefills queue at once (total `tok/s/chip` +6 %).
  - This exceeds the 2 % no-regression rule of `CONTRIBUTING-COVEX.md` for that metric.
- **ITL p50 at `c1`:** 30.31 → 30.67 ms (+1.2 %).
- **One run per side**, not the median of 3, and not a same-instance A/B (see Baseline).
- **`c8`–`c32` were not rerun.** With 5 or more requests in flight they use the same graphs as before, and the KV pool
  is unchanged, so they should not move.
- **Profiling errors:** one per point, both on the same 381,374-token request (`InvalidInferenceResultError`, no
  content returned). It is the same failure as in the 2026-12-05 `c1` baseline. The 2026-12-05 `c4` window ended
  before that request. Warmup errors (11 and 26) are the harness's warmup requests with no content; they are outside
  the score.
