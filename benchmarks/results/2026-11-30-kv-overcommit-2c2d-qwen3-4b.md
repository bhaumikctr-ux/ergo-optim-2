# KV-cache overcommit + finer buckets (2c + 2d): Qwen3-4B on Trn2

- **Change:** `kv_cache_overcommit=true` (lift the hidden ~5-request KV concurrency
  ceiling via recompute preemption) plus `num_batched_tokens_bucket_step=256`
  (linear prefill buckets to cut padding waste). Both are opt-in config flags.
- **Baseline:** the same fork code with both flags off (default vllm-neuron path).
- **Base commit:** `git rev-parse` at measurement time was the
  `inference_optimisation` branch (2c + 2d applied); A/B is flag-off vs flag-on at
  one commit.
- **Instance:** trn2.48xlarge, Neuron SDK 2.33.x, BF16, TP=1, `max_model_len=8192`,
  `max_num_seqs=32`.
- **Workload:** llmbench (HolboxAI/llmbench), Qwen3-4B, fixed payload, 128 output
  tokens, prompt lengths 256/768/1024/1536, 20 requests per cell after 3 warm-up.

## Results

Output tok/s and TTFT p50 (s). Baseline = flags off, this PR = flags on.

| Metric | Concurrency | Baseline | This PR | Change |
|---|---|---|---|---|
| Output tok/s (prompt 256) | 16 | 106.0 | 178.3 | +68.2% |
| Output tok/s (prompt 256) | 32 | 106.0 | 167.2 | +57.7% |
| Output tok/s (prompt 256) | 4 | 112.4 | 119.5 | +6.3% |
| TTFT p50 s (prompt 256) | 16 | 9.824 | 1.222 | −87.6% (8.0×) |
| TTFT p50 s (prompt 256) | 32 | 9.820 | 1.959 | −80.1% (5.0×) |
| TTFT p50 s (prompt 256) | 4 | 0.643 | 0.474 | −26.3% |
| Output tok/s (prompt 1536) | 16 | 106.0 | 178.2 | +68.2% |
| Output tok/s (prompt 1024) | 32 | 105.9 | 167.0 | +57.6% |

- The gain is at concurrency ≥ 8, where the default scheduler throttled KV to ~5
  concurrent requests. Concurrency 1 is unchanged (46.1 tok/s both sides).
- ITL p50 is unchanged at concurrency ≤ 4 (0.0192 s) and grows only at high
  concurrency (0.0558 s at c16 vs 0.0376 s baseline), the expected price of
  overcommit-driven preemption.

## Limits

- Single pass, 20 requests per cell (not the full 3-repeat protocol). Numbers are
  raw llmbench output; see `../../benchmark_results.csv` / `.json` for the full grid.
- Qwen3-4B, TP=1 only. The FP8 (W8A8) speed-up is a separate run (Qwen3-8B, TP=2)
  and is not in this table.
