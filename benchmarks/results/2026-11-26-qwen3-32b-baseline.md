# Qwen3-32B: baseline inference performance (stock vLLM Neuron MLP)

- **Change:** none — this is the **baseline reference** for the in-tree BF16
  decode MLP NKI kernel (PR #6). That kernel is still WIP and does not run yet
  (`nc_matmul stationary must be in ['sbuf']` — weights must be `dma_copy`'d into
  SBUF before the matmul), so there is no before/after comparison yet.
- **Author:** Dax (Daxrajsinh-holboxai). Kernel PR: https://github.com/HolboxAI/covex-neuron/pull/6
- **Baseline:** vLLM Neuron 0.29.0.1.2.0 (vLLM 0.29.0, Neuron SDK 2.33.1), default
  `NF.mlp` path (no custom kernel).
- **Setup:**
  - trn2.48xlarge (spot), BF16, tensor-parallel 8
  - `max-model-len 2048`, `max-num-seqs 8`, prefix caching off
  - 16 prompts, 128 output tokens each, concurrency 1/2/4/8, 3 rounds, 2 warmup

## Results

| Metric | conc 1 | conc 2 | conc 4 | conc 8 |
|---|---|---|---|---|
| Output tok/s | 49.8 | 98.1 | 181.4 | 327.8 |
| TTFT p50 (s) | 0.0495 | 0.1025 | 0.1366 | 0.2051 |
| ITL mean (s) | 0.0198 | 0.0199 | 0.0212 | 0.0229 |
| E2E p50 (s) | 2.570 | 2.607 | 2.807 | 3.102 |

- Raw per-run JSON: `2026-11-26-qwen3-32b-baseline/baseline.json`.
- LaTeX report: `2026-11-26-qwen3-32b-baseline/baseline_report.pdf`.

## Limits

- Baseline-only (single side); the NKI-kernel comparison is blocked on the kernel
  rewrite and will be attached here when it lands.
- Short fixed prompts (16 × 128 tokens), not the full `vllm bench serve` 1k/8k grid
  from the protocol — this was a fast smoke baseline to size the 32B model.
