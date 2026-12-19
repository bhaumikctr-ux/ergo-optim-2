# Benchmark Standard & Results Index

`Covex-Code/covex-neuron` serves as the central benchmark results hub across Covex's AWS Trainium inference work — covering both in-tree `vllm-neuron` models and companion serving engines such as [`covex-trnrt`](https://github.com/HolboxAI/covex-trnrt/tree/a7df0227).

---

## 1. Standard C1–C32 P90 Reporting Convention

Use this reporting convention for every new benchmark point and optimization comparison.

### Default Concurrency Grid

Run across **`C ∈ {1, 4, 8, 16, 24, 32}`** concurrent sessions/requests. If KV memory or hardware limits cap concurrency earlier, report up to the maximum valid concurrency and state the cap explicitly.

### Modality-Specific Headline Metrics

Lead headline tables with the user-perceived **P90 metric** for each modality, and keep pricing out of `README.md` headlines:

| Modality | Headline Metric in `README.md` | Formula / Definition | Companion Metrics in Result File |
|---|---|---|---|
| **Streaming generation (LLMs & VLMs)** | **P90 interactivity (`tok/s/user`)** | `1000 / P90(request ITL in ms)` ([`score.py`](agentx/score.py)). Excludes time to first token. | TTFT p50/p90 (`s`), E2E p50/p90 (`s`), `output_tok_s_per_chip`, `total_tok_s_per_chip` (if prefix-cached), request/error counts by phase, accuracy |
| **Embeddings** | **P90 request latency (`ms`)** | End-to-end 90th-percentile request latency at each concurrency | p50 latency (`ms`), throughput (`seq/s` and `seq/s/chip`), cosine / retrieval accuracy |
| **Speech / Transcription (ASR)** | **P90 transcription latency (`ms`)** | End-to-end 90th-percentile transcription latency (plus TTFT/ITL for streaming chat) | Audio throughput (`audio-s/s`), p50 latency (`ms`), WER on full evaluation set |

### Provenance, Error Accounting & Pricing Rules

1. **Every published row traces to a pushed commit and raw artifact.** Record:
   - `model` and Hugging Face `checkpoint_revision`
   - `engine_repository` and pushed `commit_sha` (no unpushed local commits)
   - `instance_type`, `chips_used`, parallelism (`TP` / `EP` / `LNC`), `neuron_sdk`, and `neuronx-cc` version
   - exact server launch command, client command, workload/dataset, and scorer script
2. **Same-instance A/B for optimization claims.**
   - Run baseline (`flag=0` or base commit) and candidate back-to-back on the same instance with identical compile-cache warm-up and server settings.
   - Report the median of 3 runs for short fixed-shape benchmarks, or full 1-hour valid submissions (`valid_submission: true`) for AgentX.
3. **Report request and error counts by phase.**
   - Separate **`profiling`** (`profiling_ok` / `profiling_err`) from **`warmup`** (`warmup_ok` / `warmup_err`).
   - Headline result tables require **`0` `profiling` inference errors** (`profiling_err == 0`, `valid_submission == true` where applicable). Warmup-phase errors must be disclosed in the result file alongside the profiling counts.
4. **Distinguish real model outputs from synthetic draft acceptance.**
   - Any run using unverified draft tokens (e.g., `--spec-synth-al` / `latency-golden`) returns text that is not the model's and must be explicitly labeled **`synthetic draft acceptance (unverified text, benchmark-only)`**, separate from **`real` lossless acceptance** rows.
5. **Label derived numbers and pricing explicitly.**
   - Keep `$/hr` pricing out of `README.md` headlines. Inside detailed result files, label each price basis explicitly (e.g., AWS EC2 Capacity Block `$2.235/chip-hr`, SemiAnalysis modeled TCO `$0.58/chip-hr`, or dated region Spot price) and mark any back-calculated `tok/s/chip` or repriced column as **`derived`**.

---

## 2. How to Contribute a Result

Researchers working either in `Covex-Code/covex-neuron` or in a companion engine repository (such as `covex-trnrt`) publish verified measurements through one workflow:

1. **Push the measured engine code** to a branch or commit on its public repository so `commit_sha` is reproducible.
2. **Add the result report and machine-readable summary** under `benchmarks/results/<YYYY-MM-DD>-<model>-<topic>.md` (and `.json`), including all provenance fields, phase-split request/error counts, accuracy verification, and exact commands.
3. **Update the Published Results Index below** (and `README.md` / [`COVEX_CHANGES.md`](../COVEX_CHANGES.md) when promoting a headline model point or merged `vllm-neuron` optimization).
4. **Sign off commits (`git commit -s`)** and open a pull request against `main` following [`CONTRIBUTING-COVEX.md`](../CONTRIBUTING-COVEX.md). Documentation-only index updates that do not alter `vllm_neuron/` runtime code use the `no-perf-change` label.

---

## 3. Published Results Index

| Date | Model | Engine & Pinned Commit | Chips (`trn2.48xlarge`) | Workload | Concurrency | Headline Result | Profiling OK / Err | Accuracy | Artifact |
|---|---|---|---:|---|---|---|---:|---|---|
| `2026-12-10` | `Amazon-FMR/Ergo` (`746d7568`, MXFP4→FP8) | `covex-neuron` `main` `96f0d9e` (`contrib/models/ergo`; recipe `num_seqs_buckets` `[1, 2, 4, 8, 16, 32]`; BF16 KV, `real` acceptance) | 16 (`TP=64, DCP=8`, LNC2) | AgentX (`512K` ctx, 1h) | `C1, C4` | **P90 `19.87 / 12.76` `tok/s/user`** (`c1 / c4`; `+42% / +11%` vs. 2026-12-05) | `160/1, 195/1` *(warmup: `0/11, 18/26`)* | GSM8K `94.0%` reasoning off (`1,240` vs. `1,238`) | [`2026-12-10-ergo-decode-buckets.md`](results/2026-12-10-ergo-decode-buckets.md) · [`.json`](results/2026-12-10-ergo-decode-buckets.json) |
| `2026-12-06` | `Amazon-FMR/Ergo` (`746d7568`, MXFP4→FP8) | `vllm-neuron` `0.29.0.1.2.0` + overcommit fix (#9; measured on our fork at `d969b68`, BF16 KV, `real` acceptance) | 16 (`TP=64, DCP=8`, LNC2) | AgentX (`512K` ctx, 1h) | `C24, C32` | **P90 `0.567 / 0.461` `tok/s/user`** (`c24 / c32`) | `136/0, 100/0` *(warmup: `19/32, 20/47`)* | GSM8K `94.0%` / `97.2%` (reasoning off / on, same code, 2026-12-08) | [`2026-12-06-ergo-agentx-c24-c32.md`](results/2026-12-06-ergo-agentx-c24-c32.md) · [`.json`](results/2026-12-06-ergo-agentx-c24-c32.json) |
| `2026-12-05` | `Amazon-FMR/Ergo` (`746d7568`, MXFP4→FP8) | `vllm-neuron` `0.29.0.1.2.0` (fork `ef0e8a8`, now `contrib/models/ergo`; BF16 KV, `real` acceptance) | 16 (`TP=64, DCP=8`, LNC2) | AgentX (`512K` ctx, 1h) | `C1, C4, C8, C16` *(C24, C32 incomplete)* | **P90 `13.97 / 11.48 / 4.34 / 0.97` `tok/s/user`** (`c1 / c4 / c8 / c16`) | `141/1, 179/0, 385/0, 209/0` | Greedy parity verified in `covex-trnrt` PR #4 | [`2026-12-05-ergo-agentx-baseline.md`](results/2026-12-05-ergo-agentx-baseline.md) · [`.json`](results/2026-12-05-ergo-agentx-baseline.json) |
| `2026-11-30` | `zai-org/GLM-5.3-Flash` (`eb9eb208`, FP8) | [`covex-trnrt` @ `dc973a2`](https://github.com/HolboxAI/covex-trnrt/commit/dc973a2525804ea8aee3f80c661eb3188b89aaa4) *(measured on `0407396`; `real` acceptance)* | 8 (`TP=32`, LNC2) | AgentX (`1M` ctx, 1h) | `C32` | **P90 `10.829` vs. `10.798` `tok/s/user`** (`+0.29%`); `+7.8%` total `tok/$` (`8.857M` vs. `8.218M` @ CB) | `1,375 / 0` *(warmup: `137 / 217`)* | `97.57%` GSM8K, needle pass | [`2026-11-30-glm-5.3-flash-agentx-c32.md`](results/2026-11-30-glm-5.3-flash-agentx-c32.md) · [`.json`](results/2026-11-30-glm-5.3-flash-agentx-c32.json) |
| `2026-11-25` | `zai-org/GLM-5.3-Flash` (`eb9eb208`, FP8) | [RunAnywhere `trnrt` 0.2.0 (`a7df022`)](https://github.com/HolboxAI/covex-trnrt/blob/a7df0227/docs/RESULTS.md#agentx-1) | 8 (`TP=32`, LNC2) | AgentX (`1M` ctx, 1h) | `C1, C4, C8` *(synthetic AL)*; `C16, C24, C32` *(real)* | P90 `66.3, 51.3, 27.6` *(synthetic)*; `14.2, 11.5, 10.7` `tok/s/user` *(real)* | `valid_submission` | `97.42%–97.57%` GSM8K *(real builds)* | [Upstream `RESULTS.md`](https://github.com/HolboxAI/covex-trnrt/blob/a7df0227/docs/RESULTS.md#agentx-1) · [summary](results/2026-11-30-glm-5.3-flash-agentx-c32.md#2-historical-c1c32-agentx-reference-series-runanywhere-upstream-trnrt-2026-11-25) |
| `2026-12-03` | `Amazon-FMR/Ergo` (`746d7568`, MXFP4→FP8) | [`covex-trnrt` PR #4 @ `587f3a6`](https://github.com/HolboxAI/covex-trnrt/pull/4) *(experimental)* | 16 (`TP=64`, LNC2) | Device verification (`LLMEngine`) | `C1` (3 prompts) | Functional bring-up; AgentX `C1–C32` P90 **pending** | `3 / 0` | 4-layer `48/48` greedy match; 64-layer 3/3 answers | [`covex-trnrt` PR #4](https://github.com/HolboxAI/covex-trnrt/pull/4) |
| `2026-11-28` | `Qwen/Qwen3-ASR-1.7B` (BF16) | `covex-neuron` @ `adcc0cb` (`2×TP4` proxy vs. `1×TP8` stock `e16d424`) | 2 (`2×TP4` vs. `TP8`, LNC2) | 100-clip audio (`transcribe` & `chat_stream`) | `C1, C8` | **C8 E2E P90 `403.4` vs. `565.9 ms`** (`184.08` vs. `136.50 audio-s/s`, **`+34.9%`**); C1 `186.5` vs. `162.9 ms` (`−10.2%` audio-s/s) | `300 / 0` per point | `2.70%` mean WER both arms | [`2026-11-28-qwen3-asr-1.7b-two-tp4-replicas.md`](results/2026-11-28-qwen3-asr-1.7b-two-tp4-replicas.md) |
| `2026-11-24` | `Qwen/Qwen3-ASR-1.7B` (BF16) | `covex-neuron` (`VLLM_NEURON_ASR_AUDIO_MLP_NKI=1`) | – (`decoder TP8 + encoder DP8`) | LibriSpeech (`32` samples) | `C1–C8` | `+18.1%` `audio-s/s` at C8 (`136 → 160.7`), TTFT p50 `−25%` to `−46%` *(in review)* | – | WER `2.45% → 2.53%` | [`2026-11-24-qwen3-asr-1.7b-audio-mlp-nki.md`](results/2026-11-24-qwen3-asr-1.7b-audio-mlp-nki.md) |
| `2026-11-26` | `Qwen/Qwen3-32B` (BF16) | `covex-neuron` `0.29.0.1.2.0` (stock `NF.mlp`) | 4 (`TP=8`, LNC2) | Fixed `16×128` smoke baseline | `C1, C2, C4, C8` | Stock output `49.8 / 98.1 / 181.4 / 327.8 tok/s` (ITL mean `19.8–22.9 ms`) | `48 / 0` per point | Stock reference | [`2026-11-26-qwen3-32b-baseline.md`](results/2026-11-26-qwen3-32b-baseline.md) |
| `2026-11-30` | `Qwen/Qwen3-4B` (BF16) | `covex-neuron` (`kv_cache_overcommit` + `bucket_step=256`) | 0.5 (`TP=1`, LNC2) | `llmbench` (`256–1536` in / `128` out) | `C4, C16, C32` | Output `+68.2%` at C16 (`106.0 → 178.3 tok/s`), `+57.7%` at C32 (`106.0 → 167.2 tok/s`), TTFT p50 `−80%` to `−88%` | `20 / 0` per cell *(1 pass)* | Opt-in scheduler flags | [`2026-11-30-kv-overcommit-2c2d-qwen3-4b.md`](results/2026-11-30-kv-overcommit-2c2d-qwen3-4b.md) |
