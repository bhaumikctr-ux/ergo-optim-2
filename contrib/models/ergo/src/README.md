# Ergo on vLLM Neuron: implementation notes

How the model is laid out on one `trn2.48xlarge` (TP=64, DCP=8, LNC=2) and what each file does.

## Files

| File | What it holds |
|---|---|
| `__init__.py` | `register()`: the `ergo` HF config, vLLM's `ModelRegistry` entry and vLLM Neuron's model list |
| `factory.py` | Registry entry for `ErgoForCausalLM`; refuses settings Ergo cannot run with (FP8 KV, TP/DCP splits that do not divide the heads and experts, LNC other than 2) and warns for untested ones |
| `config.py` | `ErgoHFConfig` (registers `model_type: ergo`, keeps the MXFP4 `quantization_config` away from vLLM) and the model's `ErgoConfig` |
| `model.py` | Attention, dense MLP, decoder layers, KV-cache spec and binding, weight loading and the optional converted-weight cache |
| `moe.py` | Router, expert-parallel routed experts, shared expert; picks the kernel or the torch reference path |
| `mxfp4.py` | Exact MXFP4 → FP8 + per-row scale conversion |
| `kernels/moe_cte.py` | NKI block-sparse prefill MoE (nkilib's blockwise kernel with two Ergo hooks: ungated ReLU², per-expert RMSNorm) |
| `kernels/moe_tkg.py` | NKI decode MoE: one loop over the busy experts, FP8 weights read directly |

## Feature status

| Feature | Status |
|---|---|
| BF16 KV cache, 512K context | tested |
| Decode context parallel on the 16 global layers | tested (DCP=8) |
| Prefix caching, chunked prefill (2,048 tokens) | tested |
| `kv_cache_overcommit` | tested, with the scheduler fix in #9 |
| On-device greedy sampling | tested |
| Sampling at temperature > 0 | not tested |
| FP8 KV cache | not supported yet: the factory refuses it |
| Speculative decoding | not tested |
| `global_attention_scale` in the config | not supported (`NotImplementedError`) |

## Layout across the 64 cores

| Part | Split |
|---|---|
| Query heads (64) | one per core |
| KV heads (8) | one per core; 8 cores share each head. On the global layers those 8 cores each keep 1/8 of the tokens (DCP); sliding layers keep all 512 window tokens on every core |
| Routed experts (256) | 4 whole experts per core (expert parallel), so the per-expert RMSNorm needs nothing from other cores |
| Shared expert, dense MLP, LM head | tensor parallel over the intermediate or vocabulary dimension |

## MoE kernels

Illustrative example (made-up routing): at batch 1, 8 of the 256 experts are busy, so most cores have 0 to 2 busy experts out
of their 4.

```
core:            0    1    2    3   ...
busy experts:    0    2    1    0          ← the decode kernel loops over these only
dense loop:      4    4    4    4          ← what a dense MoE would stream from HBM
```

- **Decode** (up to 32 tokens): `moe.py` sorts the busy experts first and passes their count; the kernel's single loop runs that
  many times and reads each expert's FP8 weights straight into the Tensor Engine. The two physical cores of a logical core split
  the expert's intermediate dimension.
- **Prefill** (more than 128 tokens): tokens are grouped into blocks of 256 per expert, and only real blocks run.
- Any other size, or `VLLM_NEURON_ERGO_MOE_REFERENCE=1`, uses the torch path in `moe.py` (every local expert on every token).
  Use it to check the kernels on a few prompts; it is too slow for serving.
