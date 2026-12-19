# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo config: the HF config class (registered with AutoConfig) and the
model's own dataclass config.

The released checkpoint (``Amazon-FMR/Ergo``) has ``model_type: "ergo"``, which
the transformers in the Neuron venv does not know, and an MXFP4
``quantization_config`` that vLLM would hand to a quantization method Neuron
does not have. ``ErgoHFConfig`` fixes both: it registers ``ergo`` and moves the
quantization block aside (``ergo_quantization``). The MXFP4 experts are
converted to FP8 by the model's own loader.
"""

from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


class ErgoHFConfig(PretrainedConfig):
    model_type = "ergo"
    attribute_map = {"local_attention_window": "sliding_window"}

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        first_dense_intermediate_size: int = 32768,
        num_dense_blocks: int = 1,
        moe_intermediate_size: int = 4096,
        shared_intermediate_size: int = 8192,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_routed_scaling_factor: float = 8**0.5,
        max_position_embeddings: int = 1048576,
        rms_norm_eps: float = 1e-12,
        rope_theta: float = 1_000_000.0,
        sliding_window: int = 512,
        global_attention_every_n_layers: int = 4,
        global_attention_scale: float | None = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        # vLLM would map quantization_config to a quantization method; keep it
        # out of its sight and let our loader handle the MXFP4 experts.
        self.ergo_quantization = kwargs.pop("quantization_config", None)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.num_dense_blocks = num_dense_blocks
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.global_attention_scale = global_attention_scale
        self.layer_types = [
            "sliding_attention"
            if (i + 1) % global_attention_every_n_layers
            else "full_attention"
            for i in range(num_hidden_layers)
        ]
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def __setattr__(self, key, value):
        # vLLM copies ``quantization_config`` from the raw config.json onto the
        # config object after construction; keep it aside here too.
        if key == "quantization_config":
            key = "ergo_quantization"
        super().__setattr__(key, value)


def register_hf_config() -> None:
    """Make ``AutoConfig`` resolve ``model_type: ergo``. Safe to call twice."""
    from transformers import AutoConfig

    try:
        AutoConfig.register("ergo", ErgoHFConfig)
    except ValueError:
        pass  # already registered (or transformers gained native support)


@dataclass
class ErgoConfig:
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    sliding_window: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: float | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16
    layer_types: list[str] = field(default_factory=list)
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if not self.layer_types:
            n = self.global_attention_every_n_layers
            self.layer_types = [
                "sliding_attention" if (i + 1) % n else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.global_attention_scale is not None:
            raise NotImplementedError("global_attention_scale is not supported yet")

    def is_sliding(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "sliding_attention"

    def is_dense(self, layer_idx: int) -> bool:
        return layer_idx < self.num_dense_blocks

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None
    ) -> "ErgoConfig":
        d = hf_config.to_dict()
        if "local_attention_window" in d and "sliding_window" not in d:
            d["sliding_window"] = d["local_attention_window"]
        names = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in d.items() if k in names and k != "torch_dtype"}
        kwargs["neuron_config"] = neuron_config
        return cls(**kwargs)
