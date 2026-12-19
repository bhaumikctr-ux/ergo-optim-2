# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo (``ErgoForCausalLM``) for vLLM Neuron on Trn2 (contrib model).

Contrib models are not in ``vllm_neuron/model/registry.py``. ``register()`` makes
this one available without changing the plugin:

  1. transformers' ``AutoConfig``: the checkpoint's ``model_type: ergo``.
  2. vLLM's ``ModelRegistry``: the ``ErgoForCausalLM`` architecture.
  3. vLLM Neuron's model list (``vllm_neuron.model.registry.get_models``), so the
     platform and runner treat it like a built-in model.

``pip install -e contrib/models/ergo`` adds a ``vllm.general_plugins`` entry
point, so vLLM calls ``register()`` in every process (``vllm serve`` and
``LLM(...)``).
"""

ARCHS = ("ErgoForCausalLM",)
IMPL = "ergo_neuron.factory:ErgoForCausalLM"


def _extend_neuron_model_list() -> None:
    from vllm_neuron.model import registry

    if getattr(registry.get_models, "_ergo", False):
        return
    original = registry.get_models

    def get_models():
        from .factory import ErgoForCausalLM

        models = [m for m in original() if m[0] not in ARCHS]
        return models + [(arch, ErgoForCausalLM) for arch in ARCHS]

    get_models._ergo = True  # type: ignore[attr-defined]
    registry.get_models = get_models


def register() -> None:
    """Make Ergo available to vLLM Neuron. Safe to call more than once."""
    from vllm import ModelRegistry

    from .config import register_hf_config

    register_hf_config()
    for arch in ARCHS:
        ModelRegistry.register_model(arch, IMPL)
    _extend_neuron_model_list()


__all__ = ["ARCHS", "register"]
