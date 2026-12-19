# SPDX-License-Identifier: Apache-2.0
"""Unit tests run on CPU, without Neuron devices: set CPU mode before vllm_neuron is imported."""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
