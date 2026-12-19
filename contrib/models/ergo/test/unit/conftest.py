# SPDX-License-Identifier: Apache-2.0
"""Unit tests run on CPU (no Neuron devices, no weights). The integration test must not inherit this."""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
