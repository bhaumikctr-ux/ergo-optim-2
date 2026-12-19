# SPDX-License-Identifier: Apache-2.0
"""Make ``ergo_neuron`` importable and registered for the tests.

Installed (``pip install -e contrib/models/ergo``), vLLM calls ``register()``
through the ``vllm.general_plugins`` entry point in every process. Not
installed, this loads ``src/`` as the package and registers it in the test
process only.
"""

import importlib.util
import pathlib
import sys


def _load_from_src():
    src = pathlib.Path(__file__).resolve().parents[1] / "src"
    spec = importlib.util.spec_from_file_location(
        "ergo_neuron",
        src / "__init__.py",
        submodule_search_locations=[str(src)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["ergo_neuron"] = module
    spec.loader.exec_module(module)
    return module


try:
    import ergo_neuron
except ImportError:
    ergo_neuron = _load_from_src()

ergo_neuron.register()
