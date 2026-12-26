# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib.machinery
import sys
import types

# Import before any stub: vllm_utils calls find_spec for vllm at import, which raises on a stub.
from unsloth_zoo.vllm_utils import _set_registered_quant_config


def _stub(name):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader = None)
    return module


def _helper(monkeypatch, registry):
    quant = _stub("vllm.model_executor.layers.quantization")
    quant._CUSTOMIZED_METHOD_TO_QUANT_CONFIG = registry
    for name in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.quantization",
    ):
        monkeypatch.setitem(
            sys.modules, name, quant if name.endswith("quantization") else _stub(name)
        )
    return _set_registered_quant_config


def test_registered_config_is_swapped_and_restored(monkeypatch):
    class _Original: pass
    class _Patched: pass

    registry = {"bitsandbytes": _Original}
    set_config = _helper(monkeypatch, registry)

    set_config("bitsandbytes", _Patched)
    assert registry["bitsandbytes"] is _Patched, (
        "the plugin's registered class must be replaced, or vLLM keeps building "
        "the unpatched config and ignores UNSLOTH_bnb_4bit_compute_dtype"
    )

    set_config("bitsandbytes", _Original)
    assert registry["bitsandbytes"] is _Original, "restore must put the original class back"


def test_an_unregistered_method_is_left_alone(monkeypatch):
    registry = {}
    set_config = _helper(monkeypatch, registry)

    set_config("bitsandbytes", object)
    assert registry == {}, "must not create an entry vLLM never registered"


def test_the_missing_plugin_error_is_raised_where_4bit_is_decided():
    import inspect

    from unsloth_zoo import vllm_utils

    source = inspect.getsource(vllm_utils.load_vllm)
    assert "vllm-bnb-plugin" in source, (
        "load_vllm must raise the install hint once it knows bitsandbytes is "
        "wanted; an unreachable stub leaves users with vLLM's generic error"
    )
    assert "_vllm_bnb is None" in source, "the hint must be gated on the resolution failing"
