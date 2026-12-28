# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A patched forward runs under the stock class definition, so may pass on only names it has."""

import importlib.util
import sys
import textwrap

import pytest
import torch

from unsloth_zoo import compiler
from unsloth_zoo.temporary_patches.utils import torch_compiler_disable_unless_decode

_FAKE = """
    import torch
    from torch import nn


    def zoo_ple_forward(self, hidden_states, input_ids, past_key_values, conv_mask = None, scale = 1.0, **kwargs):
        return self.proj(hidden_states) * scale, kwargs


    class StockNoKwargs(nn.Module):
        def __init__(self, config = None):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias = False)

        # As transformers 5.18 declares Qwen4ExpTextPLELayer.forward.
        def forward(
            self,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor,
            past_key_values,
            conv_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self.proj(hidden_states)


    class StockKwargs(nn.Module):
        def __init__(self, config = None):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias = False)

        # As transformers 5.25 declares it.
        def forward(
            self,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor,
            past_key_values,
            conv_mask: torch.Tensor | None = None,
            **kwargs,
        ) -> torch.Tensor:
            return self.proj(hidden_states)
"""


def _generate(tmp_path, monkeypatch, cls_name):
    name = f"fake_patched_forward_kwargs_{cls_name.lower()}"
    path = tmp_path / f"{name}.py"
    path.write_text(textwrap.dedent(_FAKE), encoding = "utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(compiler, name, module, raising = False)
    monkeypatch.setattr(getattr(module, cls_name), "forward", module.zoo_ple_forward)
    generated = compiler.create_standalone_class(cls_name, name, dir(module), disable = True)
    namespace = {
        "torch": torch, "nn": torch.nn, "torch_compile_options": {},
        "torch_compiler_disable_unless_decode": torch_compiler_disable_unless_decode,
        "zoo_ple_forward": module.zoo_ple_forward,
    }
    exec(compile(generated, "<patched-forward-kwargs-codegen>", "exec"), namespace)
    return generated, namespace[cls_name]()


def test_stock_definition_without_kwargs_forwards_none(tmp_path, monkeypatch):
    generated, layer = _generate(tmp_path, monkeypatch, "StockNoKwargs")
    call = next(line for line in generated.splitlines() if "return zoo_ple_forward(self, hidden_states=" in line)
    assert "**kwargs" not in call
    x, ids = torch.randn(1, 2, 4), torch.zeros(1, 2, dtype = torch.long)
    out, kwargs = layer(x, ids, None)
    assert kwargs == {} and torch.equal(out, layer.proj(x))
    # `scale` is not in the stock definition either: the replacement's default applies.
    assert "scale=" not in call


def test_stock_definition_with_kwargs_still_forwards_them(tmp_path, monkeypatch):
    generated, layer = _generate(tmp_path, monkeypatch, "StockKwargs")
    x, ids = torch.randn(1, 2, 4), torch.zeros(1, 2, dtype = torch.long)
    out, kwargs = layer(x, ids, None, output_router_logits = True)
    assert kwargs == {"output_router_logits": True}


@pytest.mark.parametrize(
    "header, names",
    [
        ("def f(self, a, b = 1, *args, c, **kwargs):", ("self", "a", "b", "c", "args", "kwargs")),
        ("def f(self, a):", ("self", "a")),
    ],
)
def test_definition_names_with_variadic(header, names):
    assert compiler._def_parameter_names(header + "\n    pass", variadic = True) == names
    assert compiler._def_parameter_names("no def here", variadic = True) is None
