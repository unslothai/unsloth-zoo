# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A temporary patch whose forward takes **kwargs, installed on a class whose own forward does not (Qwen4ExpTextPLELayer
on transformers 5.18): the compiled wrapper keeps the stock signature, so it must not pass **kwargs on."""

import importlib
import sys
import textwrap

import pytest
import torch

from unsloth_zoo import compiler

_FAKE_MODELING_SOURCE = """
    import torch
    from torch import nn


    class FakePLELayer(nn.Module):
        def __init__(self, config = None):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias = False)

        def forward(self, hidden_states, input_ids, conv_mask = None{stock_kwargs}):
            return self.proj(hidden_states)


    def fake_ple_layer_forward(self, hidden_states, input_ids, conv_mask = None, **kwargs):
        return self.proj(hidden_states) * 2.0 + len(kwargs)
"""


def _install_fake(tmp_path, monkeypatch, stock_kwargs):
    file_name = f"fake_patched_ple_{int(stock_kwargs)}"
    path = tmp_path / f"{file_name}.py"
    path.write_text(
        textwrap.dedent(_FAKE_MODELING_SOURCE).format(stock_kwargs = ", **kwargs" if stock_kwargs else ""),
        encoding = "utf-8",
    )
    spec = importlib.util.spec_from_file_location(file_name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, file_name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(compiler, file_name, module, raising = False)
    # What the temporary patch does: replace the class forward with a renamed function.
    monkeypatch.setattr(module.FakePLELayer, "forward", module.fake_ple_layer_forward)
    return file_name, module


@pytest.mark.parametrize("stock_kwargs", [False, True], ids = ["stock_forward_without_kwargs", "stock_forward_with_kwargs"])
def test_wrapper_of_a_patched_forward_only_passes_kwargs_it_receives(tmp_path, monkeypatch, stock_kwargs):
    file_name, module = _install_fake(tmp_path, monkeypatch, stock_kwargs)
    generated = compiler.create_standalone_class("FakePLELayer", file_name, dir(module), disable = True)
    call = next(line.strip() for line in generated.splitlines() if "return fake_ple_layer_forward(" in line)
    assert ("**kwargs" in call) == stock_kwargs

    namespace = {
        "torch": torch, "nn": torch.nn, "torch_compile_options": {},
        "torch_compiler_disable_unless_decode": lambda function: function,
        "fake_ple_layer_forward": module.fake_ple_layer_forward,
    }
    exec(generated, namespace)
    layer = namespace["FakePLELayer"]()
    hidden_states = torch.randn(2, 3, 4)
    # Before the fix the stock-signature wrapper raised NameError: name 'kwargs' is not defined.
    out = layer(hidden_states, torch.zeros(2, 3, dtype = torch.long))
    assert torch.equal(out, layer.proj(hidden_states) * 2.0)
