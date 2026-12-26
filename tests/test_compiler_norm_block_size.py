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


"""The last norm of a model runs outside the decoder layers and is compiled on its own. Inductor may offer two block
sizes for its sum and time them, once per graph, so the policy and the reference of DPO could round apart in it. The
generated class passes the option that keeps one size."""

import ast
import importlib.util
import sys
import types

import pytest
import torch

from unsloth_zoo import compiler

MODULE = '''
import torch


class FakeRMSNorm(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(size))

    def forward(self, hidden_states):
        x = hidden_states.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + 1e-6) * self.weight).type_as(hidden_states)


class FakeMLP(FakeRMSNorm):
    def forward(self, hidden_states):
        return hidden_states * self.weight
'''


@pytest.fixture
def options(tmp_path, monkeypatch):
    path = tmp_path / "fake_norm_modeling.py"
    path.write_text(MODULE)
    spec = importlib.util.spec_from_file_location("fake_norm_modeling", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "fake_norm_modeling", module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(compiler, "fake_norm_pkg", types.SimpleNamespace(mod = module), raising = False)

    def of(name):
        """The options the generated decorator of `name` compiles with."""
        tree = ast.parse(compiler.create_standalone_class(name, "fake_norm_pkg.mod", [], fullgraph = True))
        (function,) = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        (value,) = [k.value for d in function.decorator_list for k in d.keywords if k.arg == "options"]
        return eval(ast.unparse(value), {"torch_compile_options": {"shape_padding": True}})

    return of


def test_a_norm_is_compiled_with_one_block_size(options, monkeypatch):
    monkeypatch.delenv("UNSLOTH_BLOCK_FIXED_SUM_BLOCKS", raising = False)
    assert hasattr(torch._inductor.config, "dynamic_scale_rblock")   # a torch that renames it must fail here
    assert options("FakeRMSNorm") == {"shape_padding": True, "dynamic_scale_rblock": False}


def test_other_modules_keep_their_options(options):
    assert options("FakeMLP") == {"shape_padding": True}


def test_the_switch_leaves_the_size_to_inductor(options, monkeypatch):
    monkeypatch.setenv("UNSLOTH_BLOCK_FIXED_SUM_BLOCKS", "0")
    assert options("FakeRMSNorm") == {"shape_padding": True}
