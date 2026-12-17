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

"""A standalone class keeps transformers 5.24's `past_key_values` alias: `model(..., past_key_values=cache)` must not run without the cache."""

import importlib.util
import sys
import textwrap
import warnings

import pytest
import torch

pytest.importorskip("transformers.utils.deprecation")

from unsloth_zoo import compiler
from unsloth_zoo.temporary_patches.utils import torch_compiler_disable_unless_decode

# The forwards as transformers 5.24+ declares them: `cache`, with the old name kept by a decorator.
_FAKE = """
    import torch
    from torch import nn
    from transformers.utils.deprecation import deprecate_kwarg


    class FakeDecoder(nn.Module):
        def __init__(self, config = None):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias = False)

        @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
        def forward(
            self,
            hidden_states: torch.Tensor,
            cache = None,
            use_cache: bool | None = None,
            **kwargs,
        ) -> tuple:
            past = 0 if cache is None else cache.shape[1]
            return self.proj(hidden_states) + past, cache


    class FakeState(nn.Module):
        def __init__(self, config = None):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias = False)

        @deprecate_kwarg("cache_params", "5.40.0", new_name="cache")
        @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
        def forward(self, hidden_states, cache = None, **kwargs):
            return self.proj(hidden_states), cache


    class FakePlain(nn.Module):
        def __init__(self, config = None):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias = False)

        def forward(self, hidden_states, cache = None, **kwargs):
            return self.proj(hidden_states), cache, kwargs
"""


def _generated(tmp_path, monkeypatch, cls_name):
    name = "fake_legacy_cache_kwarg_modeling"
    path = tmp_path / f"{name}.py"
    path.write_text(textwrap.dedent(_FAKE), encoding = "utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(compiler, name, module, raising = False)
    source = compiler.create_standalone_class(cls_name, name, dir(module), disable = True)
    namespace = {
        "torch": torch, "nn": torch.nn, "torch_compile_options": {},
        "torch_compiler_disable_unless_decode": torch_compiler_disable_unless_decode,
        "deprecate_kwarg": module.deprecate_kwarg,
    }
    exec(compile(source, "<legacy-cache-kwarg-codegen>", "exec"), namespace)
    return source, namespace[cls_name], getattr(module, cls_name)


def test_standalone_forward_passes_a_legacy_past_key_values_on(tmp_path, monkeypatch):
    _, generated_cls, stock_cls = _generated(tmp_path, monkeypatch, "FakeDecoder")
    torch.manual_seed(0)
    stock, layer = stock_cls(), generated_cls()
    layer.load_state_dict(stock.state_dict())
    x, cache = torch.randn(1, 1, 4), torch.randn(1, 6, 4)

    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        out, seen = layer(x, past_key_values = cache, use_cache = True)
    assert seen is cache, "the cache of a manual decode step must reach the forward"
    # "Both `past_key_values` and `cache` are set ... ignoring deprecated `past_key_values`"
    assert not [w for w in caught if "ignoring deprecated" in str(w.message)]
    torch.testing.assert_close(out, stock(x, past_key_values = cache, use_cache = True)[0])

    assert layer(x, cache = cache)[1] is cache
    assert layer(x, cache)[1] is cache, "positional"
    assert layer(x)[1] is None


def test_standalone_forward_keeps_every_deprecated_alias(tmp_path, monkeypatch):
    source, generated_cls, _ = _generated(tmp_path, monkeypatch, "FakeState")
    layer, x, cache = generated_cls(), torch.randn(1, 1, 4), object()
    assert layer(x, past_key_values = cache)[1] is cache
    assert layer(x, cache_params = cache)[1] is cache
    # Once on the standalone function, once on the method, in the stock order.
    assert source.count('@deprecate_kwarg("cache_params"') == 2
    assert source.count('@deprecate_kwarg("past_key_values"') == 2
    assert source.index('@deprecate_kwarg("cache_params"') < source.index(
        '@deprecate_kwarg("past_key_values"'
    )


def test_undecorated_forward_codegen_is_unchanged(tmp_path, monkeypatch):
    source, generated_cls, _ = _generated(tmp_path, monkeypatch, "FakePlain")
    assert "deprecate_kwarg(" not in source
    extra = object()
    assert generated_cls()(torch.randn(1, 1, 4), past_key_values = extra)[2] == {
        "past_key_values": extra
    }
