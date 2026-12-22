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
"""patch_function skips a patch whose parameters differ from the original's; transformers 5.28 renamed Gemma3RMSNorm's `x` to `hidden_states` and added `source_key` to HfQuantizer.get_new_dtype."""
import inspect
import types


import pytest
import torch

modeling = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
from unsloth_zoo.temporary_patches import gemma, gemma3n, gemma4, moe_utils_bnb4bit


def _norm_class(param):
    if param == "x":
        class Gemma3RMSNorm(torch.nn.Module):
            def __init__(self, dim, eps = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = torch.nn.Parameter(torch.zeros(dim))

            def forward(self, x):
                raise AssertionError("not patched")
    else:
        class Gemma3RMSNorm(torch.nn.Module):
            def __init__(self, dim, eps = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = torch.nn.Parameter(torch.zeros(dim))

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                raise AssertionError("not patched")
    Gemma3RMSNorm.__module__ = modeling.__name__
    return Gemma3RMSNorm


def _expected(x, weight, eps):
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim = True) + eps)
    return y * (1.0 + weight.float())


@pytest.fixture(params = ["x", "hidden_states", "installed"])
def norm_cls(request, monkeypatch):
    cls = modeling.Gemma3RMSNorm if request.param == "installed" else _norm_class(request.param)
    if request.param == "installed":
        monkeypatch.setattr(cls, "forward", inspect.unwrap(cls.forward))
    monkeypatch.setattr(modeling, "Gemma3RMSNorm", cls)
    monkeypatch.setattr(modeling, "_gemma3_rms_norm_forward", None, raising = False)
    monkeypatch.setattr(gemma, "_other_family_load", lambda: False)
    return cls


@pytest.mark.parametrize("force_float32", ["0", "1"])
def test_gemma3_rms_norm_is_patched_under_either_name(norm_cls, monkeypatch, force_float32):
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", force_float32)
    original = norm_cls.forward
    names = list(inspect.signature(original).parameters)
    (gemma.patch_Gemma3RMSNorm if force_float32 == "1" else gemma.patch_Gemma3RMSNorm_generic)()
    assert norm_cls.forward is not original, "the patch was skipped"
    assert list(inspect.signature(norm_cls.forward).parameters) == names
    dtype = torch.float16 if force_float32 == "1" else torch.bfloat16
    torch.manual_seed(0)
    norm = norm_cls(16).to(dtype)
    norm.weight.data.normal_()
    x = torch.randn(2, 3, 16).to(dtype) * 100
    out = norm(**{names[1]: x})
    assert out.dtype == dtype and out.shape == x.shape
    # The compiled kernel may round the last bit differently.
    torch.testing.assert_close(out, _expected(x, norm.weight, norm.eps).to(dtype), rtol = 2e-2, atol = 1e-2)


def test_gemma3_forced_float32_norm_clamps_to_float16(norm_cls, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    gemma.patch_Gemma3RMSNorm()
    norm = norm_cls(4).to(torch.float16)
    norm.weight.data.fill_(60000.0)
    assert torch.isfinite(norm(torch.ones(1, 4, dtype = torch.float16))).all()


class _Deserialize:
    def convert(self, input_dict, model = None, full_layer_name = None, **kwargs):
        return input_dict


def _quantizer(new):
    if new:
        class Quantizer:
            def get_new_dtype(self, converter, param, dtype, source_key = None):
                self.seen = source_key
                return None
    else:
        class Quantizer:
            def get_new_dtype(self, converter, param, dtype):
                self.seen = None
                return None
    return Quantizer


@pytest.mark.parametrize("new", [False, True])
def test_prequantized_plain_weights_keep_the_planned_dtype(new):
    deserialize = type("Deserialize", (_Deserialize,), {"convert": _Deserialize.convert})
    quantizer_cls = _quantizer(new)
    moe_utils_bnb4bit._patch_prequantized_plain_weight_dtype(quantizer_cls, deserialize)
    op, quantizer = deserialize(), quantizer_cls()
    converter = types.SimpleNamespace(operations = [op])
    args = ("model.norm.weight",) if new else ()
    assert quantizer.get_new_dtype(converter, torch.ones(2), torch.bfloat16, *args) is None
    assert quantizer.seen == (args[0] if new else None)
    assert op.convert({"weight": torch.ones(2, dtype = torch.float32)})["weight"].dtype == torch.bfloat16


class _InlinedNorm(torch.nn.Module):
    """Gemma 3n / 4 RMSNorm of transformers 5.28: no `_norm` method."""
    def __init__(self, with_scale):
        super().__init__()
        self.variance_epsilon, self.with_scale = 1e-6, with_scale
        if with_scale:
            self.weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, 16))


class _MethodNorm(_InlinedNorm):
    def _norm(self, x):
        return x * torch.pow(x.pow(2).mean(-1, keepdim = True) + self.variance_epsilon, -0.5)


@pytest.mark.parametrize("with_scale", [False, True])
@pytest.mark.parametrize("forward", [gemma3n.Gemma3nRMSNorm_forward, gemma4._Gemma4MultimodalEmbedder_RMSNorm_forward])
def test_gemma3n_and_gemma4_norms_run_without_the_norm_method(forward, with_scale):
    x = torch.randn(2, 3, 16, generator = torch.Generator().manual_seed(0))
    torch.testing.assert_close(forward(_InlinedNorm(with_scale), x), forward(_MethodNorm(with_scale), x), rtol = 0, atol = 0)
