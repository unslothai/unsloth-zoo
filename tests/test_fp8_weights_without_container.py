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
"""Uncontained FP8 expert stacks (Step-3.7-Flash-FP8) dequantize at load; FP8Linear targets stay packed."""
import inspect
import json
import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.integrations.finegrained_fp8")
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

# Before importing Fp8Dequantize, which 4.57 lacks.
if not hasattr(FineGrainedFP8HfQuantizer, "update_weight_conversions"):
    pytest.skip("this transformers has no quantizer weight-conversion hook", allow_module_level = True)

import unsloth_zoo  # noqa: F401
from unsloth_zoo.temporary_patches.fp8_uncontained_weights import (
    _dequantized_targets,
    _fallback_source_patterns,
    patch_fp8_dequantize_weights_without_container,
    _make_op,
    _target_owns_scale,
)

from transformers.integrations.finegrained_fp8 import Fp8Dequantize, FP8Linear
from transformers.utils.quantization_config import FineGrainedFP8Config

E4M3 = torch.float8_e4m3fn
patch_fp8_dequantize_weights_without_container()


@pytest.fixture(autouse = True)
def _stock_fp8_dequantize_convert(monkeypatch):
    # Unsloth's import_fixes wraps Fp8Dequantize.convert process-wide; these tests need the stock
    # one.
    stock = inspect.unwrap(Fp8Dequantize.convert)
    if stock is not Fp8Dequantize.convert:
        monkeypatch.setattr(Fp8Dequantize, "convert", stock)


def _block_quantize(weight, block):
    rows, cols = weight.shape[-2:]
    br, bc = block
    assert rows % br == 0 and cols % bc == 0
    lead = weight.shape[:-2]
    w = weight.reshape(*lead, rows // br, br, cols // bc, bc)
    amax = w.abs().amax(dim = (-3, -1), keepdim = True).clamp(min = 1e-12)
    scale = amax / 448.0
    q = (w / scale).to(E4M3)
    return q.reshape(weight.shape), scale.reshape(*lead, rows // br, cols // bc)


def _reference_dequant(q, scale):
    rows, cols = q.shape[-2:]
    sr, sc = scale.shape[-2:]
    lead = q.shape[:-2]
    w = q.to(torch.float32).reshape(*lead, sr, rows // sr, sc, cols // sc)
    s = scale.reshape(*lead, sr, 1, sc, 1)
    return (w * s).reshape(q.shape)


class _MoELinear(nn.Module):
    def __init__(self, num_experts, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features))

    def forward(self, x, expert_id):
        return F.linear(x.float(), self.weight[expert_id].float())


def _quantizer(pre_quantized = True, dequantize = False):
    config = FineGrainedFP8Config(weight_block_size = (4, 4), dequantize = dequantize)
    q = FineGrainedFP8HfQuantizer(config)
    q.pre_quantized = pre_quantized
    return q


class _Holder(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = _MoELinear(3, 8, 8).to(torch.bfloat16)
        self.proj = FP8Linear(8, 8, block_size = (4, 4))
        self.norm = nn.LayerNorm(8)
        # transformers 5.26+ reads model.config when updating the weight conversions.
        from transformers import PretrainedConfig
        self.config = PretrainedConfig()


def test_uncontained_target_is_dequantized_into_its_dtype():
    torch.manual_seed(0)
    model = _Holder()
    op = _make_op(Fp8Dequantize)(_quantizer())
    full = torch.randn(3, 8, 8)
    q, scale = _block_quantize(full, (4, 4))
    out = op.convert({"weight$": [q], "weight_scale_inv": [scale]}, full_layer_name = "experts.weight", model = model)
    assert list(out) == ["experts.weight"]
    got = out["experts.weight"]
    assert got.dtype == torch.bfloat16 and got.shape == (3, 8, 8)
    torch.testing.assert_close(got.float(), _reference_dequant(q, scale).to(torch.bfloat16).float())


def test_container_target_passes_weight_and_scale_through():
    model = _Holder()
    op = _make_op(Fp8Dequantize)(_quantizer())
    q, scale = _block_quantize(torch.randn(8, 8), (4, 4))
    out = op.convert({"weight$": [q], "weight_scale_inv": [scale]}, full_layer_name = "proj.weight", model = model)
    assert set(out) == {"proj.weight", "proj.weight_scale_inv"}
    assert out["proj.weight"] is q and out["proj.weight_scale_inv"] is scale


def test_container_scale_takes_the_parameter_dtype():
    model = _Holder()
    op = _make_op(Fp8Dequantize)(_quantizer())
    q, scale = _block_quantize(torch.randn(8, 8), (4, 4))
    out = op.convert({"weight$": [q], "weight_scale_inv": [scale.to(torch.bfloat16)]}, full_layer_name = "proj.weight", model = model)
    assert out["proj.weight_scale_inv"].dtype == model.proj.weight_scale_inv.dtype == torch.float32
    assert torch.equal(out["proj.weight_scale_inv"], scale.to(torch.bfloat16).float())


def test_save_keeps_a_container_packed_and_requantizes_a_dequantized_weight():
    """Weight must avoid the amax == 448 fixed point and the scale grid be block-divisible, or the old bug hides."""
    from transformers import PretrainedConfig
    from transformers.core_model_loading import WeightConverter, revert_weight_conversion

    torch.manual_seed(0)
    model = _Holder()
    model.proj = FP8Linear(8, 8, block_size = (2, 2))
    model.config = PretrainedConfig()
    model.base_model_prefix = ""
    q = (torch.randn(8, 8) * 100).to(E4M3)
    scale = torch.rand(4, 4) + 0.5
    assert bool((q.float().abs().amax() < 448).all())
    op = _make_op(Fp8Dequantize)(_quantizer())
    with torch.no_grad():
        model.proj.weight.copy_(q)
        model.proj.weight_scale_inv.copy_(scale)
        eq, escale = _block_quantize(torch.randn(3, 8, 8), (4, 4))
        loaded = op.convert({"weight$": [eq], "weight_scale_inv": [escale]}, full_layer_name = "experts.weight", model = model)
        model.experts.weight.copy_(loaded["experts.weight"])
    model._weight_conversions = [
        WeightConverter(
            source_patterns = _fallback_source_patterns(_quantizer()),
            target_patterns = "weight",
            operations = [op],
        )
    ]
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    saved = revert_weight_conversion(model, dict(state))

    assert saved["proj.weight"].dtype == E4M3
    assert torch.equal(saved["proj.weight"].view(torch.uint8), state["proj.weight"].view(torch.uint8))
    assert saved["proj.weight_scale_inv"].dtype == torch.float32
    assert torch.equal(saved["proj.weight_scale_inv"], state["proj.weight_scale_inv"])
    assert "proj.weight_scale_inv_scale_inv" not in saved
    assert saved["experts.weight"].dtype == E4M3
    assert saved["experts.weight_scale_inv"].dtype == torch.float32
    assert saved["experts.weight_scale_inv"].shape == (3, 2, 2)
    torch.testing.assert_close(
        _reference_dequant(saved["experts.weight"], saved["experts.weight_scale_inv"]),
        state["experts.weight"].float(),
        rtol = 0.07,
        atol = 0.05,
    )
    assert torch.equal(saved["norm.weight"], state["norm.weight"])


def test_save_leaves_an_excluded_full_precision_weight_alone():
    from transformers import PretrainedConfig
    from transformers.core_model_loading import WeightConverter, revert_weight_conversion

    torch.manual_seed(0)
    model = _Holder()
    model.skip = nn.Linear(8, 8, bias = False).to(torch.bfloat16)
    model.config = PretrainedConfig()
    model.base_model_prefix = ""
    op = _make_op(Fp8Dequantize)(_quantizer())
    with torch.no_grad():
        model.experts.weight.copy_(torch.randn(3, 8, 8))
    w = model.skip.weight.detach().clone()
    out = op.convert({"weight$": [w]}, full_layer_name = "skip.weight", model = model)
    assert out["skip.weight"] is w
    q, scale = _block_quantize(torch.randn(3, 8, 8), (4, 4))
    op.convert({"weight$": [q], "weight_scale_inv": [scale]}, full_layer_name = "experts.weight", model = model)

    model._weight_conversions = [
        WeightConverter(
            source_patterns = _fallback_source_patterns(_quantizer()),
            target_patterns = "weight",
            operations = [op],
        )
    ]
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    saved = revert_weight_conversion(model, dict(state))
    assert saved["skip.weight"].dtype == torch.bfloat16
    assert torch.equal(saved["skip.weight"], state["skip.weight"])
    assert "skip.weight_scale_inv" not in saved
    assert saved["experts.weight"].dtype == E4M3 and "experts.weight_scale_inv" in saved


def test_container_without_a_checkpoint_scale_gets_ones():
    model = _Holder()
    op = _make_op(Fp8Dequantize)(_quantizer())
    w = torch.randn(8, 8, dtype = torch.bfloat16)
    out = op.convert({"weight$": [w]}, full_layer_name = "proj.weight", model = model)
    assert out["proj.weight"] is w
    ones = out["proj.weight_scale_inv"]
    assert ones.shape == model.proj.weight_scale_inv.shape and ones.dtype == torch.float32
    assert bool((ones == 1).all())


def test_weight_without_scale_on_a_plain_module_is_untouched():
    model = _Holder()
    op = _make_op(Fp8Dequantize)(_quantizer())
    w = torch.randn(8, dtype = torch.bfloat16)
    out = op.convert({"weight$": [w]}, full_layer_name = "norm.weight", model = model)
    assert list(out) == ["norm.weight"]
    # transformers 5.27 casts a scale-less weight to its parameter's dtype; earlier releases return it as is.
    got = out["norm.weight"]
    assert got is w or (got.dtype == model.norm.weight.dtype and torch.equal(got, w.to(got.dtype)))


def test_target_owns_scale_predicate():
    model = _Holder()
    assert _target_owns_scale(model, "proj.weight")
    assert not _target_owns_scale(model, "experts.weight")
    assert not _target_owns_scale(model, "norm.weight")
    assert not _target_owns_scale(model, "missing.weight")
    assert not _target_owns_scale(None, "proj.weight")


@pytest.mark.parametrize(
    "pre_quantized, dequantize, appended",
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_fallback_converter_only_for_prequantized_packed_loads(pre_quantized, dequantize, appended):
    from transformers.core_model_loading import WeightConverter
    q = _quantizer(pre_quantized = pre_quantized, dequantize = dequantize)
    # transformers 5.21 takes the model too.
    takes_model = len(inspect.signature(getattr(q.update_weight_conversions, "_unsloth_original", q.update_weight_conversions)).parameters) > 2
    conversions = q.update_weight_conversions([], _Holder()) if takes_model else q.update_weight_conversions([])
    ours = [
        c for c in conversions
        if isinstance(c, WeightConverter)
        and any(type(op).__name__ == "Fp8DequantizeWithoutContainer" for op in c.operations)
    ]
    assert (len(ours) == 1) == appended
    if appended:
        assert ours[0] is conversions[-1]


from transformers import PretrainedConfig, PreTrainedModel


class _TinyConfig(PretrainedConfig):
    model_type = "unsloth_test_uncontained_fp8"

    def __init__(self, hidden = 16, num_experts = 3, **kwargs):
        self.hidden = hidden
        self.num_experts = num_experts
        super().__init__(**kwargs)


class _TinyModel(PreTrainedModel):
    config_class = _TinyConfig
    base_model_prefix = "core"
    _no_split_modules = []

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden
        self.experts = _MoELinear(config.num_experts, h, h)
        self.proj = nn.Linear(h, h, bias = False)
        self.vis = nn.Linear(h, h, bias = False)
        self.post_init()

    def forward(self, x, expert_id = 0):
        y = self.experts(x, expert_id).to(x.dtype)
        return self.vis(self.proj(y))


def _write_fp8_checkpoint(reference, path, block):
    """vis stays bf16 but is missing from modules_to_not_convert, as in Step-3.7's vision tower."""
    from safetensors.torch import save_file
    sd = {}
    q, s = _block_quantize(reference.experts.weight.detach().float(), block)
    sd["experts.weight"] = q.contiguous()
    sd["experts.weight_scale_inv"] = s.contiguous()
    q, s = _block_quantize(reference.proj.weight.detach().float(), block)
    sd["proj.weight"] = q.contiguous()
    sd["proj.weight_scale_inv"] = s.contiguous()
    sd["vis.weight"] = reference.vis.weight.detach().to(torch.bfloat16).contiguous()
    os.makedirs(path, exist_ok = True)
    save_file(sd, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = reference.config.to_dict()
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": list(block),
        "modules_to_not_convert": [],
    }
    config["architectures"] = ["_TinyModel"]
    config["dtype"] = "bfloat16"
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "FP8 loading needs a CUDA device")
def test_save_after_a_real_load_keeps_the_fp8_layout(tmp_path):
    from safetensors.torch import load_file

    torch.manual_seed(0)
    block = (8, 8)
    reference = _TinyModel(_TinyConfig(hidden = 16, num_experts = 3)).to(torch.bfloat16)
    with torch.no_grad():
        for p in reference.parameters():
            p.copy_(torch.randn_like(p, dtype = torch.float32).to(torch.bfloat16))
    ckpt = str(tmp_path / "fp8")
    _write_fp8_checkpoint(reference, ckpt, block)

    loaded = _TinyModel.from_pretrained(ckpt, dtype = torch.bfloat16, device_map = {"": 0})
    assert loaded.experts.weight.dtype == torch.bfloat16
    out = str(tmp_path / "saved")
    loaded.save_pretrained(out, safe_serialization = True)
    saved = load_file(os.path.join(out, "model.safetensors"))

    assert saved["experts.weight"].dtype == E4M3, saved["experts.weight"].dtype
    assert saved["experts.weight_scale_inv"].shape == (3, 2, 2)
    torch.testing.assert_close(
        _reference_dequant(saved["experts.weight"], saved["experts.weight_scale_inv"]),
        loaded.experts.weight.detach().cpu().float(),
        rtol = 0.07, atol = 0.05,
    )
    original = load_file(os.path.join(ckpt, "model.safetensors"))
    assert torch.equal(saved["proj.weight"].view(torch.uint8), original["proj.weight"].view(torch.uint8))
    assert torch.equal(saved["proj.weight_scale_inv"], original["proj.weight_scale_inv"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "FP8 loading needs a CUDA device")
def test_from_pretrained_gives_the_dequantized_experts(tmp_path):
    torch.manual_seed(0)
    block = (8, 8)
    reference = _TinyModel(_TinyConfig(hidden = 16, num_experts = 3)).to(torch.bfloat16)
    with torch.no_grad():
        for p in reference.parameters():
            p.copy_(torch.randn_like(p, dtype = torch.float32).to(torch.bfloat16))
    ckpt = str(tmp_path / "fp8")
    _write_fp8_checkpoint(reference, ckpt, block)

    loaded = _TinyModel.from_pretrained(ckpt, dtype = torch.bfloat16, device_map = {"": 0})

    expert_w = loaded.experts.weight
    assert expert_w.dtype == torch.bfloat16 and expert_w.shape == (3, 16, 16)
    q, s = _block_quantize(reference.experts.weight.detach().float(), block)
    torch.testing.assert_close(expert_w.detach().cpu().float(), _reference_dequant(q, s).to(torch.bfloat16).float())
    assert not torch.allclose(expert_w.detach().cpu().float(), q.float().to(torch.bfloat16).float())

    assert isinstance(loaded.proj, FP8Linear)
    assert loaded.proj.weight.dtype == E4M3
    torch.testing.assert_close(loaded.proj.weight_scale_inv.detach().cpu().float(), _block_quantize(reference.proj.weight.detach().float(), block)[1])

    assert isinstance(loaded.vis, FP8Linear)
    assert bool((loaded.vis.weight_scale_inv.detach().cpu() == 1).all())

    # Experts only: FP8Linear's forward needs the `kernels` package.
    x = torch.randn(4, 16, dtype = torch.bfloat16)
    with torch.no_grad():
        want = reference.experts(x, expert_id = 1).float()
        got = loaded.experts(x.to("cuda:0"), expert_id = 1).float().cpu()
    torch.testing.assert_close(got, want, rtol = 0.15, atol = 0.15 * want.abs().max().item())
    with torch.no_grad():
        wrong = F.linear(x.float(), q[1].float())
    assert not torch.allclose(wrong, want, rtol = 0.15, atol = 0.15 * want.abs().max().item())


def test_an_fp4_packed_weight_is_not_marked_for_fp8_requantization():
    model = _Holder()
    op = _make_op(Fp8Dequantize)(_quantizer())
    packed = torch.zeros(8, 4, dtype = torch.int8)
    scale = torch.ones(4, 4)
    try:
        op.convert({"weight$": [packed], "weight_scale_inv": [scale]}, full_layer_name = "experts.weight", model = model)
    except Exception:
        pass
    assert "experts.weight" not in _dequantized_targets(model)
    fp8 = torch.zeros(8, 8).to(E4M3)
    op.convert({"weight$": [fp8], "weight_scale_inv": [scale]}, full_layer_name = "experts.weight", model = model)
    assert "experts.weight" in _dequantized_targets(model)


def test_a_uint8_scale_does_not_read_as_a_packed_weight():
    model = _Holder()
    op = _make_op(Fp8Dequantize)(_quantizer())
    fp8 = torch.zeros(8, 8).to(E4M3)
    e8m0 = torch.full((4, 4), 127, dtype = torch.uint8)
    op.convert({"weight$": [fp8], "weight_scale_inv": [e8m0]}, full_layer_name = "experts.weight", model = model)
    assert "experts.weight" in _dequantized_targets(model)


def test_older_transformers_dequant_and_requant_land_in_the_right_dtype_and_names(monkeypatch):
    """transformers 5.8 - 5.11 dequantize to float32 and name a bare `weight`'s scale `weight.weight_scale_inv`."""
    model = _Holder()
    op = _make_op(Fp8Dequantize)(_quantizer())
    real = Fp8Dequantize._dequantize_one
    monkeypatch.setattr(
        Fp8Dequantize, "_dequantize_one",
        lambda self, q, s, **kw: real(self, q, s, **kw).float(),
    )
    q, scale = _block_quantize(torch.randn(3, 8, 8), (4, 4))
    out = op.convert({"weight$": [q], "weight_scale_inv": [scale]}, full_layer_name = "experts.weight", model = model)
    assert out["experts.weight"].dtype == torch.bfloat16

    reverse = op.reverse_op
    old_quantize_one = type(reverse)._quantize_one

    def quantize_one_5_8(self, key, value):
        res = old_quantize_one(self, key, value)
        return {(k.replace("weight_scale_inv", "weight.weight_scale_inv") if key == "weight" else k): v for k, v in res.items()}

    monkeypatch.setattr(type(reverse), "_quantize_one", quantize_one_5_8)
    saved = reverse.convert({"weight": [out["experts.weight"]]}, full_layer_name = "experts.weight", model = model)
    assert set(saved) == {"experts.weight", "experts.weight_scale_inv"}
