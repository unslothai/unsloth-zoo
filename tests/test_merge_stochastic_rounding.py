# SPDX-License-Identifier: AGPL-3.0-or-later
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Merged weights round to nearest, except in layers where that would drop part of the LoRA: those round at random."""

from __future__ import annotations

import os

import pytest
import torch

import _merge_e2e_helpers as H
from unsloth_zoo import saving_utils as S


DTYPES = [torch.bfloat16, torch.float16]
DELTA = 2.0 ** -16


def _gap_up(r):
    bits = r.view(torch.int16).to(torch.int32)
    return ((bits + 1).to(torch.int16).view(r.dtype).float() - r.float())


@pytest.mark.parametrize("dtype", DTYPES)
def test_representable_values_are_unchanged(dtype):
    x = (torch.randn(4096) * 0.05).to(dtype)
    x[:4] = torch.tensor([0.0, -0.0, 1.0, -2.0], dtype=dtype)
    out = S._stochastic_round(x.float(), dtype, "k")
    assert out.dtype == dtype
    assert torch.equal(out.view(torch.int16), x.view(torch.int16))


@pytest.mark.parametrize("dtype", DTYPES)
def test_rounds_to_a_neighbour_and_is_unbiased(dtype):
    base = torch.full((1 << 20,), 1.0, dtype=dtype)
    ulp = float(_gap_up(base[:1]))
    for frac in (0.1, 0.25, 0.5, 0.8):
        x = base.float() + frac * ulp
        out = S._stochastic_round(x, dtype, f"unbiased.{frac}").float()
        assert set(out.unique().tolist()) <= {1.0, 1.0 + ulp}
        se = (frac * (1 - frac) / x.numel()) ** 0.5
        assert abs(float((out - 1.0).mean()) / ulp - frac) < 6 * se
    # Below zero, across a binade edge (the gap below 1.0 is half the gap above).
    x = torch.full((1 << 20,), -1.0) - 0.3 * ulp
    out = S._stochastic_round(x, dtype, "neg").float()
    assert set(out.unique().tolist()) <= {-1.0, -1.0 - ulp}
    x = torch.full((1 << 20,), 1.0) - 0.2 * ulp  # 0.4 of the lower gap
    out = S._stochastic_round(x, dtype, "edge").float()
    assert abs(float(out.mean()) - float(x.mean())) < 6 * (0.24 / x.numel()) ** 0.5 * ulp / 2


@pytest.mark.parametrize("dtype", DTYPES)
def test_deterministic_per_key(dtype):
    x = torch.randn(3, 1000) * 0.02 + torch.randn(3, 1000) * 1e-6
    a = S._stochastic_round(x, dtype, "model.layers.0.q_proj.weight")
    b = S._stochastic_round(x, dtype, "model.layers.0.q_proj.weight")
    c = S._stochastic_round(x, dtype, "model.layers.1.q_proj.weight")
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert not torch.equal(a.view(torch.int16), c.view(torch.int16))
    assert a.shape == x.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", DTYPES)
def test_gpu_deterministic_neighbour_and_unbiased(dtype):
    x16 = (torch.randn(1 << 20, device="cuda") * 0.02).to(dtype)
    assert torch.equal(S._stochastic_round(x16.float(), dtype, "g").view(torch.int16), x16.view(torch.int16))
    base = torch.full((1 << 20,), 1.0, dtype=dtype, device="cuda")
    ulp = float(_gap_up(base[:1]))
    x = base.float() + 0.25 * ulp
    a = S._stochastic_round(x, dtype, "g")
    b = S._stochastic_round(x, dtype, "g")
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert set(a.float().unique().tolist()) <= {1.0, 1.0 + ulp}
    assert abs(float((a.float() - 1.0).mean()) / ulp - 0.25) < 6 * (0.1875 / x.numel()) ** 0.5


def test_mode_switch(monkeypatch):
    x = torch.full((4096,), 1.0) + 2.0 ** -10  # a quarter of a bf16 ulp above 1.0
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    assert S._merge_rounding_mode() == S._MERGE_ROUNDING_DEFAULT
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    assert S._round_merged_weight(x, torch.bfloat16, "k") is x
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "stochastic")
    out = S._round_merged_weight(x, torch.bfloat16, "k")
    assert out.dtype == torch.bfloat16 and bool((out.float() != 1.0).any())
    assert S._round_merged_weight(x, torch.float32, "k") is x
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "auto")
    assert S._merge_rounding_mode() == "auto"
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "bogus")
    with pytest.warns(UserWarning):
        assert S._merge_rounding_mode() == "nearest"


def _merge_tiny_delta(tmp_path, tag, mode, monkeypatch):
    """Merge a bf16 tiny llama whose LoRA delta is DELTA everywhere: below half a bf16 ulp wherever |W| >= 2**-7."""
    H.set_offline_cpu_env()
    spec = H.make_spec("llama")
    base_dir = os.path.join(str(tmp_path), "base")
    if not os.path.isdir(base_dir):
        H.build_and_save_base(spec, base_dir, dtype=torch.bfloat16)
    model = H.build_and_save_base(spec, os.path.join(str(tmp_path), f"scratch_{tag}"), dtype=torch.bfloat16)
    model.config._name_or_path = base_dir
    peft_model = H.attach_lora(model, spec, "full")
    deltas = {}
    with torch.no_grad():
        for name, mod in H._iter_lora_modules(peft_model):
            key = H._module_to_key(name, None)
            A = mod.lora_A["default"].weight; B = mod.lora_B["default"].weight; s = float(mod.scaling["default"])
            B.zero_(); A.zero_()
            B[:, :1] = 1.0; A[:1, :] = DELTA / s
            deltas[key] = s * (B.float() @ A.float())
    if mode is None:
        monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    else:
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
    out_dir = os.path.join(str(tmp_path), f"merged_{tag}")
    H.run_merge(peft_model, base_dir, out_dir, save_dtype=torch.bfloat16)
    return H.read_safetensors_dir(base_dir), H.read_safetensors_dir(out_dir), deltas


def _bits(x):
    return x.contiguous().view(torch.int16)


def _set_deltas(model, strong):
    """`strong(i)`: layer i gets a LoRA of a few percent of its weight (nearest keeps it), else DELTA everywhere (lost)."""
    names = {True: set(), False: set()}
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for i, (name, mod) in enumerate(H._iter_lora_modules(model)):
            a, b = mod.lora_A["default"].weight, mod.lora_B["default"].weight
            per_expert = a.shape[0] // (H._EXPERTS if getattr(mod, "parameter_name", None) else 1)
            if strong(i):
                a.copy_(torch.randn(a.shape, generator=gen)); b.copy_(torch.randn(b.shape, generator=gen) * 0.02)
            else:
                a.fill_(DELTA / per_expert / mod.scaling["default"]); b.fill_(1.0)
            names[bool(strong(i))].add(name)
    return names


def _save_in_every_mode(model, base_dir, tmp_path, dtype, monkeypatch):
    saved = {}
    for mode in ("default", "nearest", "stochastic"):
        if mode == "default": monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
        else: monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
        out = os.path.join(str(tmp_path), mode)
        H.run_merge(model, base_dir, out, save_dtype=dtype)
        saved[mode] = H.read_safetensors_dir(out)
    return saved


def test_each_layer_of_a_model_gets_its_own_rounding(tmp_path, monkeypatch):
    H.set_offline_cpu_env()
    spec = H.make_spec("llama")
    base_dir = os.path.join(str(tmp_path), "base")
    model = H.attach_lora(H.build_and_save_base(spec, base_dir, dtype=torch.bfloat16), spec, "full")
    names = _set_deltas(model, lambda i: i % 2 == 0)
    saved = _save_in_every_mode(model, base_dir, tmp_path, torch.bfloat16, monkeypatch)
    assert names[True] and names[False]
    for strong, want in ((True, "nearest"), (False, "stochastic")):
        for key in (H._module_to_key(name, None) for name in names[strong]):
            assert not torch.equal(_bits(saved["nearest"][key]), _bits(saved["stochastic"][key])), key
            assert torch.equal(_bits(saved["default"][key]), _bits(saved[want][key])), key


@pytest.mark.parametrize("strong", [True, False])
@pytest.mark.parametrize("model_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("family", ["qwen3_moe", "gpt_oss", "gemma4", "qwen3_5_moe"])
def test_expert_weights_round_by_the_strength_of_their_lora(family, model_dtype, strong, tmp_path, monkeypatch):
    if not H.family_available(family):
        pytest.skip(reason=f"the installed transformers has no {family} model type")
    H.set_offline_cpu_env()
    spec = H.make_spec(family)
    base_dir = os.path.join(str(tmp_path), "base")
    model = H.attach_lora(H.build_and_save_base(spec, base_dir, dtype=torch.bfloat16), spec, "expert_only", r=4, lora_alpha=4)
    _set_deltas(model, lambda i: strong)
    saved = _save_in_every_mode(model, base_dir, tmp_path, model_dtype, monkeypatch)
    experts = [k for k, v in saved["default"].items() if "experts." in k and v.dim() >= 2 and "bias" not in k]
    assert experts
    for key in experts:
        assert not torch.equal(_bits(saved["nearest"][key]), _bits(saved["stochastic"][key])), key
        assert torch.equal(_bits(saved["default"][key]), _bits(saved["nearest" if strong else "stochastic"][key])), key


@pytest.mark.parametrize("kind", ["linear", "conv1d", "dora", "more_rows"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_the_share_is_taken_from_the_weight_the_lora_was_added_to(kind, dtype, monkeypatch):
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    gen = torch.Generator().manual_seed(1)
    base = (torch.randn(600, 320, generator=gen) * 0.05).to(dtype)
    for strong in (True, False):
        a, b = torch.randn(4, 320, generator=gen), torch.randn(600, 4, generator=gen) * (0.02 if strong else 1e-6)
        stats = S.LoraStats(module=None, lora_A=a, lora_B=b, alpha=1.0)
        W = base
        if kind == "conv1d":
            stats.fan_in_fan_out, W = True, base.t()
        elif kind == "dora":
            stats.magnitude = torch.linalg.norm(base.float() + b @ a, dim=1)
        elif kind == "more_rows":
            W = base[:590]
        merged = S._merge_lora(W, stats, "k")
        exact = merged.clone()
        got = S._store_merged(merged, dtype, "k")
        assert got.dtype == dtype
        assert torch.equal(_bits(got), _bits(exact.to(dtype))) is strong
        if not strong:
            assert torch.equal(_bits(got), _bits(S._stochastic_round(exact, dtype, "k")))


def test_a_weight_without_a_known_base_rounds_at_random(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    x = torch.full((64, 64), 1.0) + 2.0 ** -10
    assert torch.equal(S._store_merged(x, torch.bfloat16, "k"), S._stochastic_round(x, torch.bfloat16, "k"))


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_light_lora_in_a_few_rows_is_not_lost(dtype, monkeypatch):
    """An embedding LoRA moves only the tokens it saw, which the sampled rows can miss or hit just once."""
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    base = torch.full((4096, 64), 1.0, dtype=dtype)
    for hit in (False, True):
        b = torch.zeros(4096, 1)
        b[1:4096:512] = 2.0 ** -13
        if hit: b[0] = 0.5
        stats = S.LoraStats(module=None, lora_A=torch.ones(1, 64), lora_B=b, alpha=1.0)
        merged = S._merge_lora(base, stats, "k")
        want = S._stochastic_round(merged.clone(), dtype, "k").cpu()
        got = S._store_merged(merged, dtype, "k").cpu()
        assert torch.equal(_bits(got), _bits(want))
        assert bool((got[1:4096:512] != 1.0).any())
        untouched = b[:, 0] == 0
        assert torch.equal(_bits(got[untouched]), _bits(base[untouched]))


@pytest.mark.parametrize("dequant_base", [False, True])
def test_a_stack_with_some_expert_loras_rounds_at_random(dequant_base, tmp_path, monkeypatch):
    """Only expert 1 has a LoRA, or the LoRAs land on another base than the file's: the share is then unknown."""
    from collections import defaultdict
    from safetensors.torch import load_file, save_file
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    prefix = "model.layers.0.mlp.experts"
    base = (torch.randn(2, 96, 128, generator=torch.Generator().manual_seed(0)) * 0.05).to(torch.bfloat16)
    lora = defaultdict(lambda: None)
    for i in ((0, 1) if dequant_base else (1,)):
        a, b = torch.randn(4, 96), torch.randn(128, 4) * 0.02
        lora[f"{prefix}.down_projs.{i}"] = S.LoraStats(module=None, lora_A=a, lora_B=b, alpha=1.0)
    seen, real = [], S._stochastic_round
    monkeypatch.setattr(S, "_stochastic_round", lambda W, dtype, key: seen.append(key) or real(W, dtype, key))
    save_file({f"{prefix}.down_proj": base}, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    S._merge_and_overwrite_lora(str(tmp_path), "model.safetensors", lora, torch.bfloat16, "GptOssForCausalLM",
                                use_dequant_base=dequant_base)
    got = load_file(str(tmp_path / "model.safetensors"))[f"{prefix}.down_proj"]
    assert seen == [f"{prefix}.down_proj"]
    assert torch.equal(got[0], base[0]) is not dequant_base


def test_sub_ulp_delta_vanishes_with_nearest_and_survives_by_default(tmp_path, monkeypatch):
    base, rtn, deltas = _merge_tiny_delta(tmp_path, "rtn", "nearest", monkeypatch)
    _, sr, _ = _merge_tiny_delta(tmp_path, "sr", None, monkeypatch)
    _, sr2, _ = _merge_tiny_delta(tmp_path, "sr2", "stochastic", monkeypatch)
    got_sum = want_sum = 0.0
    checked = 0
    for key, d in deltas.items():
        W = base[key].float()
        big = W.abs() >= 2.0 ** -7  # half a bf16 ulp there is >= 2**-15 > DELTA
        if not bool(big.any()):
            continue
        checked += int(big.sum())
        # Round to nearest: the whole delta is lost on those elements.
        assert torch.equal(rtn[key][big], base[key][big])
        got = (sr[key].float() - W)[big]
        assert bool(((got == 0) | (got > 0)).all())
        got_sum += float(got.double().sum()); want_sum += float(d[big].double().sum())
        assert torch.equal(sr[key].view(torch.int16), sr2[key].view(torch.int16))
    assert checked >= 10000, checked
    # The delta survives on average (binomial noise over >= 10k elements is a few percent).
    assert abs(got_sum / want_sum - 1.0) < 0.1, got_sum / want_sum
    for key in base:
        if key not in deltas:
            assert torch.equal(sr[key].view(torch.int16), base[key].view(torch.int16))


def _flat_lora(shape_a, shape_b):
    return torch.full(shape_a, DELTA / 4), torch.ones(shape_b)


def _kept(got, base):
    base, got = base.float(), got.float()
    big = base.abs() >= 2.0 ** -7
    assert int(big.sum()) >= 1000
    return float((got - base)[big].double().mean()) / DELTA


@pytest.mark.parametrize("model_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("family", ["qwen3_moe", "gpt_oss", "gemma4", "qwen3_5_moe"])
def test_expert_weights_keep_a_sub_ulp_delta(family, model_dtype, tmp_path, monkeypatch):
    """float16: a model loaded on a GPU without bf16 (T4) saves into a bf16 checkpoint."""
    if not H.family_available(family):
        pytest.skip(reason=f"the installed transformers has no {family} model type")
    H.set_offline_cpu_env()
    spec = H.make_spec(family)
    base_dir = os.path.join(str(tmp_path), "base")
    model = H.attach_lora(H.build_and_save_base(spec, base_dir, dtype=torch.bfloat16), spec, "expert_only", r=4, lora_alpha=4)
    with torch.no_grad():
        for _, mod in H._iter_lora_modules(model):
            a, b = mod.lora_A["default"].weight, mod.lora_B["default"].weight
            per_expert = a.shape[0] // (H._EXPERTS if getattr(mod, "parameter_name", None) else 1)
            a.fill_(DELTA / per_expert / mod.scaling["default"]); b.fill_(1.0)
    base, saved = H.read_safetensors_dir(base_dir), {}
    for mode in ("nearest", "stochastic", "again"):
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest" if mode == "nearest" else "stochastic")
        out = os.path.join(str(tmp_path), mode)
        H.run_merge(model, base_dir, out, save_dtype=model_dtype)
        saved[mode] = H.read_safetensors_dir(out)
    experts = [k for k in base if "experts." in k and base[k].dim() >= 2 and "bias" not in k]
    assert experts
    for key in experts:
        assert saved["stochastic"][key].dtype == torch.bfloat16
        assert _kept(saved["nearest"][key], base[key]) == 0.0, key
        assert abs(_kept(saved["stochastic"][key], base[key]) - 1.0) < 0.35, key
        assert torch.equal(saved["stochastic"][key].view(torch.int16), saved["again"][key].view(torch.int16)), key


@pytest.mark.parametrize("writer", ["mxfp4", "fp8"])
def test_16bit_layers_of_a_quantized_checkpoint_keep_a_sub_ulp_delta(writer, tmp_path, monkeypatch):
    from collections import defaultdict
    from safetensors.torch import load_file, save_file
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    name = "model.layers.0.self_attn.q_proj"
    base = (torch.randn(256, 256) * 0.05).to(torch.bfloat16)
    save_file({name + ".weight": base}, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    a, b = _flat_lora((4, 256), (256, 4))
    lora = defaultdict(lambda: None, {name: S.LoraStats(module=None, lora_A=a, lora_B=b, alpha=1.0)})
    getattr(S, f"_merge_and_overwrite_lora_{writer}")(
        str(tmp_path), "model.safetensors", lora, torch.bfloat16, "GptOssForCausalLM")
    got = load_file(str(tmp_path / "model.safetensors"))[name + ".weight"]
    assert got.dtype == torch.bfloat16
    assert abs(_kept(got, base) - 1.0) < 0.1


@pytest.mark.parametrize("scale_kind", ["power_of_two", "bfloat16", "float32"])
def test_fp8_layers_keep_a_sub_ulp_delta(scale_kind, tmp_path, monkeypatch):
    """Power-of-two (e8m0) and bf16 scales decode onto the bf16 grid, where round to nearest drops the delta."""
    from collections import defaultdict
    from safetensors.torch import load_file, save_file
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    name = "model.layers.0.self_attn.q_proj"
    raw = torch.randn(256, 256) * 0.05
    scale = raw.abs().amax(1, keepdim=True) / 448
    if scale_kind == "power_of_two":
        scale = 2.0 ** torch.ceil(torch.log2(scale))
    elif scale_kind == "bfloat16":
        scale = scale.to(torch.bfloat16)
    packed = (raw / scale.float()).to(torch.float8_e4m3fn)
    save_file({name + ".weight": packed, name + ".weight_scale": scale}, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    a, b = _flat_lora((4, 256), (256, 4))
    lora = defaultdict(lambda: None, {name: S.LoraStats(module=None, lora_A=a, lora_B=b, alpha=1.0)})
    S._merge_and_overwrite_lora_fp8(str(tmp_path), "model.safetensors", lora, torch.bfloat16, "LlamaForCausalLM")
    got = load_file(str(tmp_path / "model.safetensors"))[name + ".weight"]
    assert abs(_kept(got, packed.float() * scale.float()) - 1.0) < 0.15


def test_per_expert_lora_on_packed_experts_keeps_a_sub_ulp_delta(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising=False)
    base = (torch.randn(2, 96, 128) * 0.05).to(torch.bfloat16)
    a, b = _flat_lora((4, 96), (128, 4))
    lora = {f"model.layers.0.mlp.experts.down_projs.{i}": S.LoraStats(module=None, lora_A=a, lora_B=b, alpha=1.0) for i in range(2)}
    got = base.clone()
    assert S._fold_perexpert_lora_into_fused(got, "model.layers.0.mlp.experts.down_proj", lora) == 2
    assert abs(_kept(got, base) - 1.0) < 0.1
