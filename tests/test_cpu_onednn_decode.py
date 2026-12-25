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

import pytest
import torch

pytest.importorskip("transformers")

from unsloth_zoo.cpu import loader, onednn_decode, runtime  # noqa: E402

_DTYPES = [d for d in (torch.bfloat16, torch.float32) if onednn_decode._available(d)]
if not _DTYPES:
    pytest.skip("no oneDNN packed inner product on this CPU", allow_module_level = True)


@pytest.fixture(params = _DTYPES, ids = str)
def dtype(request, monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_ONEDNN_DECODE", raising = False)
    monkeypatch.setenv("UNSLOTH_CPU_FP16_DECODE", "0")
    monkeypatch.setenv("UNSLOTH_CPU_ROLLOUT_BF16_CACHE", "0")
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: request.param == torch.bfloat16)
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)
    onednn_decode.ENGAGED[0] = 0
    return request.param


def _model(dtype, train = True):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 96, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128)
    model = LlamaForCausalLM(config).to(dtype)
    for param in model.parameters():
        param.requires_grad_(False)
    loader.FastCPUModel._attach(model)
    return model.train(train)


def _generate(model, rows = 4, prompt = 5, new = 8):
    ids = torch.randint(1, 96, (rows, prompt), generator = torch.Generator().manual_seed(0))
    out = model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), do_sample = False, max_new_tokens = new,
                         min_new_tokens = new, pad_token_id = 0, output_logits = True, return_dict_in_generate = True)
    return out.sequences, torch.stack(out.logits)


def _packs(model):
    return [m for m in model.modules() if m in onednn_decode._PACKS]


def test_same_rollout_from_packs_built_once(dtype, monkeypatch):
    model = _model(dtype)
    monkeypatch.setenv("UNSLOTH_CPU_ONEDNN_DECODE", "0")
    tokens, logits = _generate(model)
    assert onednn_decode.ENGAGED[0] == 0 and not _packs(model)
    monkeypatch.delenv("UNSLOTH_CPU_ONEDNN_DECODE")
    tokens2, logits2 = _generate(model)
    assert torch.equal(tokens, tokens2)
    if dtype == torch.bfloat16:
        assert torch.equal(logits, logits2)
    else:
        torch.testing.assert_close(logits, logits2, rtol = 1e-4, atol = 1e-4)
    assert onednn_decode.ENGAGED[0] >= 15 * 7 and len(_packs(model)) == 15
    assert not any("forward" in m.__dict__ for m in model.modules())
    monkeypatch.setattr(onednn_decode, "_pack", lambda *a: pytest.fail("packed again"))
    assert torch.equal(_generate(model)[0], tokens)


def test_a_changed_weight_is_packed_again(dtype):
    model = _model(dtype)
    _generate(model)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(-1.5)
    want = _generate(_model_like(model, dtype))[0]
    assert torch.equal(_generate(model)[0], want)


def _model_like(model, dtype):
    other = _model(dtype)
    other.load_state_dict(model.state_dict())
    return other


@pytest.mark.parametrize("case", ["one row", "eval", "wide", "ram"])
def test_calls_that_keep_the_stock_path(dtype, monkeypatch, case):
    if case == "ram":
        monkeypatch.setattr(runtime, "available_ram", lambda: 1024)
    model = _model(dtype, train = case != "eval")
    _generate(model, rows = {"one row": 1, "wide": 65}.get(case, 4))
    assert onednn_decode.ENGAGED[0] == 0 and not _packs(model)


def test_part_of_the_weights_when_ram_is_short(dtype, monkeypatch):
    model = _model(dtype)
    first = model.model.layers[0].self_attn.q_proj.weight.numel() * dtype.itemsize
    monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 0)
    monkeypatch.setattr(runtime, "available_ram", lambda: int(first / onednn_decode._RAM_SHARE))
    with onednn_decode.onednn_decode(model, 4) as ctx:
        assert ctx.active == 1


def test_the_ram_share_covers_packs_kept_from_earlier_rollouts(dtype, monkeypatch):
    model = _model(dtype)
    total = sum(m.weight.numel() for m, _, _ in onednn_decode._candidates(model)) * dtype.itemsize
    def held():
        return sum(m.weight.numel() for m in _packs(model)) * dtype.itemsize
    monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 0)
    monkeypatch.setattr(runtime, "available_ram", lambda: 2 * total - held())
    for _ in range(4):
        _generate(model)
        assert 0 < held() <= onednn_decode._RAM_SHARE * 2 * total


def test_no_packs_for_weights_that_compute_in_another_dtype(dtype):
    other = torch.float32 if dtype == torch.bfloat16 else torch.bfloat16
    model = _model(other)
    _generate(model)
    assert onednn_decode.ENGAGED[0] == 0 and not _packs(model)


@pytest.mark.skipif(torch.bfloat16 not in _DTYPES, reason = "bf16 packs are off on this CPU")
def test_a_float32_model_under_bf16_autocast_reads_bf16_packs(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_ROLLOUT_BF16_CACHE", "0")
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: True)
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)
    model = _model(torch.float32)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        monkeypatch.setenv("UNSLOTH_CPU_ONEDNN_DECODE", "0")
        tokens, logits = _generate(model)
        monkeypatch.delenv("UNSLOTH_CPU_ONEDNN_DECODE")
        onednn_decode.ENGAGED[0] = 0
        tokens2, logits2 = _generate(model)
    assert onednn_decode.ENGAGED[0] > 0 and torch.equal(tokens, tokens2) and torch.equal(logits, logits2)


@pytest.mark.skipif(torch.float32 not in _DTYPES, reason = "no fp32 packs on this CPU")
@pytest.mark.parametrize("fits", [False, True])
def test_packs_of_some_layers_do_not_replace_the_fp32_copy(monkeypatch, fits):
    from unsloth_zoo.cpu.ops import Bf16StoredLinear, store_frozen_linears_in_bf16
    monkeypatch.delenv("UNSLOTH_CPU_ONEDNN_DECODE", raising = False)
    monkeypatch.setenv("UNSLOTH_CPU_FP16_DECODE", "0")
    model = _model(torch.bfloat16)
    assert store_frozen_linears_in_bf16(model) == 14
    model._unsloth_frozen_bf16_storage = True
    total = 4 * sum(m.weight.numel() for m, _, _ in onednn_decode._candidates(model))
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: False)
    monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 0)
    monkeypatch.setattr(runtime, "available_ram", lambda: total * (8 if fits else 2))
    monkeypatch.setattr(loader, "_frozen_bf16_mode", lambda model: "training")
    monkeypatch.setattr(loader, "_fp32_rollout_fits", lambda *a: True)
    seen = set()
    layer = model.model.layers[0].mlp.down_proj
    model.model.embed_tokens.register_forward_hook(lambda *a: seen.add(layer.weight.dtype))
    _generate(model)
    assert isinstance(layer, Bf16StoredLinear) and layer.weight.dtype == torch.bfloat16
    assert seen == {torch.bfloat16 if fits else torch.float32} and len(_packs(model)) == (15 if fits else 0)


def test_gradients_and_other_dtypes_use_the_weight(dtype):
    model = _model(dtype)
    q = model.model.layers[0].self_attn.q_proj
    with onednn_decode.onednn_decode(model, 4) as ctx:
        assert ctx.active == 15
        x = torch.randn(4, 32, dtype = dtype, requires_grad = True)
        q(x).sum().backward()
        assert x.grad is not None and onednn_decode.ENGAGED[0] == 0
        with torch.no_grad():
            assert torch.equal(q(torch.randn(65, 32, dtype = dtype)).isfinite().all(), torch.tensor(True))
            assert onednn_decode.ENGAGED[0] == 0
            q(x)
            assert onednn_decode.ENGAGED[0] == 1
    assert loader.FastCPUModel.for_inference(model) is model and not _packs(model)


@pytest.mark.parametrize("kind", ["gguf", "bnb"])
def test_models_with_packed_layers_take_no_ram(dtype, kind):
    model = _model(dtype)
    layer = model.model.layers[0].mlp.down_proj
    if kind == "gguf":
        layer._unsloth_gguf_packed_linear = True
    else:
        layer.__class__ = type("Linear4bit", (torch.nn.Linear,), {})
    _generate(model)
    assert onednn_decode.ENGAGED[0] == 0 and not _packs(model)


def test_packs_for_another_number_of_rows_take_the_room_of_the_old_ones(dtype, monkeypatch):
    model, kept = _model(dtype), runtime._KeptBesideSteps()
    monkeypatch.setattr(runtime, "kept_beside_steps", kept)
    kept.reset(training = True)
    size = dtype.itemsize * sum(m.weight.numel() for m, _, _ in onednn_decode._candidates(model))
    kept.note(runtime._step_leaves() + size)
    for rows in (2, 4, 2, 4):
        with onednn_decode.onednn_decode(model, rows):
            assert len(_packs(model)) == 15 and kept.low == runtime._step_leaves() and not kept.as_before
