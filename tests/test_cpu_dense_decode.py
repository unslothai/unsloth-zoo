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

import sys
import threading

import pytest
import torch

transformers = pytest.importorskip("transformers")

from unsloth_zoo.cpu import dense_decode as dd  # noqa: E402
from unsloth_zoo.cpu import loader, runtime  # noqa: E402


class PackedLinear(torch.nn.Linear):
    _unsloth_gguf_packed_linear = True

    def __init__(self, linear):
        torch.nn.Module.__init__(self)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        low, scale = linear.weight.detach().aminmax()[0], 1e-3
        self.low, self.scale = float(low), scale
        codes = ((linear.weight.detach() - low) / scale).round().clamp(0, 255).to(torch.uint8)
        self.weight_packed = torch.nn.Parameter(codes, requires_grad = False)
        self.register_parameter("bias", None)
        self.decodes = 0

    @property
    def weight(self):
        return self.dequantize_weight(torch.float32)

    def dequantize_weight(self, dtype = None):
        self.decodes += 1
        return (self.weight_packed.float() * self.scale + self.low).to(dtype or torch.float32)

    def forward(self, x):
        dtype = torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else x.dtype
        return torch.nn.functional.linear(x.to(dtype), self.dequantize_weight(dtype), self.bias)


def _model(kind):
    config = transformers.LlamaConfig(vocab_size = 64, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                                      num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).float()
    for name, module in list(model.named_modules()):
        if not name.endswith("_proj"):
            continue
        if kind == "gguf":
            new = PackedLinear(module)
        else:
            bnb = pytest.importorskip("bitsandbytes")
            if not runtime.cpu_bnb_4bit_supported():
                pytest.skip("this bitsandbytes has no CPU 4-bit kernels")
            new = bnb.nn.Linear4bit(module.in_features, module.out_features, bias = False, quant_type = "nf4",
                                    compute_dtype = torch.float32, compress_statistics = True)
            new.weight = bnb.nn.Params4bit(module.weight.detach().clone(), requires_grad = False, quant_type = "nf4",
                                           module = new)
            new = new.to("cpu")
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, new)
    for p in model.parameters():
        p.requires_grad_(False)
    model.generation_config.pad_token_id = 0
    loader.FastCPUModel._attach(model)
    return model


def _generate(model, **kwargs):
    ids = torch.arange(1, 13).view(2, 6)
    out = model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), do_sample = False,
                         max_new_tokens = 8, min_new_tokens = 8, output_logits = True, return_dict_in_generate = True, **kwargs)
    return out.sequences, torch.stack(out.logits)


@pytest.fixture(autouse = True)
def _ram(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_DENSE_DECODE", raising = False)
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS", "0")  # tests/test_cpu_kept_rollout_packs.py
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("kind", ["gguf", "bnb"])
def test_same_logits_with_one_decode_per_weight(monkeypatch, kind, train):
    model = _model(kind).train(train)
    monkeypatch.setenv("UNSLOTH_CPU_DENSE_DECODE", "0")
    before = dd.ENGAGED[0]
    tokens, logits = _generate(model)
    assert dd.ENGAGED[0] == before
    packed = [m for m in model.modules() if isinstance(m, PackedLinear)]
    slow = [m.decodes for m in packed]
    for m in packed:
        m.decodes = 0
    monkeypatch.delenv("UNSLOTH_CPU_DENSE_DECODE")
    tokens2, logits2 = _generate(model)
    if kind == "bnb" and not train and dd.ENGAGED[0] == before:
        pytest.skip("bitsandbytes decodes with its own CPU kernel here")
    assert dd.ENGAGED[0] - before == 14 * 8
    assert torch.equal(tokens, tokens2) and torch.equal(logits, logits2)
    if kind == "gguf":
        assert set(slow) == {8} and {m.decodes for m in packed} == {1}
    assert not any("forward" in m.__dict__ for m in model.modules())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_weights_that_do_not_fit_decode_per_token(monkeypatch, dtype):
    model = _model("gguf").train()
    packed = [m for m in model.modules() if isinstance(m, PackedLinear)]
    room = dtype.itemsize * sum(m.in_features * m.out_features for m in packed[:3])
    monkeypatch.setattr(runtime, "available_ram", lambda: int(room / dd._RAM_SHARE) + 8)
    monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 0)
    with dd.dense_decode(model, 8), torch.no_grad():
        for m in packed:
            x = torch.randn(1, m.in_features, dtype = dtype)
            for _ in range(3):
                m(x)
    assert [m.decodes for m in packed] == [1] * 3 + [3] * (len(packed) - 3)
    monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 1 << 30)
    for free in (1 << 30, None):
        monkeypatch.setattr(runtime, "available_ram", lambda: free)
        packed[0].decodes = 0
        with dd.dense_decode(model, 8), torch.no_grad():
            for _ in range(3):
                packed[0](torch.randn(1, packed[0].in_features, dtype = dtype))
        assert packed[0].decodes == 3


def test_a_second_dtype_replaces_the_kept_weight_and_its_ram(monkeypatch):
    model = _model("gguf").train()
    layer = next(m for m in model.modules() if isinstance(m, PackedLinear))
    room = 4 * layer.in_features * layer.out_features
    monkeypatch.setattr(runtime, "available_ram", lambda: int(room / dd._RAM_SHARE) + 8)
    monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 0)
    before = dd.ENGAGED[0]
    with dd.dense_decode(model, 8), torch.no_grad():
        for dtype in (torch.float32, torch.bfloat16, torch.float32):
            layer(torch.randn(1, layer.in_features, dtype = dtype))
    assert dd.ENGAGED[0] == before + 3


@pytest.mark.parametrize("kind", ["gguf", "bnb"])
def test_weights_made_in_inference_mode_still_generate(kind):
    with torch.inference_mode():
        model = _model(kind).train()
    before = dd.ENGAGED[0]
    with torch.inference_mode():
        _generate(model)
    assert dd.ENGAGED[0] == before


def test_gradients_hooks_and_short_calls_keep_the_packed_path(monkeypatch):
    model = _model("gguf").train()
    packed = [m for m in model.modules() if isinstance(m, PackedLinear)]
    with dd.dense_decode(model, 2) as ctx:
        assert ctx.active == 0
    own = packed[0].forward
    packed[0].forward = lambda x: own(x)
    with dd.dense_decode(model, 8) as ctx:
        assert ctx.active == len(packed) - 1
        before = dd.ENGAGED[0]
        x = torch.randn(3, packed[1].in_features)
        with torch.enable_grad():
            packed[1](x)
        assert dd.ENGAGED[0] == before
        with torch.no_grad():
            want = torch.nn.functional.linear(x, packed[1].weight)
            assert torch.equal(packed[1](x), want)
            packed[1].weight_packed.add_(1)
            assert torch.equal(packed[1](x), torch.nn.functional.linear(x, packed[1].weight))
        assert dd.ENGAGED[0] == before + 2
    assert "forward" in packed[0].__dict__ and "forward" not in packed[1].__dict__


def test_an_error_inside_generate_restores_the_modules():
    model = _model("gguf").train()
    with pytest.raises(RuntimeError, match = "stop"):
        with dd.dense_decode(model, 8):
            raise RuntimeError("stop")
    assert not any("forward" in m.__dict__ for m in model.modules())


def test_switching_the_stored_dtype_unpacks_no_packed_layer():
    """get_peft_model, for_inference and for_training run it over every module."""
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.cpu.ops import Bf16StoredLinear, set_bf16_stored_dtype
    model = _model("gguf")
    model.lm_head = torch.nn.Linear(64, 64, bias = False).bfloat16().requires_grad_(False)
    model.lm_head.__class__ = Bf16StoredLinear
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    packed = [m for m in model.modules() if isinstance(m, PackedLinear)]
    for m in packed:
        m.decodes = 0
    assert [set_bf16_stored_dtype(model, dtype) for dtype in (torch.float32, torch.bfloat16)] == [1, 1]
    assert len(packed) == 14 and {m.decodes for m in packed} == {0}


@pytest.mark.parametrize("first_out", [0, 1])
@pytest.mark.parametrize("which", ["dense", "fp16"])
def test_two_answers_that_start_at_once_leave_no_wrapper(monkeypatch, which, first_out):
    """Both have looked for layers before one of them wraps. A wrapper that stays holds the unpacked weights."""
    from unsloth_zoo.cpu import fp16_decode as f16
    barrier = threading.Barrier(2, timeout = 60)
    if which == "dense":
        model = _model("gguf").eval()
        look = dd.dense_decode._eligible
        monkeypatch.setattr(dd.dense_decode, "_eligible", lambda self: (look(self), barrier.wait())[0])
        answers = [dd.dense_decode(model, 8, 2) for _ in range(2)]
    else:
        if not f16.fp16_decode_available():
            pytest.skip("this torch build has no FBGEMM fp16 kernel for this CPU")
        monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: False)
        model = _model("gguf").train()
        model.lm_head.to(torch.bfloat16)
        look = f16._prepare
        monkeypatch.setattr(f16, "_prepare", lambda *args: (look(*args), barrier.wait())[0])
        monkeypatch.setattr(f16, "fp16_decode_wanted", lambda *args: True)
        answers = [f16.fp16_decode(model) for _ in range(2)]
    threads = [threading.Thread(target = answer.__enter__) for answer in answers]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    wrapped = sum("forward" in m.__dict__ for m in model.modules())
    assert wrapped == (14 if which == "dense" else 1)
    assert sorted(len(answer._patched) for answer in answers) == [0, wrapped]
    if which == "fp16":
        assert all(answer.active for answer in answers)  # else generate converts the weights the other one reads
    answers[first_out].__exit__(None, None, None)
    answers[1 - first_out].__exit__(None, None, None)
    assert not any("forward" in m.__dict__ for m in model.modules())


@pytest.mark.skipif(sys.platform == "darwin", reason = "unsloth on a Mac wraps torch.Tensor.to for MLX dtypes, which "
                    "torch.compile(fullgraph = True) cannot trace; Macs train through MLX and never take this path")
@pytest.mark.parametrize("kind", ["bnb", "gguf"])
def test_a_compiled_router_answers_as_before(kind):
    """Transformers 4: Qwen3-MoE and Qwen3-VL-MoE compile their router, a 4-bit layer, as one whole graph."""
    model = _model(kind)
    gate = model.model.layers[0].mlp.gate_proj
    route = torch.compile(lambda x: gate(x).topk(2, dim = -1), dynamic = True, fullgraph = True, backend = "eager")
    x = torch.randn(3, 64)
    with torch.no_grad():
        want = gate(x).topk(2, dim = -1)
        with dd.dense_decode(model, new_tokens = 64, rows = 1) as decode:
            assert decode.active
            plain = gate(x).topk(2, dim = -1)
            got = route(x)
    for y in (plain, got):
        assert torch.equal(y.indices, want.indices) and torch.allclose(y.values, want.values, atol = 1e-6)
