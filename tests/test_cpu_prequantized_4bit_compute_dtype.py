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

"""A pre-quantized bitsandbytes checkpoint (-bnb-4bit) stores bfloat16 as its compute dtype. On a CPU without native
bf16 the load must still compute in float32: every matmul was emulated there (Qwen3-0.6B LoRA: 405 s per step on an
EPYC 7763)."""

import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _Tok:
    pad_token = eos_token = "</s>"
    pad_token_id = eos_token_id = 1
    padding_side = "right"

    def __len__(self):
        return 64


class _Matmuls(TorchDispatchMode):
    """Dtypes of every matmul / attention input."""

    def __init__(self):
        super().__init__()
        self.dtypes = set()

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        if any(key in str(func) for key in ("mm", "linear", "attention")):
            self.dtypes |= {a.dtype for a in args if isinstance(a, torch.Tensor) and a.is_floating_point()}
        return func(*args, **(kwargs or {}))


@pytest.fixture(scope = "module")
def bnb():
    from unsloth_zoo.cpu.runtime import cpu_bnb_4bit_supported
    if not cpu_bnb_4bit_supported():
        pytest.skip("no working bitsandbytes CPU 4-bit backend on this host")
    import bitsandbytes
    return bitsandbytes


def _checkpoint(path, compute_dtype = torch.bfloat16, storage = torch.uint8, tied = False):
    from transformers import BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
                         num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
                         tie_word_embeddings = tied)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(path / "dense")
    quantized = LlamaForCausalLM.from_pretrained(
        path / "dense", torch_dtype = torch.bfloat16, device_map = "cpu", quantization_config = BitsAndBytesConfig(
            load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = True,
            bnb_4bit_compute_dtype = compute_dtype, bnb_4bit_quant_storage = storage))
    quantized.save_pretrained(path / "tiny-bnb-4bit")
    return str(path / "tiny-bnb-4bit")


def _load(monkeypatch, path, native, dtype = None):
    import transformers
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: native)
    monkeypatch.setattr(loader, "cpu_fp16_supported", lambda: False, raising = False)
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    # Too little for a float32 copy of the whole model: 4-bit weights stay packed, so that must not matter.
    monkeypatch.setattr(loader, "available_ram", lambda: 1 << 19)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    model, _ = loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, dtype = dtype)
    layers = [m for m in model.modules() if type(m).__name__ == "Linear4bit"]
    assert len(layers) == 7
    return loader, model, layers


def _dense_dtypes(model):
    return {p.dtype for p in model.parameters() if type(p).__name__ != "Params4bit"}


@pytest.mark.parametrize("dtype", [None, torch.bfloat16, "auto"], ids = str)
def test_prequantized_4bit_trains_in_float32_without_native_bf16(bnb, monkeypatch, tmp_path, dtype):
    loader, model, layers = _load(monkeypatch, _checkpoint(tmp_path), False, dtype)
    assert {m.compute_dtype for m in layers} == {torch.float32}
    assert _dense_dtypes(model) == {torch.float32}
    model = loader.FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4)
    ids = torch.arange(2, 18)[None]
    with _Matmuls() as seen:
        model(input_ids = ids, labels = ids).loss.backward()
    assert seen.dtypes == {torch.float32}


@pytest.mark.parametrize("compute_dtype", [torch.bfloat16, torch.float32], ids = str)
def test_backward_uses_the_forward_weights(bnb, monkeypatch, tmp_path, compute_dtype):
    """The backward decodes in quant_state.dtype: bfloat16 there rounded the weights the float32 forward used."""
    _, _, layers = _load(monkeypatch, _checkpoint(tmp_path, compute_dtype), False)
    x = torch.eye(128).requires_grad_()
    out = layers[0](x)
    grad = torch.randn(out.shape, generator = torch.Generator().manual_seed(0))
    out.backward(grad)
    torch.testing.assert_close(x.grad, grad @ out.detach().t(), rtol = 1e-5, atol = 1e-5)


def test_packed_weights_in_16bit_storage_keep_their_bytes(bnb, monkeypatch, tmp_path):
    import transformers
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("transformers 4 itself casts packed bytes in 16-bit storage to the requested dtype")
    path = _checkpoint(tmp_path, storage = torch.bfloat16)
    _, _, reference = _load(monkeypatch, path, True)
    _, model, layers = _load(monkeypatch, path, False)
    assert {m.compute_dtype for m in layers} == {torch.float32}
    for a, b in zip(reference, layers):
        assert a.weight.dtype == b.weight.dtype
        assert torch.equal(a.weight.data.view(torch.uint8), b.weight.data.view(torch.uint8))


def test_native_bf16_keeps_bfloat16(bnb, monkeypatch, tmp_path):
    _, model, layers = _load(monkeypatch, _checkpoint(tmp_path), True)
    assert {m.compute_dtype for m in layers} == {torch.bfloat16}
    assert _dense_dtypes(model) == {torch.bfloat16}


@pytest.mark.parametrize("dtype", [None, torch.float32, "auto"], ids = str)
def test_native_bf16_leaves_a_float16_checkpoint_alone(bnb, monkeypatch, tmp_path, dtype):
    _, _, layers = _load(monkeypatch, _checkpoint(tmp_path, compute_dtype = torch.float16), True, dtype)
    assert {m.compute_dtype for m in layers} == {torch.float16}


@pytest.mark.parametrize("dtype", [None, "auto"], ids = str)
def test_tied_lm_head_stays_tied(bnb, monkeypatch, tmp_path, dtype):
    _, model, _ = _load(monkeypatch, _checkpoint(tmp_path, tied = True), False, dtype)
    embedding, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    assert head is embedding and head.dtype == torch.float32
    with torch.no_grad():
        embedding.zero_()
    assert not model(input_ids = torch.arange(2, 18)[None]).logits.any()


def test_requested_bfloat16_stays_when_forced(monkeypatch):
    """UNSLOTH_CPU_BF16=1 counts bfloat16 as native: nothing is changed."""
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: True)
    layer = types.new_class("Linear4bit", (torch.nn.Linear,))(4, 4, dtype = torch.bfloat16)
    layer.compute_dtype = torch.bfloat16
    assert loader._compute_4bit_model_in(torch.nn.Sequential(layer), torch.bfloat16) == 0
    assert layer.compute_dtype == layer.weight.dtype == torch.bfloat16
