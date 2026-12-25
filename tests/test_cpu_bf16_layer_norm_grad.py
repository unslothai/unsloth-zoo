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

"""CPU training of bfloat16 weights: a LayerNorm's weight and bias gradients are added up in float32. torch's CPU kernel
adds them up in bfloat16, one sum per thread, which stops growing."""

import pytest
import torch
import torch.nn.functional as F

from unsloth_zoo.cpu import ops

ROWS, WIDTH = 4096, 32
BF16, F32, F64 = torch.bfloat16, torch.float32, torch.float64


class Nemotron(torch.nn.LayerNorm):
    """Nemotron stores its weight minus 1, so F.layer_norm gets a computed tensor."""

    def forward(self, input):
        return F.layer_norm(input, self.normalized_shape, self.weight + 1, self.bias, self.eps)


@pytest.fixture
def stock(monkeypatch):
    for name in ("embedding", "layer_norm"):
        function = getattr(torch, name)
        monkeypatch.setattr(torch, name, getattr(function, "__wrapped__", function))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _run(dtype, weight_dtype = None, cls = torch.nn.LayerNorm, bias = True, shape = (2, ROWS // 2, WIDTH),
         norm = WIDTH):
    """Output, then the gradients of input, weight and bias. Part of each row's gradient is common to all rows."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator = g)
    grad = (torch.randn(shape, generator = g) + x + 1).to(BF16)
    x = (x + 20).to(BF16)  # torch also rounds each row's mean
    x, module = x.to(dtype).requires_grad_(), cls(norm, eps = 0.1, bias = bias).to(weight_dtype or dtype)
    y = module(x)
    y.backward(grad.to(dtype))
    return y.detach(), x.grad, [p.grad.double() for p in module.parameters()]


def _off(got, want):
    return max(((a - b).norm() / b.norm()).item() for a, b in zip(got, want))


@pytest.mark.parametrize("weight_dtype", [BF16, F32])
@pytest.mark.parametrize("cls, bias", [(torch.nn.LayerNorm, True), (torch.nn.LayerNorm, False), (Nemotron, True)])
def test_weight_and_bias_keep_their_whole_gradient(stock, weight_dtype, cls, bias):
    want = _run(F64, cls = cls, bias = bias)[2]
    plain_out, plain_input, plain = _run(BF16, weight_dtype, cls, bias)
    assert _off(plain, want) > 0.3, "torch sums correctly now: this patch can go"
    ops.sum_layer_norm_gradients_in_float32()
    once = torch.layer_norm
    ops.sum_layer_norm_gradients_in_float32()
    assert torch.layer_norm is once
    out, input_grad, got = _run(BF16, weight_dtype, cls, bias)
    assert _off(got, want) < 5e-3
    assert torch.equal(out, plain_out) and torch.equal(input_grad, plain_input)


@pytest.mark.parametrize("shape, norm", [
    ((WIDTH,), WIDTH), ((0, WIDTH), WIDTH), ((5, 0), 0), ((3, 50, 4, 8), (4, 8)),
    ((2, 3000, 1024), 1024),  # more rows than are converted at once
])
def test_other_shapes(stock, shape, norm):
    want = _run(F64, shape = shape, norm = norm)
    ops.sum_layer_norm_gradients_in_float32()
    got = _run(BF16, shape = shape, norm = norm)
    assert got[1].shape == shape and [g.shape for g in got[2]] == [g.shape for g in want[2]]
    assert all(torch.allclose(a, b, atol = 0.02, rtol = 0.01) for a, b in zip(got[2], want[2]))


def test_float16(stock):
    want = _run(F64)[2]
    plain = _off(_run(torch.float16)[2], want)
    ops.sum_layer_norm_gradients_in_float32()
    assert _off(_run(torch.float16)[2], want) < 1e-3 < plain


def test_other_uses_keep_torchs_function(stock):
    ops.sum_layer_norm_gradients_in_float32()
    x, module = torch.randn(3, WIDTH), torch.nn.LayerNorm(WIDTH)
    assert type(module(x).grad_fn).__name__ == "NativeLayerNormBackward0"
    module.to(BF16)
    torch.func.grad(lambda weight: F.layer_norm(x.to(BF16), (WIDTH,), weight).sum())(module.weight.detach())
    with torch.no_grad():
        assert module(x.to(BF16)).grad_fn is None
    module.requires_grad_(False)
    assert type(module(x.to(BF16).requires_grad_()).grad_fn).__name__ == "NativeLayerNormBackward0"
    traced = torch.fx.symbolic_trace(Nemotron(WIDTH))  # weight and bias are proxies here
    assert torch.equal(traced(x), Nemotron(WIDTH)(x))


@pytest.mark.parametrize("kind, shape, x", [
    (torch.nn.Embedding, (8, WIDTH), torch.arange(8)),
    (torch.nn.LayerNorm, (WIDTH,), torch.ones(8, WIDTH, dtype = BF16)),
])
def test_functional_and_torchscript_stay_torchs_own(stock, kind, shape, x):
    functions = F.embedding, F.layer_norm  # torchao's tensors look these up
    ops.sum_embedding_gradients_in_float32()
    ops.sum_layer_norm_gradients_in_float32()
    assert (F.embedding, F.layer_norm) == functions

    class Module(kind):  # a new class: TorchScript remembers those it compiled
        pass

    module = Module(*shape).to(BF16)
    for compiled in (torch.jit.script(module), torch.jit.trace(module, x)):
        assert torch.equal(compiled(x), module(x))


@pytest.mark.parametrize("kind", ["full finetuning", "LoRA", "saved LoRA"])
def test_a_training_load_sums_in_float32(stock, monkeypatch, tmp_path, kind):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Starcoder2Config, Starcoder2ForCausalLM

    from unsloth_zoo.cpu import FastCPUModel, loader

    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: True)  # else LoRA loads the model in float32
    torch.manual_seed(0)
    Starcoder2ForCausalLM(Starcoder2Config(
        vocab_size = 64, hidden_size = WIDTH, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 2, max_position_embeddings = 1024, bos_token_id = 1, eos_token_id = 2,
        tie_word_embeddings = False,
    )).save_pretrained(tmp_path)
    vocab = Tokenizer(models.WordLevel({"[UNK]": 0, "[PAD]": 1, "</s>": 2}, unk_token = "[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object = vocab, unk_token = "[UNK]", pad_token = "[PAD]",
                            eos_token = "</s>").save_pretrained(tmp_path)

    def load(path, **kwargs):
        return FastCPUModel.from_pretrained(
            str(path), max_seq_length = 1024, dtype = BF16, load_in_4bit = False, **kwargs)[0]

    def recorded(module):
        grads = []
        module.register_forward_hook(lambda module, args, output: (output.register_hook(grads.append), None)[1])
        return grads

    model = load(tmp_path, full_finetuning = kind == "full finetuning")
    if kind != "full finetuning":
        model = FastCPUModel.get_peft_model(model, r = 2, bias = "all", trainable_token_indices = [5])
    if kind == "saved LoRA":
        model.save_pretrained(tmp_path / "lora")
        torch.layer_norm, torch.embedding = torch.layer_norm.__wrapped__, torch.embedding.__wrapped__
        model = load(tmp_path / "lora")
    modules = {name.rsplit(".", 1)[-1]: module for name, module in model.named_modules()}
    embed, norm = modules["embed_tokens"], modules["norm"]
    embed_grads, norm_grads = recorded(embed), recorded(norm)
    ids = torch.randint(3, 8, (4, 1024))
    model(input_ids = ids, labels = ids).loss.backward()
    assert norm.bias.dtype == BF16 and torch.equal(norm.bias.grad, norm_grads[0].float().sum((0, 1)).to(BF16))
    trained = embed.weight if kind == "full finetuning" else embed.token_adapter.trainable_tokens_delta["default"]
    row = trained.grad[5 if kind == "full finetuning" else 0]
    assert torch.equal(row.to(BF16), embed_grads[0][ids == 5].float().sum(0).to(BF16))
