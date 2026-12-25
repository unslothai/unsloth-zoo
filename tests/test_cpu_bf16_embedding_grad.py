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

"""CPU full finetuning of bfloat16 weights: the embedding gradient of a token seen many times in a batch is its float32
sum, rounded once. torch adds it up in bfloat16, which stops growing."""

import functools
import io

import pytest
import torch
import torch.nn.functional as F

from unsloth_zoo.cpu import ops

VOCAB, WIDTH = 64, 16
IDS = torch.randint(0, 8, (4, 4096), generator = torch.Generator().manual_seed(0))


class Scaled(torch.nn.Embedding):
    """Gemma's scaled word embedding."""

    def forward(self, input_ids):
        return super().forward(input_ids) * 2


@pytest.fixture
def stock(monkeypatch):
    original = getattr(F.embedding, "__wrapped__", F.embedding)
    monkeypatch.setattr(F, "embedding", original)
    return original


@pytest.fixture
def patched(stock):
    ops.sum_embedding_gradients_in_float32()


def _embedding(cls = torch.nn.Embedding, padding_idx = None):
    torch.manual_seed(0)
    return cls(VOCAB, WIDTH, padding_idx = padding_idx).to(torch.bfloat16)


def _gradient(module, ids = IDS):
    """Half of every row's gradient is common to its token, as the updates of a frequent token are."""
    torch.manual_seed(1)
    grad = (torch.randn(VOCAB, WIDTH)[ids] + torch.randn(*ids.shape, WIDTH)).to(torch.bfloat16) * 1e-3
    module.weight.grad = None
    module(ids).backward(grad)
    scale = 2 if isinstance(module, Scaled) else 1
    want = torch.zeros(VOCAB, WIDTH).index_add_(0, ids.reshape(-1), grad.float().reshape(-1, WIDTH) * scale)
    if module.padding_idx is not None:
        want[module.padding_idx] = 0
    return module.weight.grad, want


@pytest.mark.parametrize("cls", [torch.nn.Embedding, Scaled])
@pytest.mark.parametrize("padding_idx", [None, 3])
def test_repeated_tokens_keep_their_whole_gradient(stock, cls, padding_idx):
    plain, want = _gradient(_embedding(cls, padding_idx))
    assert (plain.float() - want).norm() > 0.1 * want.norm(), "torch sums correctly now: this patch can go"
    ops.sum_embedding_gradients_in_float32()
    got, want = _gradient(_embedding(cls, padding_idx))
    assert got.dtype == torch.bfloat16 and torch.equal(got, want.to(torch.bfloat16))


def test_output_and_other_uses_are_unchanged(stock, patched):
    module, ids = _embedding(), torch.arange(10)
    once = F.embedding
    ops.sum_embedding_gradients_in_float32()
    assert F.embedding is once
    assert torch.equal(module(ids), stock(ids, module.weight)) and torch.equal(module(input = ids), module(ids))
    module(torch.zeros((1, 0), dtype = torch.long)).sum().backward()
    assert not module.weight.grad.any()
    buffer = io.BytesIO()
    torch.save(module, buffer)
    buffer.seek(0)
    assert torch.equal(torch.load(buffer, weights_only = False).weight, module.weight)
    assert type(_embedding().float()(ids).grad_fn).__name__ == "EmbeddingBackward0"
    assert type(F.embedding(ids, module.weight, sparse = True).grad_fn).__name__ == "EmbeddingBackward0"
    torch.func.grad(lambda weight: F.embedding(ids, weight).sum())(module.weight.detach())


def test_padding_index_from_the_end(patched):
    module, ids = _embedding(), torch.tensor([1, VOCAB - 1])
    F.embedding(ids, module.weight, -1).sum().backward()
    assert module.weight.grad[1].all() and not module.weight.grad[VOCAB - 1].any()


class _Tied(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = _embedding()

    def get_input_embeddings(self):
        return self.embed


def test_tied_head_gradient_reuse_depends_on_the_embedding_forward(patched):
    model = _Tied()
    assert ops._tied_embedding_link(model, model.embed.weight, IDS, None) is not None
    model.embed.forward = functools.partial(lambda module, ids: Scaled.forward(module, ids), model.embed)
    assert ops._tied_embedding_link(model, model.embed.weight, IDS, None) is None


@pytest.mark.parametrize("name, tied", [("qwen3", False), ("qwen3", True), ("gemma3_text", True)])
def test_causal_lm_embedding_gradient_matches_float32(stock, name, tied):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(
        name, vocab_size = VOCAB, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16, tie_word_embeddings = tied, pad_token_id = 0,
        max_position_embeddings = 2048,
    )

    def gradient(dtype):
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config, attn_implementation = "eager").float()
        model.to(dtype)
        assert ops.patch_chunked_causal_lm_loss(model)
        ids = torch.randint(1, 5, (4, 1024), generator = torch.Generator().manual_seed(0))
        model(input_ids = ids, labels = ids).loss.backward()
        return model.get_input_embeddings().weight.grad.float()

    want = gradient(torch.float32)
    off = (gradient(torch.bfloat16) - want).norm() / want.norm()
    ops.sum_embedding_gradients_in_float32()
    got = (gradient(torch.bfloat16) - want).norm() / want.norm()
    assert off > 0.1 and got < 0.02, (off, got)
