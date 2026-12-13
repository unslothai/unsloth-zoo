# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""add_new_tokens on a model whose untied lm_head is a packed GGUF head (Unsloth's gguf_packed = True load).

Reading such a head's `weight` decodes a fresh tensor, so writes into it are lost. When the new tokens fit
inside spare vocabulary rows (tokenizer shorter than the embedding, as with Qwen GGUFs: 151936 rows), the
resize keeps the packed head and the initialised output rows used to be dropped silently."""

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from unsloth_zoo.tokenizer_utils import add_new_tokens

ROWS = 64


class _PackedHead(nn.Linear):
    """Stand-in for unsloth.models.gguf_packed_head.UnslothGGUFOutputHead: `weight` decodes a copy."""

    _unsloth_packed_lm_head = True

    def __init__(self, weight):
        super().__init__(weight.shape[1], weight.shape[0], bias = False, device = "meta")
        del self._parameters["weight"]
        self.register_buffer("weight_packed", weight.detach().clone())

    @property
    def weight(self):
        return self.weight_packed.clone()

    def forward(self, x):
        return x @ self.weight_packed.t()

    def unsloth_densify(self, reason = ""):
        weight = self._buffers.pop("weight_packed")
        self.__class__ = nn.Linear
        self.weight = nn.Parameter(weight, requires_grad = False)
        return True


def _build(n_tokens, packed = True):
    torch.manual_seed(0)
    backend = Tokenizer(WordLevel(vocab = {f"tok{i}": i for i in range(n_tokens)}, unk_token = "tok0"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, unk_token = "tok0", pad_token = "tok1")
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = ROWS, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, tie_word_embeddings = False,
    ))
    if packed:
        model.lm_head = _PackedHead(model.lm_head.weight)
    return model.eval(), tokenizer


@pytest.mark.parametrize("method", ["mean", "interpolation"])
def test_new_rows_inside_spare_vocab_reach_a_packed_head(method):
    n_tokens = ROWS - 8
    model, tokenizer = _build(n_tokens)
    head = model.get_output_embeddings()
    before = head.weight.double()
    new_tokens = ["tok3 tok5", "tok4 tok6"]
    pieces = [tokenizer(t, add_special_tokens = False).input_ids for t in new_tokens]
    add_new_tokens(model, tokenizer, new_tokens = new_tokens, method = method)

    # Same module object, now a writable dense Linear holding the initialised rows.
    assert model.get_output_embeddings() is head and type(head) is nn.Linear
    weight = head.weight.double()
    assert weight.shape[0] == ROWS
    mean = before[:ROWS].mean(0)  # random init: every row counts as trained
    for j, ids in enumerate(pieces):
        expected = mean if method == "mean" else 0.5 * mean + 0.5 * before[ids].mean(0)
        torch.testing.assert_close(weight[n_tokens + j], expected, rtol = 1e-5, atol = 1e-6)
    assert torch.equal(weight[:n_tokens], before[:n_tokens])
    assert torch.equal(weight[n_tokens + 2:], before[n_tokens + 2:])


def test_dense_head_and_growth_are_unchanged():
    # A dense head keeps its object; growth past the rows already builds a new writable head.
    model, tokenizer = _build(ROWS - 8, packed = False)
    head = model.get_output_embeddings()
    add_new_tokens(model, tokenizer, new_tokens = ["<a>"])
    assert model.get_output_embeddings() is head

    model, tokenizer = _build(ROWS)
    add_new_tokens(model, tokenizer, new_tokens = ["<a>", "<b>"])
    head = model.get_output_embeddings()
    assert type(head) is nn.Linear and head.weight.shape[0] == ROWS + 2
