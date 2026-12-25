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
"""gpt-oss trains on packed rows: its sink attention builds its own mask, which let a document see the ones before it."""

import types

import pytest
import torch

LENGTHS = [150, 90, 200, 37]


def _flash_sink():
    from unsloth_zoo.flex_attention import flash_sink

    return flash_sink


def _dense(mask_mod, n):
    q, kv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing = "ij")
    return mask_mod(torch.tensor(0), torch.tensor(0), q, kv)


def _expected(lengths, window = None):
    blocks = [torch.ones(n, n, dtype = torch.bool).tril() for n in lengths]
    if window is not None:
        blocks = [block.triu(1 - window) for block in blocks]
    return torch.block_diag(*blocks).bool()


@pytest.mark.parametrize("window", [None, 64])
def test_mask_keeps_documents_apart(window):
    from unsloth_zoo.flex_attention import utils

    if not utils.HAS_FLEX_ATTENTION:
        pytest.skip("no flex attention in this torch")
    documents = _flash_sink().packed_documents(torch.tensor(LENGTHS), 1, sum(LENGTHS), torch.device("cpu"))
    mask_mod = (
        utils.generate_causal_mask_with_documents(documents.document) if window is None
        else utils.generate_sliding_window_mask_with_documents(window, documents.document)
    )
    assert torch.equal(_dense(mask_mod, sum(LENGTHS)), _expected(LENGTHS, window))


def test_documents_are_read_once_per_batch():
    fs, cpu = _flash_sink(), torch.device("cpu")
    lengths = torch.tensor(LENGTHS, dtype = torch.int32)
    first = fs.packed_documents(lengths, 1, sum(LENGTHS), cpu)
    assert first.cu_seqlens.tolist() == [0, 150, 240, 440, 477] and first.cu_seqlens.dtype == torch.int32
    assert first.max_seqlen == 200
    assert fs.packed_documents(lengths, 1, sum(LENGTHS), cpu) is first
    lengths[0] = 151
    assert fs.packed_documents(lengths, 1, sum(LENGTHS) + 1, cpu).cu_seqlens.tolist()[1] == 151


def test_a_padded_tail_is_a_document_of_its_own_and_empty_ones_are_dropped():
    fs, cpu = _flash_sink(), torch.device("cpu")
    documents = fs.packed_documents(torch.tensor([5, 0, 3, 0]), 1, 16, cpu)
    assert documents.cu_seqlens.tolist() == [0, 5, 8, 16]
    assert documents.document.tolist() == [0] * 5 + [1] * 3 + [2] * 8


def test_lengths_that_do_not_fit_the_row_are_refused():
    fs, cpu = _flash_sink(), torch.device("cpu")
    for lengths, rows in (([5, 6], 1), ([4, 4], 2)):
        with pytest.raises(ValueError, match = "packed_seq_lengths"):
            fs.packed_documents(torch.tensor(lengths), rows, 8, cpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention with a sink needs a GPU")
@pytest.mark.parametrize("path", ["flash", "flex"])
@pytest.mark.parametrize("window", [None, 64])
def test_packed_attention_equals_each_document_alone(path, window, monkeypatch):
    from unsloth_zoo.flex_attention import flex_attention_with_sink

    fs, device = _flash_sink(), torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1" if path == "flash" else "0")
    n, heads, groups, dim = sum(LENGTHS), 8, 2, 32
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation = False) else torch.float16
    generator = torch.Generator(device).manual_seed(0)
    make = lambda h: torch.randn(1, h, n, dim, device = device, dtype = dtype, generator = generator)
    inputs = [make(heads), make(heads // groups), make(heads // groups)]
    if path == "flash" and not (fs.flash_sink_attention_available(inputs[0], dim) and fs._VARLEN_LSE_PACKED):
        pytest.skip("no flash kernel on this card")
    attention = types.SimpleNamespace(
        sinks = torch.nn.Parameter(torch.randn(heads, device = device, generator = generator)), training = True,
        num_key_value_groups = groups, scaling = dim ** -0.5, sliding_window = window,
    )

    def run(q, k, v, documents):
        if path == "flash":
            out = fs.flash_attention_with_sink_or_none(attention, q, k, v, documents = documents)
            assert out is not None
            return out
        return flex_attention_with_sink(attention, q, k, v, documents = documents)

    def grads(function):
        leaves = [x.clone().requires_grad_() for x in inputs]
        out = function(*leaves)
        weight = torch.linspace(-1, 1, n, device = device)[None, :, None, None]
        return [out.detach().float()] + [g.float() for g in torch.autograd.grad(
            (out.float() * weight).sum(), leaves + [attention.sinks]
        )]

    documents = fs.packed_documents(torch.tensor(LENGTHS), 1, n, device)
    packed = grads(lambda q, k, v: run(q, k, v, documents))

    def alone(q, k, v):
        parts = zip(*(x.split(LENGTHS, dim = 2) for x in (q, k, v)))
        return torch.cat([run(*part, None) for part in parts], dim = 1)

    for name, got, want in zip(("output", "query", "key", "value", "sink"), packed, grads(alone)):
        assert (got - want).norm() <= 0.02 * want.norm(), name
