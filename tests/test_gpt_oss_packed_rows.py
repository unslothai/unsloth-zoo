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

import os
import subprocess
import sys
import types

import pytest
import torch

LENGTHS = [150, 90, 200, 37]


def _flash_sink():
    from unsloth_zoo.flex_attention import flash_sink

    return flash_sink


# unsloth_zoo has no flex masks where it sees no graphics card: stub the facts it reads.
_CARD = r"""
import os
os.environ.update(UNSLOTH_ALLOW_CPU = "1", UNSLOTH_MODEL_NAME = "unsloth/gpt-oss-test", UNSLOTH_COMPILE_DISABLE = "0")
import torch
torch.compile = lambda model = None, *a, **k: (lambda fn: fn) if model is None else model
if not torch.cuda.is_available():
    import types
    torch.cuda.memory.mem_get_info = lambda *a, **k: (0, 80 * 1024**3)
    torch.cuda.device_count = lambda: 1
    torch.cuda.get_device_capability = lambda *a, **k: (8, 0)
    torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(
        major = 8, minor = 0, total_memory = 80 * 1024**3, multi_processor_count = 108, name = "stub")
"""

_MASKS = r"""
from unsloth_zoo.flex_attention import flash_sink, utils
from unsloth_zoo.flex_attention.attention_sink import _document_block_mask

assert utils.HAS_FLEX_ATTENTION
lengths, cpu = [150, 90, 200, 37], torch.device("cpu")
n = sum(lengths)
documents = flash_sink.packed_documents(torch.tensor(lengths), 1, n, cpu)
q, kv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing = "ij")
for window in (None, 64):
    blocks = [torch.ones(x, x, dtype = torch.bool).tril() for x in lengths]
    if window is not None:
        blocks = [block.triu(1 - window) for block in blocks]
    expected = torch.block_diag(*blocks).bool()
    mask = _document_block_mask(documents, window, n, cpu)
    assert torch.equal(mask.mask_mod(torch.tensor(0), torch.tensor(0), q, kv), expected), window
    assert _document_block_mask(documents, window, n, cpu) is mask
    # A block the mask leaves out must hold no visible pair.
    size, visible = utils.FLEX_ATTENTION_BLOCK_SIZE, mask.to_dense()[0, 0].bool()
    for i, j in (expected.nonzero() // size).unique(dim = 0).tolist():
        assert visible[i, j], (window, i, j)
# A window as long as the longest document hides nothing: both layer types share one mask.
assert _document_block_mask(documents, 200, n, cpu) is _document_block_mask(documents, None, n, cpu)
print("SUBPROCESS_OK")
"""


def _run(source):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    for name in ("PYTORCH_NVML_BASED_CUDA_CHECK", "UNSLOTH_RETURN_HIDDEN_STATES"):
        env.pop(name, None)
    done = subprocess.run(
        [sys.executable, "-c", _CARD + source], capture_output = True, text = True, timeout = 600, env = env, check = False,
    )
    assert done.returncode == 0 and "SUBPROCESS_OK" in done.stdout, (done.stdout[-3000:], done.stderr[-6000:])


def test_masks_keep_documents_apart():
    _run(_MASKS)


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
    assert fs.packed_documents([5, 3], 1, 16, cpu).cu_seqlens.tolist() == [0, 5, 8, 16]


def test_one_length_per_row_is_an_ordinary_batch():
    for lengths in ([8, 5], [4]):
        for given in (torch.tensor(lengths), lengths):
            assert _flash_sink().packed_documents(given, len(lengths), 8, torch.device("cpu")) is None


def test_lengths_that_do_not_fit_the_row_are_refused():
    fs, cpu = _flash_sink(), torch.device("cpu")
    for lengths, rows in (([5, 6], 1), ([4, 2, 2], 2)):
        with pytest.raises(ValueError, match = "packed_seq_lengths"):
            fs.packed_documents(torch.tensor(lengths), rows, 8, cpu)


_MODEL = r"""
import transformers.models.gpt_oss.modeling_gpt_oss as M
from unsloth_zoo.flex_attention import flash_sink
from unsloth_zoo.temporary_patches import gpt_oss as G

seen = []
def dense_sink(self_attn, q, k, v, attention_mask = None, dropout = 0.0, documents = None):
    # The kernels need a graphics card: the same attention written out, from the borders the model hands over.
    seen.append(documents)
    n = q.shape[2]
    borders = [0, n] if documents is None else documents.cu_seqlens.tolist()
    keep = torch.block_diag(*[torch.ones(b - a, b - a).tril() for a, b in zip(borders, borders[1:])]).bool()
    if self_attn.sliding_window:
        keep = keep.triu(1 - self_attn.sliding_window)
    k, v = (x.repeat_interleave(self_attn.num_key_value_groups, 1) for x in (k, v))
    scores = (q @ k.transpose(2, 3) * self_attn.scaling).masked_fill(~keep, float("-inf"))
    sinks = self_attn.sinks.view(1, -1, 1, 1).expand(q.shape[0], -1, n, 1)
    return (torch.cat([scores, sinks], -1).softmax(-1)[..., :-1] @ v).transpose(1, 2)
flash_sink.flash_attention_with_sink_or_none = dense_sink

config = M.GptOssConfig(
    hidden_size = 32, intermediate_size = 32, num_hidden_layers = 4, num_attention_heads = 2, num_key_value_heads = 1,
    head_dim = 16, num_local_experts = 4, num_experts_per_tok = 2, vocab_size = 64, max_position_embeddings = 64,
    sliding_window = 4, layer_types = ["sliding_attention", "full_attention"] * 2, use_cache = True,
)
config._attn_implementation = "eager"
torch.manual_seed(0)
model = M.GptOssForCausalLM(config)
with torch.no_grad():
    for name, p in model.named_parameters():
        p.normal_(1.0 if "norm" in name else 0.0, 0.05 if "norm" in name else 0.3)
G.patch_GptOssAttention()
G.patch_GptOssModel()
for patched in (M.GptOssAttention, M.GptOssModel):
    assert getattr(patched.forward, "__wrapped__", patched.forward).__module__ == G.__name__

lengths = [7, 5, 9]
ids = torch.randint(0, 64, (1, sum(lengths)), generator = torch.Generator().manual_seed(0))
packed = dict(position_ids = torch.cat([torch.arange(n) for n in lengths])[None],
              packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32))
for training in (False, True):
    model.train(training)
    with torch.no_grad():
        row = model(ids, **packed).logits
        given = seen[:]
        alone = torch.cat([model(x, use_cache = False).logits for x in ids.split(lengths, 1)], 1)
    assert (row - alone).abs().max() < 1e-4, (training, float((row - alone).abs().max()))
    assert len(given) == (4 if training else 0)
assert given[0] is not None and all(documents is given[0] for documents in given)

# Two padded rows with one length each stay an ordinary batch, and evaluation keeps the cache it was asked for.
batch = dict(attention_mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2]))
one_each = dict(batch, packed_seq_lengths = torch.tensor([6, 4], dtype = torch.int32))
for training in (False, True):
    model.train(training)
    seen.clear()
    with torch.no_grad():
        plain, lengths_given = (model(ids[:, :12].view(2, 6), use_cache = not training, **x) for x in (batch, one_each))
    assert torch.equal(plain.logits, lengths_given.logits) and seen == [None] * (8 if training else 0)
    assert training or lengths_given.past_key_values is not None
print("SUBPROCESS_OK")
"""


def test_every_layer_of_the_model_keeps_documents_apart_in_training_and_evaluation():
    pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
    _run(_MODEL)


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
        pytest.skip(reason = "torch has no flash attention kernel for this graphics card")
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
