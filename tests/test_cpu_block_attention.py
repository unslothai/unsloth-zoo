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
"""Block attention of CPU training (cpu/block_attention.py): values and gradients against float64, masks, packed rows,
autocast, and the calls it leaves to the registered kernel."""
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers")

from unsloth_zoo.cpu import block_attention as ba, ops  # noqa: E402


@pytest.fixture
def table(monkeypatch):
    """The attention registry, starting from transformers' own function and restored after the test."""
    from transformers.integrations import sdpa_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    original = AttentionInterface._global_mapping["sdpa"]
    monkeypatch.setattr(ALL_ATTENTION_FUNCTIONS, "_local_mapping",
                        {k: v for k, v in ALL_ATTENTION_FUNCTIONS._local_mapping.items() if k != "sdpa"})
    monkeypatch.setitem(AttentionInterface._global_mapping, "sdpa", original)
    monkeypatch.setattr(sdpa_attention, "sdpa_attention_forward", original)
    monkeypatch.setenv("UNSLOTH_CPU_BLOCK_ATTENTION", "1")
    monkeypatch.setattr(ba, "ENGAGED", [0])
    monkeypatch.setattr(ba, "MIN_LENGTH", 16)
    return ALL_ATTENTION_FUNCTIONS


class _Attn(torch.nn.Module):
    num_key_value_groups = 2
    is_causal = True


def _qkv(length = 70, dtype = torch.bfloat16, grad = True, batch = 2):
    gen = torch.Generator().manual_seed(0)
    return [torch.randn(batch, heads, length, 16, generator = gen).to(dtype).requires_grad_(grad) for heads in (4, 2, 2)]


def _reference(qkv, g, mask = None, scale = None):
    q, k, v = (x.detach().double().requires_grad_() for x in qkv)
    out = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask = mask,
                                         is_causal = mask is None, scale = scale)
    out.backward(g.double())
    return out.detach(), q.grad, k.grad, v.grad


def _right_padded(length, real, batch = 2):
    mask = torch.ones(length, length, dtype = torch.bool).tril().repeat(batch, 1, 1, 1)
    mask[-1, :, :, real:] = False
    return mask


def _error(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


@pytest.mark.parametrize("rows, score_bytes", [(128, 4 << 20), (16, 16 * 70 * 4 * 3), (16, 1)])
@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-6), (torch.bfloat16, 3e-3)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("scale", [None, 0.1])
def test_values_and_gradients(monkeypatch, rows, score_bytes, dtype, tol, masked, scale):
    monkeypatch.setattr(ba, "ROWS", rows)
    monkeypatch.setattr(ba, "SCORE_BYTES", score_bytes)
    qkv, mask = _qkv(dtype = dtype), _right_padded(70, 60) if masked else None
    out = ba.block_attention(*qkv, mask, scale)
    g = torch.randn(out.shape, generator = torch.Generator().manual_seed(1)).to(dtype)
    out.backward(g)
    assert out.dtype == dtype and all(x.grad.dtype == dtype for x in qkv)
    for got, want in zip([out.detach()] + [x.grad for x in qkv], _reference(qkv, g, mask, scale)):
        assert _error(got, want) < tol


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("mask_kind", [None, "shared", "padded", "sliding"])
@pytest.mark.parametrize("score_bytes", [1, 4 * 3 * 7 * 3, 1 << 20])
def test_gradcheck_in_float64(monkeypatch, kv_heads, mask_kind, score_bytes):
    monkeypatch.setattr(ba, "DTYPE", torch.float64)
    monkeypatch.setattr(ba, "ROWS", 3)
    monkeypatch.setattr(ba, "SCORE_BYTES", score_bytes)
    gen = torch.Generator().manual_seed(0)
    qkv = [torch.randn(2, heads, 7, 3, dtype = torch.float64, generator = gen).requires_grad_()
           for heads in (4, kv_heads, kv_heads)]
    mask = {None: None, "shared": _right_padded(7, 5, 1), "padded": _right_padded(7, 5),
            "sliding": _right_padded(7, 7).triu(-2)}[mask_kind]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for scale in (None, 0.7):
            assert torch.autograd.gradcheck(lambda *x: ba.block_attention(*x, mask, scale), qkv)
    finally:
        torch.set_num_threads(threads)


def test_default_dtype_and_backward_under_autocast_change_nothing():
    results = []
    for changed in (False, True):
        qkv = _qkv(dtype = torch.float32)
        default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16 if changed else default)
            out = ba.block_attention(*qkv)
            with torch.autocast("cpu", dtype = torch.bfloat16, enabled = changed):
                out.backward(torch.ones_like(out))
        finally:
            torch.set_default_dtype(default)
        results.append([out.detach()] + [x.grad for x in qkv])
    assert all(torch.equal(a, b) for a, b in zip(*results))


@pytest.mark.parametrize("masked", [False, True])
def test_registered_call_matches_the_stock_kernel(table, masked):
    original = table["sdpa"]
    assert ba.patch_cpu_block_attention() and table["sdpa"] is not original
    assert ba.patch_cpu_block_attention() and table["sdpa"].__wrapped__ is original  # installed once
    mask = _right_padded(70, 60) if masked else None
    results = []
    for function in (original, table["sdpa"]):
        qkv = _qkv()
        out, weights = function(_Attn(), *qkv, mask, scaling = 0.2)
        out.float().square().sum().backward()
        assert weights is None and out.dtype == torch.bfloat16 and out.shape == (2, 70, 4, 16) and out.is_contiguous()
        results.append([out.detach()] + [x.grad for x in qkv])
    assert ba.ENGAGED[0] == 1
    for a, b in zip(*results):
        assert _error(a, b.double()) < 2e-2


def test_what_stays_with_the_registered_function(table):
    calls = []

    def stock(module, query, *args, **kwargs):
        calls.append(query.dtype)
        return query, None
    table["sdpa"] = stock
    assert ba.patch_cpu_block_attention()
    function, module = table["sdpa"], _Attn()
    cross = _Attn()
    cross.is_causal = False
    future = _right_padded(70, 60)
    future[0, 0, 3, 9] = True
    blind = _right_padded(70, 60)
    blind[0, 0, 5] = False
    q, k, v = _qkv(grad = False)
    stays = [
        (module, _qkv(8), None, {}),                                    # short
        (module, _qkv(1088), None, {}),                                 # long
        (module, _qkv(dtype = torch.float16), None, {}),
        (module, (q[:, :, -1:], k, v), None, {}),                       # decode step
        (cross, (q, k, v), None, {}),                                   # not causal
        (module, (q, k, v), None, {"is_causal": False}),
        (module, (q, k, v), None, {"dropout": 0.1}),
        (module, (q, k, v), None, {"position_bias": torch.zeros(1)}),
        (module, (q, k, v), future, {}),
        (module, (q, k, v), blind, {}),
        (module, (q, k, v), torch.zeros(2, 1, 70, 70), {}),             # float mask
    ]
    for i, (mod, qkv, mask, kwargs) in enumerate(stays):
        function(mod, *qkv, mask, **kwargs)
        assert len(calls) == i + 1, i
    assert ba.ENGAGED[0] == 0
    function(module, q, k, v, _right_padded(70, 60))
    assert ba.ENGAGED[0] == 1 and len(calls) == len(stays)


def test_float32_inputs_under_bf16_autocast(table):
    assert ba.patch_cpu_block_attention()
    q, k, v = _qkv(dtype = torch.float32)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out, _ = table["sdpa"](_Attn(), q, k, v.detach().bfloat16().requires_grad_(), None)
    out.float().sum().backward()
    assert ba.ENGAGED[0] == 1 and out.dtype == torch.bfloat16 and q.grad.dtype == k.grad.dtype == torch.float32


def test_packed_row_matches_separate_documents(table, monkeypatch):
    """The packed-documents patch sits outside and hands over one causal call per document."""
    monkeypatch.setattr(ops, "SDPA_PACKED_ENGAGED", [0])
    assert ba.patch_cpu_block_attention() and ops.patch_cpu_sdpa_packed_documents()
    lengths, qkv = (64, 128), _qkv(192, batch = 1, grad = False)
    ids = torch.repeat_interleave(torch.arange(2), torch.tensor(lengths))
    mask = ((ids[:, None] == ids[None]) & torch.ones(192, 192, dtype = torch.bool).tril())[None, None]
    out = table["sdpa"](_Attn(), *qkv, mask)[0]
    assert ops.SDPA_PACKED_ENGAGED[0] == 1 and ba.ENGAGED[0] == 2
    alone = [ba.block_attention(*(x[:, :, a:b] for x in qkv)).transpose(1, 2) for a, b in ((0, 64), (64, 192))]
    assert _error(out, torch.cat(alone, 1).double()) < 1e-2


def test_training_step_of_a_model(table):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 96, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128)
    model = LlamaForCausalLM(config)
    ids = torch.randint(1, 96, (2, 80), generator = torch.Generator().manual_seed(0))
    attention_mask = torch.ones_like(ids)
    attention_mask[1, 60:] = 0

    def step():
        model.zero_grad()
        loss = model(input_ids = ids, attention_mask = attention_mask, labels = ids).loss
        loss.backward()
        return loss.item(), torch.cat([p.grad.float().flatten() for p in model.parameters()])

    loss, grad = step()  # float32
    model.bfloat16()
    assert ba.patch_cpu_block_attention()
    block_loss, block_grad = step()
    assert ba.ENGAGED[0] == 2
    assert abs(block_loss - loss) < 0.03 and _error(block_grad, grad.double()) < 0.1


@pytest.mark.parametrize("system, machine, capability, bf16, amx, want", [
    ("Linux", "aarch64", "DEFAULT", True, False, True),
    ("Windows", "ARM64", "DEFAULT", True, False, False),
    ("Darwin", "arm64", "DEFAULT", True, False, False),
    ("Linux", "x86_64", "AVX2", False, False, True),
    ("Windows", "AMD64", "AVX2", False, False, True),
    ("Linux", "x86_64", "AVX512", True, False, False),
    ("Windows", "AMD64", "AVX512", True, False, True),
    ("Windows", "AMD64", "AVX512", True, True, False),
    ("Windows", "AMD64", "AVX512", False, False, False),
])
def test_which_cpus_take_it(monkeypatch, system, machine, capability, bf16, amx, want):
    import platform
    from unsloth_zoo.cpu import runtime
    monkeypatch.delenv("UNSLOTH_CPU_BLOCK_ATTENTION", raising = False)
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: bf16)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: capability)
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: amx, raising = False)
    assert ba.block_attention_pays() is want
    monkeypatch.setenv("UNSLOTH_CPU_BLOCK_ATTENTION", "0")
    assert ba.block_attention_pays() is False
