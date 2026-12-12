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
import torch._dynamo.testing
import torch.nn.functional as F


@pytest.fixture
def mapping(monkeypatch):
    from transformers.integrations import sdpa_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    from unsloth_zoo.cpu import ops
    original = AttentionInterface._global_mapping["sdpa"]
    monkeypatch.setattr(ALL_ATTENTION_FUNCTIONS, "_local_mapping",
                        {k: v for k, v in ALL_ATTENTION_FUNCTIONS._local_mapping.items() if k != "sdpa"})
    monkeypatch.setitem(AttentionInterface._global_mapping, "sdpa", original)
    monkeypatch.setattr(sdpa_attention, "sdpa_attention_forward", original)
    monkeypatch.setattr(ops, "SDPA_PACKED_ENGAGED", [0])
    monkeypatch.setattr(ops, "_CAUSAL_PAD_EPOCH", [0], raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_SDPA_PACKED", raising = False)
    return ALL_ATTENTION_FUNCTIONS, original


class _Attn(torch.nn.Module):
    num_key_value_groups = 2
    is_causal = True


def _packed_mask(rows):
    seq = sum(rows[0])
    causal = torch.ones(seq, seq, dtype = torch.bool).tril()
    out = []
    for lengths in rows:
        seg = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
        out.append((seg[:, None] == seg[None, :]) & causal)
    return torch.stack(out)[:, None]


def _qkv(batch, seq, dtype = torch.float32):
    g = torch.Generator().manual_seed(0)
    return tuple(torch.randn(batch, h, seq, 32, generator = g).to(dtype).requires_grad_() for h in (4, 2, 2))


def test_segment_detection():
    from unsloth_zoo.cpu import ops
    detect = ops._packed_causal_segments
    assert detect(_packed_mask([[5, 9, 1, 17]]), 32, 32) == [[5, 9, 1, 17]]
    assert detect(_packed_mask([[16, 16], [3, 29]]), 32, 32) == [[16, 16], [3, 29]]
    assert detect(_packed_mask([[32], [32]]), 32, 32) is None
    mask = _packed_mask([[10, 22]])
    hole = mask.clone()
    hole[0, 0, 20, 12] = False
    assert detect(hole, 32, 32) is None
    window = mask.clone()
    window[0, 0, 31, 10:12] = False
    assert detect(window, 32, 32) is None
    leak = mask.clone()
    leak[0, 0, 15, 3] = True
    assert detect(leak, 32, 32) is None
    padded = mask.clone()
    padded[0, 0, :, 28:] = False
    assert detect(padded, 32, 32) is None
    assert detect(mask.float(), 32, 32) is None
    assert detect(mask[:, :, -1:], 1, 32) is None
    # A stamped verdict does not outlive an explicit invalidation.
    stamped = _packed_mask([[10, 22]])
    assert detect(stamped, 32, 32) == [[10, 22]]
    stamped[0, 0, 15, 3] = True
    assert detect(stamped, 32, 32) == [[10, 22]]
    ops.invalidate_causal_pad_verdicts()
    assert detect(stamped, 32, 32) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_same_attention_per_document(mapping, dtype):
    from unsloth_zoo.cpu import ops
    table, original = mapping
    rows = [[40, 7, 81, 1, 31], [100, 60]]
    seq = 160
    mask = _packed_mask(rows)
    calls = []

    def spy(q, k, v, attn_mask = None, is_causal = False, **kw):
        calls.append((q.shape[-2], attn_mask is None, is_causal))
        return spy.real(q, k, v, attn_mask = attn_mask, is_causal = is_causal, **kw)
    spy.real = F.scaled_dot_product_attention
    go = torch.randn(2, seq, 4, 32, generator = torch.Generator().manual_seed(1)).to(dtype)
    outs = []
    for patched in (False, True):
        if patched:
            assert ops.patch_cpu_sdpa_packed_documents() is True
        q, k, v = _qkv(2, seq, dtype)
        torch.nn.functional.scaled_dot_product_attention = spy
        try:
            o, w = table["sdpa"](_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)
        finally:
            torch.nn.functional.scaled_dot_product_attention = spy.real
        assert w is None and o.shape == (2, seq, 4, 32)
        o.backward(go)
        outs.append((o, q.grad, k.grad, v.grad))
    assert calls[0] == (seq, False, False)
    # Long documents run causal at their length rounded up to 64; short runs share one masked call.
    assert calls[1:] == [(64, False, False), (128, True, True), (32, False, False), (128, True, True), (64, True, True)]
    assert ops.SDPA_PACKED_ENGAGED[0] == 1
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    for a, b in zip(*outs):
        assert float((a.float() - b.float()).abs().max() / a.float().abs().max()) < tol


def test_short_documents_share_calls():
    from unsloth_zoo.cpu import ops
    assert ops._packed_spans([40, 7, 81, 1, 31]) == [[0, 47, 2], [47, 128, 1], [128, 160, 2]]
    assert ops._packed_spans([1] * 130) == [[0, 64, 64], [64, 128, 64], [128, 130, 2]]
    assert ops._packed_spans([10, 200, 3, 3, 100]) == [[0, 10, 1], [10, 210, 1], [210, 216, 2], [216, 316, 1]]
    assert ops._packed_spans([5, 9, 1, 17]) == [[0, 32, 4]]


@pytest.mark.parametrize("rows", [[[1] * 160], [[3, 5, 2] * 20 + [60], [7] * 30 + [50]], [[5, 9, 1, 17] * 5]])
def test_many_short_documents(mapping, rows):
    from unsloth_zoo.cpu import ops
    table, original = mapping
    seq = sum(rows[0])
    mask = _packed_mask(rows)
    go = torch.randn(len(rows), seq, 4, 32, generator = torch.Generator().manual_seed(1))
    outs = []
    for patched in (False, True):
        if patched:
            assert ops.patch_cpu_sdpa_packed_documents() is True
        q, k, v = _qkv(len(rows), seq)
        o = table["sdpa"](_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)[0]
        o.backward(go)
        outs.append((o, q.grad, k.grad, v.grad))
    assert ops.SDPA_PACKED_ENGAGED[0] == 1
    for a, b in zip(*outs):
        assert torch.isfinite(b).all() and float((a - b).abs().max() / a.abs().max()) < 1e-5


def test_kill_switch_and_unpacked_masks(mapping, monkeypatch):
    from unsloth_zoo.cpu import ops
    table, original = mapping
    monkeypatch.setenv("UNSLOTH_CPU_SDPA_PACKED", "0")
    assert ops.patch_cpu_sdpa_packed_documents() is False and table["sdpa"] is original
    monkeypatch.delenv("UNSLOTH_CPU_SDPA_PACKED")
    assert ops.patch_cpu_sdpa_packed_documents() is True
    wrapped = table["sdpa"]
    assert wrapped is not original and ops.patch_cpu_sdpa_packed_documents() is True and table["sdpa"] is wrapped
    with torch.no_grad():
        q, k, v = _qkv(2, 32)
        pad = _packed_mask([[32], [32]]).clone()
        pad[1, 0, :, 20:] = False
        wrapped(_Attn(), q, k, v, pad, dropout = 0.0, scaling = None)
        wrapped(_Attn(), q, k, v, _packed_mask([[16, 16]]), dropout = 0.0, scaling = None)
        wrapped(_Attn(), q, k, v, _packed_mask([[16, 16], [8, 24]]), dropout = 0.0, scaling = None, is_causal = False)
        q, k, v = _qkv(1, 32)
        wrapped(_Attn(), q, k, v, _packed_mask([[16, 16]]), dropout = 0.1, scaling = None)
    assert ops.SDPA_PACKED_ENGAGED[0] == 0


def test_compiled_calls_keep_the_mask(mapping):
    from unsloth_zoo.cpu import ops
    table, original = mapping
    assert ops.patch_cpu_sdpa_packed_documents() is True
    wrapped = table["sdpa"]
    counter = torch._dynamo.testing.CompileCounter()

    def attention(q, k, v, mask):
        return wrapped(_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)[0]

    compiled = torch.compile(attention, backend = counter, fullgraph = True)
    torch._dynamo.reset()
    try:
        mask = _packed_mask([[10, 22]])
        q, k, v = (t.detach() for t in _qkv(1, 32))
        with torch.no_grad():
            out = compiled(q, k, v, mask)
            ref = original(_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)[0]
        assert torch.allclose(out, ref, atol = 1e-5, rtol = 1e-5)
    finally:
        torch._dynamo.reset()
    assert counter.frame_count == 1
    assert ops.SDPA_PACKED_ENGAGED[0] == 0


def test_packed_training_step_matches(mapping):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from unsloth_zoo.cpu import ops
    table, original = mapping
    cfg = Qwen3Config(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                      num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 1024)
    cfg._attn_implementation = "sdpa"
    lengths = [37, 5, 120, 64]
    ids = torch.randint(0, 128, (1, sum(lengths)), generator = torch.Generator().manual_seed(2))
    position_ids = torch.cat([torch.arange(n) for n in lengths])[None]
    results = []
    for patched in (False, True):
        if patched:
            assert ops.patch_cpu_sdpa_packed_documents() is True
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(cfg).train()
        out = model(input_ids = ids, position_ids = position_ids, labels = ids, use_cache = False)
        out.loss.backward()
        results.append((out.loss.detach(), torch.cat([p.grad.flatten() for p in model.parameters()])))
    assert ops.SDPA_PACKED_ENGAGED[0] == cfg.num_hidden_layers
    (l0, g0), (l1, g1) = results
    assert abs(float(l0 - l1)) < 1e-5
    assert float((g0 - g1).abs().max() / g0.abs().max()) < 1e-4


def test_cpu_training_defaults_install_it(mapping, monkeypatch):
    from unsloth_zoo.cpu import ops, trainer
    seen = []
    monkeypatch.setattr(ops, "patch_cpu_sdpa_packed_documents", lambda: seen.append(1) or True)
    monkeypatch.setattr(trainer, "fit_cpu_threads", lambda: None, raising = False)
    import unsloth_zoo.cpu.runtime as runtime
    monkeypatch.setattr(runtime, "fit_cpu_threads", lambda: None)
    try:
        trainer.install_cpu_training_defaults()
    except Exception:
        pass
    assert seen == [1]


def _largest_op_output(fn):
    """Bytes of the largest new tensor any aten op allocates while fn runs."""
    from torch.utils._python_dispatch import TorchDispatchMode
    largest = [0]

    class Track(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            out = func(*args, **(kwargs or {}))
            inputs = {t.untyped_storage().data_ptr() for t in torch.utils._pytree.tree_leaves((args, kwargs))
                      if isinstance(t, torch.Tensor)}
            for t in torch.utils._pytree.tree_leaves(out):
                if isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() not in inputs:  # a new allocation
                    largest[0] = max(largest[0], t.untyped_storage().nbytes())
            return out
    with Track():
        result = fn()
    return result, largest[0]


def _reference_segments(mask):
    """Independent oracle: rebuild each row's block-diagonal causal mask from its own document starts."""
    q_len = mask.shape[-1]
    segments = []
    for row in mask[:, 0]:
        if not bool(row[0, 0]):
            return None
        starts = [i for i in range(q_len) if i == 0 or not bool(row[i, i - 1])]
        lengths = [b - a for a, b in zip(starts, starts[1:] + [q_len])]
        if not torch.equal(row, _packed_mask([lengths])[0, 0]):
            return None
        segments.append(lengths)
    return segments if max(len(x) for x in segments) >= 2 else None


def test_segment_detection_checks_in_bounded_stripes(monkeypatch):
    """Masks above the whole-mask limit: every bit is still compared in query-row stripes (flips on and around stripe
    edges), and no op allocates a length x length temporary."""
    from unsloth_zoo.cpu import ops
    monkeypatch.setattr(ops, "_MASK_FULL_CHECK_ELEMENTS", 0, raising = False)  # every mask counts as large
    monkeypatch.setattr(ops, "_MASK_CHECK_ELEMENTS", 3 * 32, raising = False)  # 3-row stripes
    for rows in ([[10, 22]], [[1, 31], [31, 1]], [[2, 1, 4, 25]]):
        base = _packed_mask(rows)
        assert ops._packed_causal_segments(base.clone(), 32, 32) == rows
        for i in (0, 1, 2, 3, 5, 6, 10, 11, 30, 31):
            for j in range(32):
                flipped = base.clone()
                flipped[-1, 0, i, j] ^= True
                assert ops._packed_causal_segments(flipped, 32, 32) == _reference_segments(flipped), (rows, i, j)
    seq = 512
    mask = _packed_mask([[128, 384], [300, 212]])
    monkeypatch.setattr(ops, "_MASK_CHECK_ELEMENTS", 1 << 12, raising = False)
    segments, largest = _largest_op_output(lambda: ops._packed_causal_segments(mask, seq, seq))
    assert segments == [[128, 384], [300, 212]]
    assert largest <= 1 << 13, largest  # index vectors and one stripe; the mask itself is 512 KB


@pytest.mark.parametrize("rows", [[[64] * 16], [[77, 99, 117, 159] * 2 + [24]], [[40, 7, 81, 1, 31] * 6 + [64]]])
def test_packed_spans_skip_row_sized_slice_gradients(mapping, monkeypatch, rows):
    # One slice per document made autograd zero and accumulate a whole-row Q/K/V gradient for every document.
    from torch.utils._python_dispatch import TorchDispatchMode
    from unsloth_zoo.cpu import ops
    table, original = mapping
    seq = sum(rows[0])
    mask = _packed_mask(rows)
    go = torch.randn(1, seq, 4, 32, generator = torch.Generator().manual_seed(1))
    assert ops.patch_cpu_sdpa_packed_documents() is True

    class Count(TorchDispatchMode):
        slice_bytes = 0

        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            out = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.slice_backward.default:
                Count.slice_bytes += out.nbytes
            return out

    def run():
        Count.slice_bytes = 0
        q, k, v = _qkv(1, seq)
        o = table["sdpa"](_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)[0]
        with Count():
            o.backward(go)
        return [o.detach(), q.grad, k.grad, v.grad], Count.slice_bytes

    grouped, grouped_bytes = run()
    plain_views = lambda tensors, ranges: [tuple(x[:, :, a:b] for x in tensors) for a, b in ranges]
    monkeypatch.setattr(ops, "_packed_qkv_views", plain_views, raising = False)
    plain, plain_bytes = run()
    assert ops.SDPA_PACKED_ENGAGED[0] == 2
    for a, b in zip(grouped, plain):
        assert torch.equal(a, b)
    row_bytes = seq * (4 + 2 + 2) * 32 * 4
    assert plain_bytes >= 8 * row_bytes
    assert grouped_bytes <= 2 * row_bytes, (grouped_bytes, row_bytes)
