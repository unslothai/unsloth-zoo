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
    monkeypatch.setattr(ops, "SDPA_CAUSAL_PAD_ENGAGED", [0])
    monkeypatch.setattr(ops, "_CAUSAL_PAD_EPOCH", [0], raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_SDPA_CAUSAL_PAD", raising = False)
    return ALL_ATTENTION_FUNCTIONS, original


class _Attn(torch.nn.Module):
    num_key_value_groups = 2
    is_causal = True


def _mask(lengths, seq, left = False):
    valid = torch.zeros(len(lengths), seq, dtype = torch.bool)
    for b, n in enumerate(lengths):
        if left:
            valid[b, seq - n:] = True
        else:
            valid[b, :n] = True
    causal = torch.ones(seq, seq, dtype = torch.bool).tril()
    return (causal[None] & valid[:, None, :])[:, None], valid


def _qkv(seq, dtype = torch.float32):
    g = torch.Generator().manual_seed(0)
    return tuple(torch.randn(2, h, seq, 32, generator = g).to(dtype).requires_grad_() for h in (4, 2, 2))


def test_mask_detection():
    from unsloth_zoo.cpu.ops import _is_causal_right_pad_mask
    seq = 600
    mask, _ = _mask([600, 571], seq)
    assert _is_causal_right_pad_mask(mask, seq, seq)
    assert _is_causal_right_pad_mask(_mask([600, 600], seq)[0], seq, seq)
    assert not _is_causal_right_pad_mask(_mask([600, 571], seq, left = True)[0], seq, seq)
    assert not _is_causal_right_pad_mask(_mask([400, 371], 400)[0], 400, 400)
    packed = mask.clone(); packed[:, :, 300:, :300] = False
    assert not _is_causal_right_pad_mask(packed, seq, seq)
    hole = mask.clone(); hole[1, 0, :, 10] = False
    assert not _is_causal_right_pad_mask(hole, seq, seq)
    assert not _is_causal_right_pad_mask(mask.float(), seq, seq)
    assert not _is_causal_right_pad_mask(mask[:, :, -1:], 1, seq)
    # A stamped verdict does not outlive an explicit invalidation or an optimizer step.
    from unsloth_zoo.cpu import ops
    assert _is_causal_right_pad_mask(mask, seq, seq)
    mask[0, 0, 5, 3] = False
    ops.invalidate_causal_pad_verdicts()
    assert not _is_causal_right_pad_mask(mask, seq, seq)


def test_mask_verdict_is_not_keyed_on_version_or_identity(mapping, monkeypatch):
    # R: no per-forward cache keyed on _version / identity. One check per mask per epoch.
    from unsloth_zoo.cpu import ops
    seq = 600
    mask, _ = _mask([600, 571], seq)
    checks = []
    real_equal = torch.equal
    monkeypatch.setattr(torch, "equal", lambda a, b: checks.append(1) or real_equal(a, b))
    assert ops._is_causal_right_pad_mask(mask, seq, seq)
    n = len(checks)
    mask.mul_(True)  # bumps _version, same contents: a later layer of the same forward
    for _ in range(3):
        assert ops._is_causal_right_pad_mask(mask, seq, seq)
    assert len(checks) == n
    ops.invalidate_causal_pad_verdicts()
    assert ops._is_causal_right_pad_mask(mask, seq, seq)
    assert len(checks) == 2 * n
    # An optimizer step (the next batch) also rechecks.
    assert ops.patch_cpu_sdpa_causal_right_pad() is True
    torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr = 0.0).step()
    assert ops._is_causal_right_pad_mask(mask, seq, seq)
    assert len(checks) == 3 * n


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_same_attention_on_real_tokens(mapping, dtype):
    from unsloth_zoo.cpu import ops
    table, original = mapping
    seq, lengths = 640, [640, 597]
    mask, valid = _mask(lengths, seq)
    calls = []

    def spy(q, k, v, attn_mask = None, is_causal = False, **kw):
        calls.append((attn_mask is None, is_causal))
        return spy.real(q, k, v, attn_mask = attn_mask, is_causal = is_causal, **kw)
    spy.real = F.scaled_dot_product_attention
    real = valid[:, None, :, None]
    go = torch.randn(2, 4, seq, 32, generator = torch.Generator().manual_seed(1)).to(dtype) * real

    outs = []
    for patched in (False, True):
        if patched:
            assert ops.patch_cpu_sdpa_causal_right_pad() is True
        q, k, v = _qkv(seq, dtype)
        torch.nn.functional.scaled_dot_product_attention = spy
        try:
            o, _ = table["sdpa"](_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)
        finally:
            torch.nn.functional.scaled_dot_product_attention = spy.real
        o.transpose(1, 2).backward(go)
        outs.append((o.transpose(1, 2) * real, q.grad, k.grad, v.grad))
    assert calls == [(False, False), (True, True)]
    assert ops.SDPA_CAUSAL_PAD_ENGAGED[0] == 1
    (o0, dq0, dk0, dv0), (o1, dq1, dk1, dv1) = outs
    assert torch.equal(o0, o1) and torch.equal(dq0 * valid[:, None, :, None], dq1 * valid[:, None, :, None])
    # dK/dV sum the same terms in another order: compare relative error at rounding level.
    tol = 1e-6 if dtype == torch.float32 else 1e-2
    for a, b in ((dk0, dk1), (dv0, dv1)):
        assert float((a.float() - b.float()).abs().max() / a.float().abs().max()) < tol


def test_kill_switch_and_other_masks(mapping, monkeypatch):
    from unsloth_zoo.cpu import ops
    table, original = mapping
    monkeypatch.setenv("UNSLOTH_CPU_SDPA_CAUSAL_PAD", "0")
    assert ops.patch_cpu_sdpa_causal_right_pad() is False and table["sdpa"] is original
    monkeypatch.delenv("UNSLOTH_CPU_SDPA_CAUSAL_PAD")
    assert ops.patch_cpu_sdpa_causal_right_pad() is True
    wrapped = table["sdpa"]
    assert wrapped is not original and ops.patch_cpu_sdpa_causal_right_pad() is True and table["sdpa"] is wrapped
    seq = 600
    with torch.no_grad():
        q, k, v = _qkv(seq)
        table["sdpa"](_Attn(), q, k, v, _mask([600, 590], seq, left = True)[0], dropout = 0.0, scaling = None)
        q, k, v = _qkv(300)
        table["sdpa"](_Attn(), q, k, v, _mask([300, 290], 300)[0], dropout = 0.0, scaling = None)
    assert ops.SDPA_CAUSAL_PAD_ENGAGED[0] == 0


def test_compiled_dynamic_lengths_do_not_guard(mapping):
    from unsloth_zoo.cpu import ops
    table, original = mapping
    assert ops.patch_cpu_sdpa_causal_right_pad() is True
    wrapped = table["sdpa"]
    counter = torch._dynamo.testing.CompileCounter()

    def attention(q, k, v, mask):
        return wrapped(_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)[0]

    compiled = torch.compile(attention, backend = counter, fullgraph = True, dynamic = True)
    torch._dynamo.reset()
    try:
        for seq in (600, 400, 700):
            mask, _ = _mask([seq, seq - 13], seq)
            q, k, v = (t.detach() for t in _qkv(seq))
            if seq == 600:
                for t in (q, k, v):
                    torch._dynamo.mark_dynamic(t, 2, min = 256, max = 800)
                for d in (2, 3):
                    torch._dynamo.mark_dynamic(mask, d, min = 256, max = 800)
            with torch.no_grad():
                out = compiled(q, k, v, mask)
                ref = original(_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)[0]
            assert torch.allclose(out, ref, atol = 1e-5, rtol = 1e-5)
    finally:
        torch._dynamo.reset()
    assert counter.frame_count == 1
    assert ops.SDPA_CAUSAL_PAD_ENGAGED[0] == 0


def test_padded_training_step_identical(mapping):
    pytest.importorskip("transformers")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from unsloth_zoo.cpu import ops
    cfg = Qwen3Config(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                      num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 1024)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg)
    ids = torch.randint(0, 128, (2, 700))
    attn = torch.ones(2, 700, dtype = torch.long); attn[1, 655:] = 0
    labels = ids.masked_fill(attn == 0, -100)
    res = []
    for patched in (False, True):
        if patched:
            assert ops.patch_cpu_sdpa_causal_right_pad() is True
        model.zero_grad(set_to_none = True)
        loss = model(input_ids = ids, attention_mask = attn, labels = labels).loss
        loss.backward()
        res.append((loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}))
    assert ops.SDPA_CAUSAL_PAD_ENGAGED[0] == cfg.num_hidden_layers
    assert torch.allclose(res[0][0], res[1][0], rtol = 1e-6, atol = 0)
    for n in res[0][1]:
        assert torch.allclose(res[0][1][n], res[1][1][n], rtol = 1e-4, atol = 1e-7), n


def test_inference_mode_mask(mapping):
    from unsloth_zoo.cpu import ops
    table, original = mapping
    assert ops.patch_cpu_sdpa_causal_right_pad() is True
    seq = 600
    with torch.inference_mode():
        mask, valid = _mask([600, 577], seq)
        q, k, v = (x.detach() for x in _qkv(seq))
        fast, _ = table["sdpa"](_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)
        fast_again, _ = table["sdpa"](_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)
        reference, _ = original(_Attn(), q, k, v, mask, dropout = 0.0, scaling = None)
    real = valid[:, :, None, None]
    assert ops.SDPA_CAUSAL_PAD_ENGAGED[0] == 2
    assert torch.equal(fast * real, reference * real) and torch.equal(fast, fast_again)


def test_mask_detection_checks_in_bounded_stripes(monkeypatch):
    """Masks above the whole-mask limit: every bit is still compared in batch-aware query-row stripes, and no op allocates a (batch x) length x length
    temporary (bytes of each new tensor)."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from unsloth_zoo.cpu import ops
    seq = 600
    mask, _ = _mask([600, 371], seq)
    monkeypatch.setattr(ops, "_MASK_FULL_CHECK_ELEMENTS", 0, raising = False)  # every mask counts as large
    monkeypatch.setattr(ops, "_MASK_CHECK_ELEMENTS", 3 * 2 * seq, raising = False)  # 3-row stripes over batch 2
    assert ops._is_causal_right_pad_mask(mask.clone(), seq, seq)
    for b, i, j in ((0, 2, 3), (0, 3, 2), (1, 5, 4), (1, 6, 0), (0, 598, 599), (1, 370, 369), (1, 400, 100), (1, 371, 370), (0, 0, 0)):
        flipped = mask.clone()
        flipped[b, 0, i, j] ^= True
        assert not ops._is_causal_right_pad_mask(flipped, seq, seq), (b, i, j)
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
    monkeypatch.setattr(ops, "_MASK_CHECK_ELEMENTS", 1 << 12, raising = False)
    with Track():
        assert ops._is_causal_right_pad_mask(mask, seq, seq)
    assert largest[0] <= 1 << 13, largest[0]  # index vectors and one stripe; the mask itself is 703 KB
