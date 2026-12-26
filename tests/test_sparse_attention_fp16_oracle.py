# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo import sparse_attention as sa

# NVIDIA only: the forced index kernel skips its HIP exclusion.
_CUDA = torch.cuda.is_available() and torch.version.cuda is not None and torch.version.hip is None
_F16_EPS = torch.finfo(torch.float16).eps


def _inputs(b, s, h, d, n, k, seed):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(b, s, h, d, generator = g) * 0.5).cuda().half()
    kv = (torch.randn(b, n, d, generator = g) * 0.5).cuda().half()
    sink = torch.randn(h, generator = g).cuda()
    idxs = torch.stack([torch.stack([torch.randperm(n, generator = g)[:k] for _ in range(s)]) for _ in range(b)])
    idxs = torch.where(torch.rand(b, s, k, generator = g) < 0.2, -1, idxs)
    idxs[0, 0] = -1
    do = torch.randn(b, s, h, d, generator = g).cuda().half()
    return q, kv, sink, idxs.to(torch.int32).cuda(), do


def _grads(fn, q, kv, sink, do):
    q, kv, sink = (t.detach().clone().requires_grad_() for t in (q, kv, sink))
    out = fn(q, kv, sink)
    return torch.autograd.grad(out, (q, kv, sink), do), out.detach()


def _designed_grads(q, kv, sink, idxs, scale, do, out16):
    b, s, h, d = q.shape
    n = kv.shape[1]
    kv_pad = torch.cat([kv, kv.new_zeros((b, 1, d))], 1)
    valid = (idxs >= 0) & (idxs < n)
    safe = torch.where(valid, idxs, n).long()
    bi = torch.arange(b, device = q.device).view(b, 1, 1).expand_as(safe)
    slots = kv_pad[bi, safe].float()
    logits = torch.einsum("bshd,bskd->bshk", q.float(), slots) * scale
    logits = logits.masked_fill(~valid.unsqueeze(2), float("-inf"))
    lse = torch.logsumexp(torch.cat([logits, sink.float().view(1, 1, h, 1).expand(b, s, h, 1)], -1), -1, keepdim = True)
    lse = torch.where(~valid.any(-1).view(b, s, 1, 1), float("inf"), lse)
    p = torch.exp(logits - lse).masked_fill(~valid.unsqueeze(2), 0.0)
    delta = (do.float() * out16.float()).sum(-1, keepdim = True)
    ds = (p * (torch.einsum("bshd,bskd->bshk", do.float(), slots) - delta)).half().float()
    dq = (torch.einsum("bshk,bskd->bshd", ds, slots) * scale).half()
    dslots = torch.einsum("bshk,bshd->bskd", p.half().float(), do.float()) + torch.einsum("bshk,bshd->bskd", ds, q.float()) * scale
    dkv = torch.zeros(b, n + 1, d, device = q.device).index_put_((bi, safe), dslots, accumulate = True)[:, :n].half()
    dsink = -(torch.exp(sink.float().view(1, 1, h, 1) - lse) * delta).sum((0, 1)).view(h)
    return dq, dkv, dsink


def _err(x, r):
    e = (x.double() - r).abs()
    return e.max().item(), e.mean().item()


def _kernel_module():
    pytest.importorskip("triton")
    from unsloth_zoo import sparse_mqa_kernel as mk
    return mk


@pytest.mark.skipif(not _CUDA, reason = "NVIDIA CUDA Triton kernel")
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("shape", [(1, 128, 16, 64, 192, 48), (1, 128, 16, 128, 192, 48), (1, 128, 16, 256, 192, 48),
                                   (1, 131, 8, 256, 140, 33), (1, 128, 16, 512, 192, 48), (1, 512, 16, 256, 768, 192)])
def test_triton_fp16_backward_precision_vs_fp64(monkeypatch, shape, seed):
    _check_backward_precision(monkeypatch, _kernel_module(), shape, seed)


@pytest.mark.skipif(not _CUDA, reason = "NVIDIA CUDA Triton kernel")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_triton_fp16_backward_precision_vs_fp64_split_d(monkeypatch, seed):
    # Force T4's split-D; parts with >= 96 KB shared memory run 512 unsplit.
    mk = _kernel_module()
    configs = mk._configs
    monkeypatch.setattr(mk, "_configs", lambda device, d, backward: configs(device, d, backward)[-1:])
    monkeypatch.setattr(mk, "_CHOSEN", {})
    assert configs(torch.device("cuda"), 512, True)[-1][3] == 256
    _check_backward_precision(monkeypatch, mk, (1, 128, 16, 512, 192, 48), seed)


def _check_backward_precision(monkeypatch, mk, shape, seed):
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "triton")
    # TF32 off keeps bounds fixed; restore by hand, monkeypatch can't.
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _check_backward_precision_fp32(mk, shape, seed)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _check_backward_precision_fp32(mk, shape, seed):
    b, s, h, d, n, k = shape
    q, kv, sink, idxs, do = _inputs(b, s, h, d, n, k, 1000 * seed + d + s)
    scale = d ** -0.5
    before, calls = dict(sa.SPARSE_ATTN_STATS), mk.SPARSE_MQA_STATS["bwd"]
    got, out16 = _grads(lambda q, kv, sk: sa.sparse_attn(q, kv, sk, idxs, scale), q, kv, sink, do)
    torch.cuda.synchronize()
    assert sa.SPARSE_ATTN_STATS["triton"] == before["triton"] + 1 and sa.SPARSE_ATTN_STATS["fallback"] == before["fallback"]
    assert mk.SPARSE_MQA_STATS["bwd"] == calls + 1
    ref, _ = _grads(lambda q, kv, sk: sa.sparse_attn_reference(q, kv, sk, idxs, scale), q.double(), kv.double(), sink.double(), do.double())
    fp32_math, _ = _grads(lambda q, kv, sk: sa.sparse_attn_reference(q, kv, sk, idxs, scale), q, kv, sink, do)
    designed = _designed_grads(q, kv, sink, idxs, scale, do, out16)
    for name, x, r, des, f32 in zip(("dq", "dkv", "dsink"), got, ref, designed, fp32_math):
        e_max, e_mean = _err(x, r)
        d_max, d_mean = _err(des, r)
        t_max, _ = _err(f32, r)
        scale_r = r.abs().max().item()
        msg = (f"d{d} s{s} seed{seed} {name}: kernel max {e_max:.3e} mean {e_mean:.3e} | designed max {d_max:.3e} "
               f"mean {d_mean:.3e} | fp32-torch max {t_max:.3e} | |ref| {scale_r:.3e}")
        if name == "dsink":
            # dsink error is fp16-level by design: delta comes from the fp16 output.
            assert e_max <= 2 * _F16_EPS * max(scale_r, 1.0), msg
            continue
        assert e_max <= 1.25 * d_max, msg
        assert e_mean <= 1.01 * d_mean, msg
        assert e_max <= 2.5 * t_max, msg
