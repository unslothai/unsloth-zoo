# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turing should not have to expand a complete frozen NF4 expert stack."""
import os

import torch
import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
from unsloth_zoo.temporary_patches import moe_grouped_sm75 as sm, moe_nf4_grouped as nf


def test_turing_nf4_dispatch(monkeypatch):
    for key in ("NF4_FUSED", "EXPERT_CACHE", "SELECTIVE_DEQUANT", "DEQUANT_CHUNK_EXPERTS"):
        monkeypatch.delenv("UNSLOTH_MOE_" + key, raising = False)
    device = torch.device("cuda:0")
    monkeypatch.setattr(sm, "sm75_on", lambda index: index == 0)
    assert nf.nf4_fused_mode(device) == "sm75"
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1")
    assert nf.nf4_fused_mode(device) == "0"
    monkeypatch.delenv("UNSLOTH_MOE_SELECTIVE_DEQUANT")
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")
    assert nf.nf4_fused_mode(device) == "0"
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED")
    monkeypatch.setattr(nf, "nf4_fused_mode", lambda device: "sm75")
    spec = dict(K = 2048, N = 1024, num_experts = 256, packed = torch.empty(0),
                blocksize = 64, blocksize2 = 256, nested = True)
    monkeypatch.setattr(nf, "nf4_grouped_spec", lambda *args: spec)
    monkeypatch.setattr(nf, "nf4_grouped_mm", lambda x, *args: x)
    monkeypatch.setattr(nf, "FAILED_SHAPES", {})
    monkeypatch.setattr(nf, "NF4_FUSED_STATS", dict(nf.NF4_FUSED_STATS))
    def call(m, add = None):
        x = torch.zeros(1, 2048, dtype = torch.float16).expand(m, -1)
        return nf.maybe_nf4_grouped_mm(x, torch.zeros(256, dtype = torch.int32), None, None, add)
    assert call(256 * sm.NF4_ROWS_PER_EXPERT) is not None
    assert call(256 * sm.NF4_ROWS_PER_EXPERT + 1) is None and call(256) is None and call(768, lambda: 0) is None
    spec["nested"] = False
    assert call(768) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "requires a Turing tensor-core GPU")
def test_turing_nf4_forward_and_dx(monkeypatch):
    if not sm.sm75_on(torch.cuda.current_device()):
        pytest.skip("requires sm75 tensor cores")
    bnb = pytest.importorskip("bitsandbytes")
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    w = torch.randn(64, 128, 256, dtype = torch.float16)
    p = bnb.nn.Params4bit(w, requires_grad = False, compress_statistics = True, quant_type = "nf4").cuda()
    dense = bnb.functional.dequantize_4bit(p.data, p.quant_state).float()
    counts = [0, 65, 4] + [2] * 61
    ends = torch.tensor(counts, device = "cuda").cumsum(0, dtype = torch.int32)
    x = torch.randn(sum(counts), 256, dtype = torch.float16, device = "cuda", requires_grad = True)
    before = nf.NF4_FUSED_STATS["launches"]
    y = nf.maybe_nf4_grouped_mm(x, ends, p, lambda t: t.mT)
    assert y is not None
    dy = torch.randn_like(y)
    dx, = torch.autograd.grad(y, x, dy)
    assert nf.NF4_FUSED_STATS["launches"] == before + 2
    for a, b, got in ((x, dense.mT, y), (dy, dense, dx)):
        want = torch.cat([u.float() @ v for u, v in zip(a.split(counts), b)])
        assert (got.float() - want).abs().max() < 0.002 * want.abs().max()
