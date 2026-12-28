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


def _cpu_product(calls, broken = ()):
    """Stands in for the kernel: the product it computes, on the CPU. broken: the directions that cannot launch."""
    def launch(x, packed, out, ends, trans_b, bf16, scales, table, scale2, offset, code):
        calls.append(trans_b)
        if trans_b in broken:
            raise RuntimeError("no kernel")
        E, K, N = ends.numel(), x.shape[1], out.shape[1]
        w = nf._decode_torch(packed, scales, table, scale2, offset, code, E * K * N, 64, 256, True,
                             torch.bfloat16 if bf16 else torch.float16)
        w = (w.view(E, N, K).mT if trans_b else w.view(E, K, N)).half().float()
        rows = torch.arange(x.shape[0])
        e = torch.searchsorted(ends.long(), rows, right = True)
        out.copy_(torch.einsum("mk,mkn->mn", x.float(), w[e]))
        return True
    return launch


def _packed(E, rows, cols, generator):
    from bitsandbytes.nn import Params4bit
    param = Params4bit(torch.randn(E * rows, cols, generator = generator) * cols ** -0.5, requires_grad = False,
                       quant_type = "nf4", quant_storage = torch.uint8).to("cpu")
    if param.quant_state is None:
        pytest.skip("this bitsandbytes does not quantize on the CPU")
    param._original_shape, param.quant_state.dtype = torch.Size((E, rows, cols)), torch.bfloat16
    return param


@pytest.fixture
def chain(monkeypatch):
    pytest.importorskip("bitsandbytes")
    if nf._OP is None:
        pytest.skip("the packed products need Triton")
    from unsloth_zoo import gradient_checkpointing as gc
    from unsloth_zoo.temporary_patches import moe_gc_keep_base as kb, moe_utils as mu
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "64")
    for key in ("NF4_FUSED", "EXPERT_CACHE", "SELECTIVE_DEQUANT", "DEQUANT_CHUNK_EXPERTS"):
        monkeypatch.delenv("UNSLOTH_MOE_" + key, raising = False)
    monkeypatch.setattr(nf, "nf4_fused_mode", lambda device = None: "sm75")
    for module, name in ((nf, "_device_ok"), (nf, "_sm75_default"), (sm, "sm75_on"), (mu, "_check_torch_grouped_mm_supported")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: True)
    monkeypatch.setattr(nf, "FAILED_SHAPES", {})
    decoded, dequant = [], nf._dequant_grouped_mm
    monkeypatch.setattr(nf, "_dequant_grouped_mm", lambda *args: decoded.append(1) or dequant(*args))
    E, H, W, g = 64, 64, 64, torch.Generator().manual_seed(0)

    class Layer(torch.nn.Module):
        def __init__(self, lora):
            super().__init__()
            self.experts = torch.nn.Module()
            self.experts.num_experts, self.experts.act_fn = E, torch.nn.SiLU()
            self.experts.gate_up_proj, self.experts.down_proj = _packed(E, 2 * W, H, g), _packed(E, H, W, g)
            self.lora = [torch.randn(E, *size, generator = g) * 0.05 for size in ((H, 8), (8, 2 * W))] if lora else None

        def forward(self, x):
            weights, index = x[:, :E].float().softmax(-1).topk(2, -1)
            index, weights = gc.moe_checkpoint_routing(self.experts, index, weights.to(x.dtype))
            if self.lora is not None:
                setattr(self.experts, mu.moe_lora_stash_name("gate_up_proj"), (*self.lora, 2.0))
            return x + mu.forward_native_grouped_mm(self.experts, x, index, weights)

    def run(layers, broken = (), lora = False, checkpoint = False):
        calls = []
        decoded.clear()
        monkeypatch.setattr(sm, "_nf4_launch", _cpu_product(calls, broken))
        x = h = torch.randn(64, H, generator = g).half().requires_grad_(True)
        for layer in [Layer(lora).train() for _ in range(layers)]:
            h = gc.Unsloth_Gradient_Checkpointer.apply(layer, h) if checkpoint else layer(h)
        assert kb.kept_base_bytes() == (layers * 2 * 128 * (2 * W + H) if checkpoint else 0)
        h.float().square().mean().backward()
        assert h.isfinite().all() and x.grad.isfinite().all() and x.grad.any()
        return len(calls), len(decoded)
    return run


def test_every_layer_of_a_chain_takes_the_packed_products(chain):
    assert chain(5) == (4 * 5, 0)   # two products and two input gradients per layer
    assert chain(5, checkpoint = True) == (4 * 5, 0)   # the replay reuses the kept products
    assert chain(5, lora = True) == (2 * 5, 0)   # an expert LoRA joins its product before it is rounded, so that one is decoded


def test_a_failed_launch_is_not_tried_again(chain, caplog):
    # Only the input gradient fails, after every layer of the chain has taken the packed forward.
    calls, decoded = chain(5, broken = (False,))
    lines = [r for r in caplog.records if "sm75 NF4 failed" in r.getMessage()]
    assert calls == 2 * 5 + 2 and decoded == 2 * 5 and len(lines) == 2   # one try and one line for each shape


@pytest.mark.parametrize("trans_b", [False, True])
def test_the_self_check_rejects_a_wrong_decode(monkeypatch, trans_b):
    right = _cpu_product([])
    def with_blocks(change):
        def launch(x, packed, out, ends, trans_b, bf16, *meta):
            return right(x, *change(packed, out, ends, trans_b, bf16, *meta))
        return launch
    wrong = {
        "nibbles swapped": lambda p, *a: (p >> 4 | p << 4, *a),
        "one block on": lambda p, o, e, t, b, scales, *a: (p, o, e, t, b, scales.roll(1), *a),
        "outer block on": lambda p, o, e, t, b, s, table, scale2, *a: (p, o, e, t, b, s, table, scale2.roll(1), *a),
        "no offset": lambda p, o, e, t, b, s, table, scale2, offset, code: (p, o, e, t, b, s, table, scale2, offset * 0, code),
        "the other layout": lambda p, o, e, t, *a: (p, o, e, not t, *a),
        "the wrong expert": lambda p, o, e, *a: (p, o, torch.tensor([0, 5, 70], dtype = torch.int32), *a),
        "the next expert": lambda p, *a: (p.roll(128 * 64), *a),
    }
    for bf16 in (False, True):
        monkeypatch.setattr(sm, "_nf4_launch", right)
        sm._check_nf4(torch.device("cpu"), trans_b, bf16)
        for change in wrong.values():
            monkeypatch.setattr(sm, "_nf4_launch", with_blocks(change))
            with pytest.raises(RuntimeError, match = "numerical check"):
                sm._check_nf4(torch.device("cpu"), trans_b, bf16)


def test_two_cards_in_one_compiled_function(monkeypatch):
    from torch._subclasses import FakeTensorMode
    monkeypatch.delenv("UNSLOTH_MOE_NF4_FUSED", raising = False)
    monkeypatch.setattr(sm, "sm75_on", lambda index: index == 0)
    monkeypatch.setattr(nf, "_DEFAULT_AUTO_ROWS", {0: 0, 1: 64})
    sizes, traced = {"0": 1, "sm75": 2, "auto": 3}, []
    def backend(graph, inputs):
        traced.append(1)
        return graph
    compiled = torch.compile(lambda x: x.new_zeros(sizes[nf.nf4_fused_mode(x.device)]), backend = backend, fullgraph = True)
    with FakeTensorMode():
        cards = [torch.zeros(1, device = f"cuda:{index}") for index in (0, 1)]
        assert [compiled(cards[index]).numel() for index in (0, 1, 0, 1)] == [2, 3, 2, 3]
    assert len(traced) == 2
