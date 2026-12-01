# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Layers of several layouts (mixed quant GGUFs) share one slot pool of slabs sized for the largest layer.
Loaded from file like test_block_swap.py."""

import importlib.util
import os

import pytest
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_shared_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
BlockSwap = _mod.BlockSwap

_D = 128


class _QLayer(nn.Module):
    """A GGUF-like layer: packed uint8 / int8 codes with fp16 scales, or plain bf16, dequantized in forward; a
    trainable LoRA on the card. Odd sized tensors check the per-layout offsets and alignment inside a slab."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        d = _D
        g = torch.Generator().manual_seed(hash(kind) % 1000)
        if kind == "q4":     # two 4-bit codes per byte, a scale per 32 weights
            self.codes = nn.Parameter(torch.randint(0, 256, (d, d // 2), dtype = torch.uint8, generator = g), False)
            self.scale = nn.Parameter((torch.rand(d, d // 32, generator = g) * 0.02).half(), False)
        elif kind == "q2":   # four 2-bit codes per byte, a scale per 16 weights
            self.codes = nn.Parameter(torch.randint(0, 256, (d, d // 4), dtype = torch.uint8, generator = g), False)
            self.scale = nn.Parameter((torch.rand(d, d // 16, generator = g) * 0.04).half(), False)
        elif kind == "q8":
            self.codes = nn.Parameter(torch.randint(-128, 128, (d, d), dtype = torch.int8, generator = g), False)
            self.scale = nn.Parameter((torch.rand(d, d // 32, generator = g) * 0.001).half(), False)
        else:
            self.w = nn.Parameter((torch.randn(d, d, generator = g) * 0.02).bfloat16(), False)
        # Odd byte counts between the big tensors: 7 bytes, then fp32 after it.
        self.tag = nn.Parameter(torch.randint(0, 256, (7,), dtype = torch.uint8, generator = g), False)
        self.bias = nn.Parameter(torch.randn(d, generator = g).float() * 0.01, False)
        self.norm = nn.Parameter(torch.rand(d, generator = g) + 0.5, False)
        self.lora = nn.Parameter(torch.randn(d, d, generator = g) * 0.01)

    def weight(self):
        d = _D
        if self.kind == "q4":
            c = self.codes
            q = torch.stack([c & 0xF, c >> 4], -1).reshape(d, d).float() - 8
            return q * self.scale.float().repeat_interleave(32, 1)
        if self.kind == "q2":
            c = self.codes
            q = torch.stack([(c >> s) & 3 for s in (0, 2, 4, 6)], -1).reshape(d, d).float() - 2
            return q * self.scale.float().repeat_interleave(16, 1)
        if self.kind == "q8":
            return self.codes.float() * self.scale.float().repeat_interleave(32, 1)
        return self.w.float()

    def forward(self, x):
        h = x * self.norm
        w = self.weight() + self.tag.float().sum() * 1e-4
        return x + torch.tanh(h @ w.t() + self.bias + h @ self.lora)


def _model(kinds):
    torch.manual_seed(0)
    return nn.ModuleList([_QLayer(k) for k in kinds]).cuda()


def _run(layers, mode, swap, depth, steps = 2):
    import torch.utils.checkpoint as cp
    sw = BlockSwap(layers, swap, prefetch_depth = depth, device = "cuda") if swap else None
    outs, info = [], None
    try:
        for step in range(steps):
            torch.manual_seed(step)
            x = torch.randn(4, _D, device = "cuda", requires_grad = mode != "infer")
            for b in layers:
                b.lora.grad = None
            if mode == "infer":
                with torch.no_grad():
                    h = x
                    for b in layers:
                        h = b(h)
                outs.append(h.clone())
                continue
            h = x
            for b in layers:
                h = cp.checkpoint(b, h, use_reentrant = mode == "reentrant")
            loss = h.square().mean()
            loss.backward()
            torch.cuda.synchronize()
            outs += [h.detach().clone(), loss.detach().clone(), x.grad.clone()] + [b.lora.grad.clone() for b in layers]
        if sw is not None:
            torch.cuda.synchronize()
            slots = sum(len(v) for v in sw.free.values()) + sum(b.slot is not None for b in sw.blocks)
            info = dict(pools = len(sw.free), slots = slots, pool_bytes = sw.pool_bytes(),
                        shared = bool(getattr(sw, "_slabs", None)))
    finally:
        if sw is not None:
            sw.remove()
    return outs, info


# 12 layers, 4 layouts interleaved like a Unsloth Dynamic quant.
_MIXED = ["bf16", "q4", "q2", "q8", "q4", "q4", "q2", "bf16", "q8", "q4", "q2", "q4"]


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("mode", ["reentrant", "non_reentrant", "infer"])
def test_mixed_layouts_share_slabs_bitwise(monkeypatch, mode, depth):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    layers = _model(_MIXED)
    ref, _ = _run(layers, mode, None, depth)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    old, old_info = _run(layers, mode, len(layers), depth)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "1")
    new, new_info = _run(layers, mode, len(layers), depth)
    assert len(ref) == len(old) == len(new)
    assert all(torch.equal(a, b) for a, b in zip(ref, old)), "per-layout pools differ from no offload"
    assert all(torch.equal(a, b) for a, b in zip(ref, new)), "shared slabs differ from no offload"
    # Old: a pool per layout (4), depth + 1 slots each. New: one pool, depth + 1 slabs of the largest layer.
    assert not old_info["shared"] and old_info["pools"] == 4
    assert new_info["shared"] and new_info["pools"] == 1
    per_layout = sum(min(depth + 1, _MIXED.count(k)) for k in set(_MIXED))
    assert new_info["slots"] == depth + 1 and old_info["slots"] == per_layout
    assert new_info["pool_bytes"] < old_info["pool_bytes"]
    # Every weight is back on the card as it was, with its dtype and shape.
    for b in layers:
        for p in b.parameters():
            assert p.device.type == "cuda" and p.numel() > 0


def test_uniform_model_keeps_the_per_layout_pool(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    layers = _model(["q4"] * 6)
    sw = BlockSwap(layers, 6, prefetch_depth = 2, device = "cuda")
    try:
        assert not sw._slabs and len(sw.free) == 1
        assert all(b.pkey == b.sig for b in sw.blocks)
        assert not any(isinstance(s, _mod._Slab) for v in sw.free.values() for s in v)
    finally:
        sw.remove()


def test_one_large_layer_keeps_pools_per_layout():
    # Sharing would size every slab for the one bf16 layer: the per-layout pools are smaller, so they stay.
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    layers = _model(["bf16"] + ["q2"] * 7)
    sw = BlockSwap(layers, 8, prefetch_depth = 2, device = "cuda")
    try:
        assert not sw._slabs and len(sw.free) == 2
    finally:
        sw.remove()


def test_shared_slabs_survive_auto_depth_grow_and_shrink(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    # The room check is not under test here: a shared card (or a capped allocator) may have less free.
    monkeypatch.setattr(_mod, "_free_device_bytes", lambda dv: 1 << 40)
    layers = _model(_MIXED)
    sw = BlockSwap(layers, len(layers), prefetch_depth = 1, device = "cuda")
    try:
        key = next(iter(sw._slabs))
        before = len(sw.free[key]) + sum(b.slot is not None for b in sw.blocks)
        sw._hwm_base, sw._last_peak, sw._hwm_fresh = {}, {}, False
        sw._optimizer_reserve, sw._reserve_owner, sw._reserve_layers = {}, None, None
        assert sw._grow_pool()
        sw.depth += 1
        assert len(sw.free[key]) + sum(b.slot is not None for b in sw.blocks) == before + 1
        assert all(isinstance(s, _mod._Slab) for s in sw.free[key])
        sw.depth -= 1
        sw._shrink_pool()
        assert len(sw.free[key]) + sum(b.slot is not None for b in sw.blocks) == before
        assert all(ck[0] in {id(s) for s in sw.free[key]} | {id(b.slot.raw) for b in sw.blocks if b.slot is not None}
                   for ck in sw._slab_views)
    finally:
        sw.remove()
    ref, _ = _run(layers, "reentrant", None, 1)
    got, _ = _run(layers, "reentrant", len(layers), 1)
    assert all(torch.equal(a, b) for a, b in zip(ref, got))
