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
import torch.nn as nn
import torch.utils.checkpoint as ckpt

pe = pytest.importorskip("unsloth_zoo.packed_experts")

_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRACES_PARAM_SUBCLASS = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 10)
pytestmark = [
    pytest.mark.skipif(not _CUDA, reason = "BlockSwap needs an NVIDIA CUDA device"),
    pytest.mark.skipif(not _TRACES_PARAM_SUBCLASS, reason = "Dynamo before torch 2.10 graph-breaks on the stack"),
]

E, N, K = 4, 64, 64


class _CompanionToyStack(pe._PackedExpertParam):
    packed_format = "toy_companions"

    def packed_dims(self):
        return tuple(self.data.shape)

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts, out = None):
        dense = (codes.view(torch.int8).to(torch.float32) * scales[..., None]).to(dtype)
        return dense.transpose(-2, -1).contiguous() if transpose else dense


def _stack(seed, device):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(-127, 128, (E, N, K), dtype = torch.int8, generator = g).view(torch.uint8)
    scales = torch.rand((E, N), generator = g) * 0.01
    return _CompanionToyStack(codes.to(device), packed_scales = scales.to(device))


@torch.compile(backend = "aot_eager", dynamic = False)
def _experts(x, w, counts, lora):
    return pe.packed_expert_grouped_linear(x, w, counts, True).float() + (x @ lora).float()


class _Layer(nn.Module):
    def __init__(self, seed, device):
        super().__init__()
        self.w = _stack(seed, device)
        self.lora = nn.Parameter(torch.full((K, N), 0.01, device = "cuda", dtype = torch.bfloat16))

    def forward(self, x, counts):
        return x + _experts(x, self.w, counts, self.lora).to(x.dtype)


def _layers():
    return nn.ModuleList([_Layer(i, "cuda" if i == 0 else "cpu") for i in range(4)])


def _step(layers, x, counts):
    h = x
    for layer in layers:
        h = ckpt.checkpoint(layer, h, counts, use_reentrant = False)
    h.float().square().mean().backward()
    return {i: layer.lora.grad.float().clone() for i, layer in enumerate(layers)}


def test_swapped_stacks_keep_companions_on_the_card():
    from unsloth_zoo.block_swap import BlockSwap
    layers = _layers()
    sw = BlockSwap(layers, [1, 2, 3], prefetch_depth = 1, device = "cuda")
    try:
        for layer in layers:
            assert layer.w.packed_scales.device.type == "cuda"
    finally:
        sw.remove()


def test_swapped_stacks_keep_their_type_tag_on_the_card():
    # A GGUF stack names its ggml type to compiled code by a zero-size tag's first dim. A host-loaded (offloaded)
    # stack's tag must be on the card before the first compiled forward, or that forward moves it (a graph break)
    # and its checkpoint recompute runs another graph.
    from unsloth_zoo.block_swap import BlockSwap
    layers = _layers()
    for layer in layers:
        layer.w._ggml_tag = torch.empty((14, 0), dtype = torch.uint8, device = layer.w.device)
        torch._dynamo.maybe_mark_dynamic(layer.w._ggml_tag, 0)
    sw = BlockSwap(layers, [1, 2, 3], prefetch_depth = 1, device = "cuda")
    try:
        for layer in layers:
            tag = layer.w.__dict__["_ggml_tag"]
            assert tag.device.type == "cuda" and tuple(tag.shape) == (14, 0)
            # the dim mark moves with it: a moved tag must not compile another graph than a resident one
            assert getattr(tag, "_dynamo_weak_dynamic_indices", None) == {0}
    finally:
        sw.remove()


def test_offloaded_compiled_checkpoint_recompute_matches_forward():
    from unsloth_zoo.block_swap import BlockSwap
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    x = torch.randn(9, K, device = "cuda", dtype = torch.bfloat16)
    counts = torch.tensor([2, 3, 0, 4], device = "cuda", dtype = torch.int32)

    # The grouped GEMM's one-time probes run autograd ops of their own: keep them out of the checkpointed steps.
    warm = _Layer(9, "cuda")
    warm(x.detach().requires_grad_(), counts).float().sum().backward()
    want = _step(nn.ModuleList([_Layer(i, "cuda") for i in range(4)]), x, counts)

    layers = _layers()
    sw = BlockSwap(layers, [1, 2, 3], prefetch_depth = 1, device = "cuda")
    try:
        assert any(layer.w.numel() == 0 for layer in layers), "nothing evicted: the test proves nothing"
        for _ in range(2):
            for layer in layers:
                layer.lora.grad = None
            got = _step(layers, x, counts)
            torch.cuda.synchronize()
            for i in want:
                assert torch.equal(got[i], want[i]), i
    finally:
        sw.remove()
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] > 0
