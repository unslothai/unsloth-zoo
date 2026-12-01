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

"""The MoE LoRA rank pad must not depend on whether the Triton grouped GEMM self-check had run when a graph was traced.

A trace before the self-check padded the rank and every retrace after it did not, so a gradient checkpoint recompute
replaying the later graph saved rank-4 tensors where the forward saved rank-8 ones (CheckpointError). CPU stand-in: the
Triton route is forced on and the self-check is a flag flip, run by an eager call inside the layer as the real
kernel's runtime does."""

import pytest
import torch
import torch.utils.checkpoint

from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG
from unsloth_zoo.temporary_patches import moe_utils as MU


@pytest.fixture
def lazy_self_check(monkeypatch):
    monkeypatch.setattr(MU, "_triton_grouped_mm_wanted", lambda inputs, weight: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_rows_ok", lambda device, M, E, K, N: True)
    monkeypatch.setattr(MG, "_GENERIC_SELF_CHECKED", {})
    monkeypatch.setattr(MG, "_GENERIC_DISABLED_REASON", None)
    runs = []

    def available(device):
        if MG._GENERIC_SELF_CHECKED.get(device.index) is None:
            runs.append(device)
            MG._GENERIC_SELF_CHECKED[device.index] = True
        return MG._GENERIC_SELF_CHECKED[device.index]

    monkeypatch.setattr(MG, "triton_grouped_available", available)
    torch._dynamo.reset()
    yield runs
    torch._dynamo.reset()


@torch.compiler.disable
def _kernel_runtime(h):
    # The Triton grouped GEMM custom op checks availability when it first runs, after the graph was traced.
    MG.triton_grouped_available(h.device)
    return h


def _lora_delta(x, first, second):
    first, second = MU._pad_lora_rank_for_grouped_mm(first, second, x)
    return _kernel_runtime(x @ first[0]) @ second[0]


def test_compiled_pad_matches_eager_before_and_after_self_check(lazy_self_check):
    x, first, second = torch.randn(6, 16), torch.randn(2, 16, 4), torch.randn(2, 4, 16)
    compiled = torch.compile(
        lambda x, a, b: MU._pad_lora_rank_for_grouped_mm(a, b, x)[0], backend = "eager", fullgraph = True
    )
    before = compiled(x, first, second).shape
    MG.triton_grouped_available(x.device)
    after = compiled(x, first, second).shape
    eager = MU._pad_lora_rank_for_grouped_mm(first, second, x)[0].shape
    assert before == after == eager == first.shape
    assert len(lazy_self_check) == 1


def test_checkpoint_recompute_sees_the_forward_rank(lazy_self_check):
    torch.manual_seed(0)
    first = torch.randn(2, 16, 4, requires_grad = True)
    second = torch.randn(2, 4, 16, requires_grad = True)
    layer = torch.compile(_lora_delta, backend = "aot_eager")
    xs = [torch.randn(6, 16, requires_grad = True) for _ in range(2)]
    loss = sum(
        torch.utils.checkpoint.checkpoint(layer, x, first, second, use_reentrant = False).square().sum() for x in xs
    )
    loss.backward()
    ref_first, ref_second = first.detach().requires_grad_(), second.detach().requires_grad_()
    sum((x.detach() @ ref_first[0] @ ref_second[0]).square().sum() for x in xs).backward()
    torch.testing.assert_close(first.grad, ref_first.grad)
    torch.testing.assert_close(second.grad, ref_second.grad)
