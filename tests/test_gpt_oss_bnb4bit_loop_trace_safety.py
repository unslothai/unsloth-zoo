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

"""gpt-oss 4-bit experts on CPU: the per-expert loop under an enclosing torch.compile, and the bitsandbytes fallback
stack under traces and fake tensors."""

import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth_zoo.temporary_patches import gpt_oss as GO
from unsloth_zoo.temporary_patches import gpt_oss_grouped_qlora as GQ

H, I, E, TOP_K = 16, 8, 4, 2


class _Experts(torch.nn.Module):
    """The attributes torch_native_forward reads, with plain Linear experts (no _grouped_bnb4bit_ready: the loop)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.hidden_size = H
        self.alpha, self.limit = 1.702, 7.0
        self.gate_up_projs = torch.nn.ModuleList(torch.nn.Linear(H, 2 * I) for _ in range(E))
        self.down_projs = torch.nn.ModuleList(torch.nn.Linear(I, H) for _ in range(E))


def _routing(tokens, seed):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(E, generator = gen)[:TOP_K] for _ in range(tokens)])
    weights = torch.zeros(tokens, E)
    weights.scatter_(1, idx, torch.rand(tokens, TOP_K, generator = gen))
    return idx, weights


@pytest.mark.usefixtures("compile_enabled")
@pytest.mark.parametrize("scalars", [False, True])
def test_compiled_caller_does_not_recompile_per_routing(monkeypatch, scalars):
    # Train mode with LoRA dropout (or the reference with adapters disabled) takes the loop. Its bincount().tolist()
    # must neither guard an enclosing compile on the per-expert counts (a recompile per routing) nor, with
    # capture_scalar_outputs (patch_torch_compile sets it), branch on unbacked counts.
    from torch._dynamo.testing import CompileCounter
    monkeypatch.setattr(GO, "_checkpoint_routing", lambda module, i, w: (i, w))
    experts = _Experts().train()

    def step(x, idx, w):
        return GO.torch_native_forward(experts, x, idx, w) * 2

    frames = []
    config = dict(capture_scalar_outputs = scalars, capture_dynamic_output_shape_ops = scalars,
                  suppress_errors = False, recompile_limit = 1024)
    with torch._dynamo.config.patch(**config):
        for lengths in ((4, 7, 9, 7), (12,) * 6):
            torch._dynamo.reset()
            counter = CompileCounter()
            compiled = torch.compile(step, backend = counter)
            for seed, tokens in enumerate(lengths):
                idx, w = _routing(tokens, seed)
                x = torch.randn(1, tokens, H)
                torch.testing.assert_close(compiled(x, idx, w), step(x, idx, w))
            frames.append(counter.frame_count)
    torch._dynamo.reset()
    # One graph before the opaque loop and one after (plus a dynamic-shape recompile for new lengths).
    assert frames[0] <= 4 and frames[1] <= 2, frames


class _PassDispatch(TorchDispatchMode):
    def __torch_dispatch__(self, fn, types, args = (), kwargs = None):
        return fn(*args, **(kwargs or {}))


def _fake_projs(fake):
    projs = []
    for _ in range(2):
        weight = fake(torch.zeros(32, 1, dtype = torch.uint8))
        weight.quant_state = types.SimpleNamespace(
            absmax = fake(torch.ones(16)), code = fake(torch.zeros(16)), nested = False, shape = (8, 8),
            blocksize = 64, quant_type = "nf4", dtype = torch.bfloat16,
        )
        projs.append(types.SimpleNamespace(weight = weight))
    return projs


def test_fallback_stack_takes_fake_weights_and_caches_nothing(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    bnb = pytest.importorskip("bitsandbytes")
    mode = FakeTensorMode()
    projs = _fake_projs(mode.from_tensor)
    projs = type("_List", (list,), {})(projs)
    monkeypatch.setattr(bnb.functional, "QuantState", lambda **kw: types.SimpleNamespace(**kw))
    monkeypatch.setattr(bnb.functional, "dequantize_4bit", lambda data, qs: data.float().new_zeros((2, 8, 8)))
    with mode:
        out = GQ._bnb_fallback_stack(projs, torch.bfloat16)
    assert out.shape == (2, 8, 8)
    assert not hasattr(projs, "_unsloth_grouped_cat_qs")


def test_fallback_stack_caches_nothing_under_a_dispatch_mode(monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    projs = type("_List", (list,), {})(_fake_projs(lambda t: t))
    monkeypatch.setattr(bnb.functional, "QuantState", lambda **kw: types.SimpleNamespace(**kw))
    monkeypatch.setattr(bnb.functional, "dequantize_4bit", lambda data, qs: data.float().new_zeros((2, 8, 8)))
    with _PassDispatch():
        GQ._bnb_fallback_stack(projs, torch.bfloat16)
    assert not hasattr(projs, "_unsloth_grouped_cat_qs")
    GQ._bnb_fallback_stack(projs, torch.bfloat16)   # eager still caches
    assert hasattr(projs, "_unsloth_grouped_cat_qs")
