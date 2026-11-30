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

"""bitsandbytes.matmul_4bit under torch's non-reentrant checkpoint must take dX from the weight the recompute read.

MatMul4Bit keeps its packed weight as a ctx attribute, which the checkpoint never recomputes, so backward multiplied by
the forward-time view. offload_layers' block swap moves a frozen layer to another slot between forward and backward
(and FSDP2 frees and re-gathers it): the old storage then holds another layer. The test moves the weight the same way
(rebinds it to a copy and overwrites the old bytes) and compares dX with a run that never moved it."""

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level = True)

from torch.utils.checkpoint import checkpoint

from unsloth_zoo.temporary_patches import bitsandbytes as bnb_patches


@pytest.fixture(scope = "module", autouse = True)
def _patched():
    patch = getattr(bnb_patches, "patch_bitsandbytes_matmul4bit_checkpoint_weight", None)
    if patch is not None:
        patch()
    yield


def _packed(out_features = 96, in_features = 128, dtype = torch.float16):
    torch.manual_seed(0)
    w = torch.randn(out_features, in_features, device = "cuda", dtype = dtype) / in_features ** 0.5
    packed, quant_state = bnb.functional.quantize_4bit(w, quant_type = "nf4")
    return packed, quant_state


def _dx(x0, fn):
    x = x0.clone().requires_grad_(True)
    y = fn(x)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
    return dx


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_moved_weight_after_checkpointed_forward(dtype):
    packed, quant_state = _packed()
    holder = {"w": packed}
    x0 = torch.randn(4, 16, 128, device = "cuda", dtype = dtype)

    def layer(x):
        return bnb.matmul_4bit(x, holder["w"].t(), quant_state = quant_state)

    ref = _dx(x0, layer)

    x = x0.clone().requires_grad_(True)
    y = checkpoint(layer, x, use_reentrant = False)
    # What block swap does between this layer's forward and its backward: the layer comes back in another slot and
    # its old slot is refilled with another layer's bytes.
    old = holder["w"]
    holder["w"] = old.clone()
    old.fill_(0x77)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
    assert torch.isfinite(dx).all()
    assert torch.equal(dx, ref), "dX used the weight's forward-time storage instead of the recomputed weight"


def test_no_checkpoint_keeps_the_attribute_path():
    packed, quant_state = _packed()
    x = torch.randn(2, 8, 128, device = "cuda", dtype = torch.float16, requires_grad = True)
    y = bnb.matmul_4bit(x, packed.t(), quant_state = quant_state)
    node = y.grad_fn
    assert isinstance(node.tensors[1], torch.Tensor)
    assert len(node.saved_tensors) == 0
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
    w = bnb.functional.dequantize_4bit(packed, quant_state).to(torch.float16)
    assert torch.allclose(dx, torch.ones_like(y) @ w, rtol = 1e-3, atol = 1e-3)


def test_checkpoint_saves_the_weight_once_per_call():
    packed, quant_state = _packed()
    seen = []

    def layer(x):
        y = bnb.matmul_4bit(x, packed.t(), quant_state = quant_state)
        seen.append(y.grad_fn)
        return y

    x = torch.randn(2, 8, 128, device = "cuda", dtype = torch.float16, requires_grad = True)
    y = checkpoint(layer, x, use_reentrant = False)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
    ref = _dx(x.detach(), lambda t: bnb.matmul_4bit(t, packed.t(), quant_state = quant_state))
    assert torch.equal(dx, ref)
    from bitsandbytes.autograd import _functions as bnb_functions
    patched = getattr(bnb_functions.MatMul4Bit, "_unsloth_checkpoint_weight", False)
    assert patched, "MatMul4Bit is not patched"
